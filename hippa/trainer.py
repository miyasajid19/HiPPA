from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from torch import nn
from torch.optim import AdamW
from torch.utils.data import DataLoader
from tqdm.auto import tqdm
from transformers import get_linear_schedule_with_warmup

from .calibration import apply_phone_calibrator, fit_phone_calibrator, save_phone_calibrator
from .corpus import build_manifest, load_manifest_bundle
from .dataset import SpeechOceanCollator, SpeechOceanDataset
from .metrics import evaluate_columns, write_metrics
from .model import (
    PHONE_AWARE_TRANSFORMER_ARCHITECTURE,
    ModelConfig,
    build_pronunciation_model,
)


@dataclass(slots=True)
class TrainingConfig:
    architecture: str = PHONE_AWARE_TRANSFORMER_ARCHITECTURE
    backbone_name: str = "microsoft/wavlm-base-plus"
    freeze_encoder: bool = True
    unfreeze_last_n_layers: int = 2
    epochs: int = 10
    batch_size: int = 2
    learning_rate: float = 2e-4
    encoder_learning_rate: float = 5e-6
    weight_decay: float = 1e-2
    warmup_ratio: float = 0.1
    dropout: float = 0.1
    grad_clip: float = 1.0
    phone_loss_weight: float = 2.0
    phone_pearson_loss_weight: float = 0.5
    phone_ranking_loss_weight: float = 0.0
    phone_classification_loss_weight: float = 0.5
    word_accuracy_loss_weight: float = 1.0
    word_stress_loss_weight: float = 0.75
    word_total_loss_weight: float = 1.0
    sentence_accuracy_loss_weight: float = 1.0
    sentence_completeness_loss_weight: float = 0.25
    sentence_fluency_loss_weight: float = 1.0
    sentence_prosodic_loss_weight: float = 1.0
    sentence_total_loss_weight: float = 1.0
    ctc_loss_weight: float = 0.8
    word_encoder_heads: int = 8
    phone_context_layers: int = 1
    reference_word_encoder_layers: int = 2
    sentence_encoder_layers: int = 2
    cross_attention_heads: int = 8
    phone_refinement_layers: int = 2
    temporal_conv_kernel_size: int = 5
    use_phone_calibration: bool = True
    num_workers: int = 0
    max_train_batches: int | None = None
    max_eval_batches: int | None = None
    device: str = "auto"


def select_device(device_name: str) -> torch.device:
    if device_name == "auto":
        if torch.cuda.is_available():
            print("Using GPU for training.")
            return torch.device("cuda")
        return torch.device("cpu")
    return torch.device(device_name)


def move_batch_to_device(batch: dict[str, Any], device: torch.device) -> dict[str, Any]:
    batch["inputs"] = {key: value.to(device) for key, value in batch["inputs"].items()}
    batch["ctc_targets"] = batch["ctc_targets"].to(device)
    batch["ctc_target_lengths"] = batch["ctc_target_lengths"].to(device)
    return batch


def build_dataloaders(artifact_dir: str | Path, backbone_name: str, batch_size: int, num_workers: int) -> dict[str, DataLoader]:
    manifest_bundle = load_manifest_bundle(artifact_dir)
    collator = SpeechOceanCollator(backbone_name)
    train_dataset = SpeechOceanDataset(manifest_bundle, split="train")
    test_dataset = SpeechOceanDataset(manifest_bundle, split="test")
    full_dataset = SpeechOceanDataset({**manifest_bundle, "items": manifest_bundle["items"]}, split="train")
    # Reuse the class for a combined view by concatenating items manually.
    full_dataset.items = manifest_bundle["items"]

    return {
        "train": DataLoader(
            train_dataset,
            batch_size=batch_size,
            shuffle=True,
            num_workers=num_workers,
            collate_fn=collator,
        ),
        "test": DataLoader(
            test_dataset,
            batch_size=batch_size,
            shuffle=False,
            num_workers=num_workers,
            collate_fn=collator,
        ),
        "full": DataLoader(
            full_dataset,
            batch_size=batch_size,
            shuffle=False,
            num_workers=num_workers,
            collate_fn=collator,
        ),
    }


def build_model(artifact_dir: str | Path, config: TrainingConfig, device: torch.device) -> nn.Module:
    manifest_bundle = load_manifest_bundle(artifact_dir)
    model = build_pronunciation_model(
        config=ModelConfig(
            architecture=config.architecture,
            backbone_name=config.backbone_name,
            freeze_encoder=config.freeze_encoder,
            unfreeze_last_n_layers=config.unfreeze_last_n_layers,
            dropout=config.dropout,
            word_encoder_heads=config.word_encoder_heads,
            phone_context_layers=config.phone_context_layers,
            reference_word_encoder_layers=config.reference_word_encoder_layers,
            sentence_encoder_layers=config.sentence_encoder_layers,
            cross_attention_heads=config.cross_attention_heads,
            phone_refinement_layers=config.phone_refinement_layers,
            temporal_conv_kernel_size=config.temporal_conv_kernel_size,
        ),
        phone_vocab_size=len(manifest_bundle["phone_vocab"]),
        word_vocab_size=len(manifest_bundle["word_vocab"]),
    )
    return model.to(device)


def split_parameter_groups(model: nn.Module, config: TrainingConfig) -> list[dict[str, Any]]:
    encoder_parameters: list[nn.Parameter] = []
    head_parameters: list[nn.Parameter] = []
    for name, parameter in model.named_parameters():
        if not parameter.requires_grad:
            continue
        if name.startswith("encoder.") or name.startswith("backbone.encoder."):
            encoder_parameters.append(parameter)
        else:
            head_parameters.append(parameter)

    parameter_groups: list[dict[str, Any]] = []
    if head_parameters:
        parameter_groups.append(
            {"params": head_parameters, "lr": config.learning_rate, "weight_decay": config.weight_decay}
        )
    if encoder_parameters:
        parameter_groups.append(
            {
                "params": encoder_parameters,
                "lr": config.encoder_learning_rate,
                "weight_decay": config.weight_decay,
            }
        )
    return parameter_groups


def compute_stress_pos_weight(manifest_bundle: dict[str, Any], device: torch.device) -> torch.Tensor:
    positives = 0
    negatives = 0
    for item in manifest_bundle["items"]:
        if item["split"] != "train":
            continue
        for word in item["words"]:
            if word["targets"]["stress"] < 7.5:
                positives += 1
            else:
                negatives += 1
    positives = max(positives, 1)
    negatives = max(negatives, 1)
    return torch.tensor(negatives / positives, dtype=torch.float32, device=device)


def negative_pearson_loss(predictions: torch.Tensor, targets: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    if predictions.numel() < 2 or targets.numel() < 2:
        return predictions.new_tensor(0.0)

    centered_predictions = predictions.float() - predictions.float().mean()
    centered_targets = targets.float() - targets.float().mean()
    numerator = torch.sum(centered_predictions * centered_targets)
    denominator = (
        torch.sqrt(torch.sum(centered_predictions**2)) * torch.sqrt(torch.sum(centered_targets**2)) + eps
    )
    correlation = numerator / denominator
    return 1.0 - correlation


def phone_pairwise_ranking_loss(
    predictions: torch.Tensor,
    targets: torch.Tensor,
    margin_threshold: float = 0.25,
    max_points: int = 256,
) -> torch.Tensor:
    if predictions.numel() < 2 or targets.numel() < 2:
        return predictions.new_tensor(0.0)

    if predictions.numel() > max_points:
        step = max(predictions.numel() // max_points, 1)
        selected_indices = torch.arange(0, predictions.numel(), step, device=predictions.device)[:max_points]
        predictions = predictions.index_select(0, selected_indices)
        targets = targets.index_select(0, selected_indices)

    prediction_differences = predictions.unsqueeze(0) - predictions.unsqueeze(1)
    target_differences = targets.unsqueeze(0) - targets.unsqueeze(1)
    valid_mask = torch.triu(target_differences.abs() >= margin_threshold, diagonal=1)
    if not valid_mask.any():
        return predictions.new_tensor(0.0)

    signed_target_direction = torch.sign(target_differences[valid_mask])
    pair_weights = target_differences[valid_mask].abs().clamp(min=margin_threshold)
    ranking_penalty = F.softplus(-signed_target_direction * prediction_differences[valid_mask])
    return (ranking_penalty * pair_weights).mean()


def compute_losses(
    outputs: dict[str, Any],
    batch: dict[str, Any],
    config: TrainingConfig,
    stress_pos_weight: torch.Tensor,
    ctc_loss_fn: nn.CTCLoss,
) -> tuple[torch.Tensor, dict[str, float]]:
    losses: dict[str, torch.Tensor] = {}
    if outputs["phone_predictions"].numel():
        losses["phone"] = F.mse_loss(outputs["phone_predictions"], outputs["phone_targets"])
        losses["phone_pearson"] = negative_pearson_loss(outputs["phone_predictions"], outputs["phone_targets"])
        losses["phone_ranking"] = phone_pairwise_ranking_loss(outputs["phone_predictions"], outputs["phone_targets"])
    if outputs.get("phone_quality_logits") is not None and outputs["phone_quality_logits"].numel():
        lower_bins = torch.floor(outputs["phone_targets"]).clamp(min=0.0, max=2.0).to(torch.long)
        upper_bins = torch.ceil(outputs["phone_targets"]).clamp(min=0.0, max=2.0).to(torch.long)
        upper_weights = (outputs["phone_targets"] - lower_bins.to(outputs["phone_targets"].dtype)).clamp(0.0, 1.0)
        target_distribution = F.one_hot(lower_bins, num_classes=3).to(outputs["phone_targets"].dtype)
        target_distribution = target_distribution * (1.0 - upper_weights.unsqueeze(-1))
        target_distribution = target_distribution + F.one_hot(upper_bins, num_classes=3).to(
            outputs["phone_targets"].dtype
        ) * upper_weights.unsqueeze(-1)
        phone_log_probs = F.log_softmax(outputs["phone_quality_logits"], dim=-1)
        losses["phone_classification"] = -(target_distribution * phone_log_probs).sum(dim=-1).mean()
    if outputs["word_accuracy_predictions"].numel():
        losses["word_accuracy"] = F.mse_loss(
            outputs["word_accuracy_predictions"], outputs["word_accuracy_targets"]
        )
    if outputs["word_total_predictions"].numel():
        losses["word_total"] = F.mse_loss(outputs["word_total_predictions"], outputs["word_total_targets"])
    if outputs.get("word_stress_predictions") is not None and outputs["word_stress_predictions"].numel():
        losses["word_stress"] = F.mse_loss(outputs["word_stress_predictions"], outputs["word_stress_targets"])
    elif outputs.get("word_stress_error_logits") is not None and outputs["word_stress_error_logits"].numel():
        losses["word_stress"] = F.binary_cross_entropy_with_logits(
            outputs["word_stress_error_logits"],
            outputs["word_stress_error_targets"],
            pos_weight=stress_pos_weight,
        )

    for task_name in ["accuracy", "completeness", "fluency", "prosodic", "total"]:
        prediction_tensor = outputs["sentence_predictions"][task_name]
        target_tensor = outputs["sentence_targets"][task_name]
        if prediction_tensor.numel():
            losses[f"sentence_{task_name}"] = F.mse_loss(prediction_tensor, target_tensor)

    if outputs["ctc_logits"].numel() and batch["ctc_targets"].numel():
        log_probs = outputs["ctc_logits"].log_softmax(dim=-1).transpose(0, 1)
        losses["ctc"] = ctc_loss_fn(
            log_probs,
            batch["ctc_targets"],
            outputs["frame_lengths"],
            batch["ctc_target_lengths"],
        )

    weighted = (
        config.phone_loss_weight * losses.get("phone", 0.0)
        + config.phone_pearson_loss_weight * losses.get("phone_pearson", 0.0)
        + config.phone_ranking_loss_weight * losses.get("phone_ranking", 0.0)
        + config.phone_classification_loss_weight * losses.get("phone_classification", 0.0)
        + config.word_accuracy_loss_weight * losses.get("word_accuracy", 0.0)
        + config.word_stress_loss_weight * losses.get("word_stress", 0.0)
        + config.word_total_loss_weight * losses.get("word_total", 0.0)
        + config.sentence_accuracy_loss_weight * losses.get("sentence_accuracy", 0.0)
        + config.sentence_completeness_loss_weight * losses.get("sentence_completeness", 0.0)
        + config.sentence_fluency_loss_weight * losses.get("sentence_fluency", 0.0)
        + config.sentence_prosodic_loss_weight * losses.get("sentence_prosodic", 0.0)
        + config.sentence_total_loss_weight * losses.get("sentence_total", 0.0)
        + config.ctc_loss_weight * losses.get("ctc", 0.0)
    )
    scalar_losses = {
        name: float(value.detach().cpu().item()) if torch.is_tensor(value) else float(value)
        for name, value in losses.items()
    }
    scalar_losses["total"] = float(weighted.detach().cpu().item())
    return weighted, scalar_losses


def compute_model_selection_score(metrics: dict[str, Any]) -> float:
    phone_metrics = metrics["phones"]["target_phone_accuracy"]
    overall = phone_metrics["overall"]
    adult = phone_metrics.get("by_group", {}).get("adult", overall)
    child = phone_metrics.get("by_group", {}).get("child", overall)
    return (
        0.45 * float(overall["pearson"])
        + 0.15 * float(overall["spearman"])
        + 0.10 * float(overall.get("qwk", 0.0))
        + 0.10 * float(adult["pearson"])
        + 0.10 * float(child["pearson"])
        - 0.10 * float(overall["mse"])
    )


def build_metrics_from_frames(
    phone_frame: pd.DataFrame,
    word_frame: pd.DataFrame,
    utterance_frame: pd.DataFrame,
    mean_total_loss: float = 0.0,
) -> dict[str, Any]:
    return {
        "phones": evaluate_columns(phone_frame, {"target_phone_accuracy": "pred_phone_accuracy"}),
        "words": evaluate_columns(
            word_frame,
            {
                "target_word_accuracy": "pred_word_accuracy",
                "target_word_stress": "pred_word_stress",
                "target_word_total": "pred_word_total",
            },
        ),
        "utterances": evaluate_columns(
            utterance_frame,
            {
                "target_sentence_accuracy": "pred_sentence_accuracy",
                "target_sentence_completeness": "pred_sentence_completeness",
                "target_sentence_fluency": "pred_sentence_fluency",
                "target_sentence_prosodic": "pred_sentence_prosodic",
                "target_sentence_total": "pred_sentence_total",
            },
        ),
        "loss": {"mean_total_loss": float(mean_total_loss)},
    }


def evaluate_model(
    model: nn.Module,
    dataloader: DataLoader,
    config: TrainingConfig,
    device: torch.device,
    stress_pos_weight: torch.Tensor,
    ctc_loss_fn: nn.CTCLoss,
    max_batches: int | None = None,
) -> dict[str, Any]:
    model.eval()
    phone_rows: list[dict[str, Any]] = []
    word_rows: list[dict[str, Any]] = []
    utterance_rows: list[dict[str, Any]] = []
    loss_values: list[float] = []

    with torch.no_grad():
        progress = tqdm(dataloader, desc="Evaluating", leave=False)
        for batch_index, batch in enumerate(progress):
            if max_batches is not None and batch_index >= max_batches:
                break
            batch = move_batch_to_device(batch, device)
            outputs = model(batch)
            total_loss, scalar_losses = compute_losses(outputs, batch, config, stress_pos_weight, ctc_loss_fn)
            loss_values.append(float(total_loss.detach().cpu().item()))
            phone_rows.extend(outputs["rows"]["phones"])
            word_rows.extend(outputs["rows"]["words"])
            utterance_rows.extend(outputs["rows"]["utterances"])
            progress.set_postfix(loss=f"{scalar_losses['total']:.4f}")

    phone_frame = pd.DataFrame(phone_rows)
    word_frame = pd.DataFrame(word_rows)
    utterance_frame = pd.DataFrame(utterance_rows)
    metrics = build_metrics_from_frames(
        phone_frame=phone_frame,
        word_frame=word_frame,
        utterance_frame=utterance_frame,
        mean_total_loss=float(np.mean(loss_values)) if loss_values else 0.0,
    )
    return {
        "metrics": metrics,
        "phones": phone_frame,
        "words": word_frame,
        "utterances": utterance_frame,
    }


def train_model(
    data_root: str | Path,
    artifact_dir: str | Path,
    config: TrainingConfig,
    limit: int | None = None,
    overwrite: bool = False,
) -> dict[str, Any]:
    artifact_dir = Path(artifact_dir)
    build_manifest(data_root=data_root, artifact_dir=artifact_dir, limit=limit, overwrite=overwrite)
    manifest_bundle = load_manifest_bundle(artifact_dir)
    device = select_device(config.device)
    model = build_model(artifact_dir, config, device)
    dataloaders = build_dataloaders(
        artifact_dir=artifact_dir,
        backbone_name=config.backbone_name,
        batch_size=config.batch_size,
        num_workers=config.num_workers,
    )

    checkpoint_dir = artifact_dir / "checkpoints"
    report_dir = artifact_dir / "reports"
    prediction_dir = artifact_dir / "predictions"
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    report_dir.mkdir(parents=True, exist_ok=True)
    prediction_dir.mkdir(parents=True, exist_ok=True)

    optimizer = AdamW(split_parameter_groups(model, config))
    total_train_steps = len(dataloaders["train"]) * max(config.epochs, 1)
    warmup_steps = int(total_train_steps * config.warmup_ratio)
    scheduler = get_linear_schedule_with_warmup(
        optimizer=optimizer,
        num_warmup_steps=warmup_steps,
        num_training_steps=max(total_train_steps, 1),
    )
    stress_pos_weight = compute_stress_pos_weight(manifest_bundle, device)
    ctc_loss_fn = nn.CTCLoss(blank=0, zero_infinity=True)

    best_score = float("-inf")
    history: list[dict[str, Any]] = []

    for epoch in range(1, config.epochs + 1):
        model.train()
        progress = tqdm(dataloaders["train"], desc=f"Epoch {epoch}/{config.epochs}", leave=False)
        epoch_loss_values: list[float] = []
        for batch_index, batch in enumerate(progress):
            if config.max_train_batches is not None and batch_index >= config.max_train_batches:
                break
            optimizer.zero_grad(set_to_none=True)
            batch = move_batch_to_device(batch, device)
            outputs = model(batch)
            total_loss, scalar_losses = compute_losses(outputs, batch, config, stress_pos_weight, ctc_loss_fn)
            total_loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), config.grad_clip)
            optimizer.step()
            scheduler.step()

            epoch_loss_values.append(float(total_loss.detach().cpu().item()))
            progress.set_postfix(loss=f"{scalar_losses['total']:.4f}")

        evaluation = evaluate_model(
            model=model,
            dataloader=dataloaders["test"],
            config=config,
            device=device,
            stress_pos_weight=stress_pos_weight,
            ctc_loss_fn=ctc_loss_fn,
            max_batches=config.max_eval_batches,
        )
        selection_score = compute_model_selection_score(evaluation["metrics"])
        sentence_total_pearson = evaluation["metrics"]["utterances"]["target_sentence_total"]["overall"]["pearson"]
        phone_pearson = evaluation["metrics"]["phones"]["target_phone_accuracy"]["overall"]["pearson"]
        phone_spearman = evaluation["metrics"]["phones"]["target_phone_accuracy"]["overall"]["spearman"]
        phone_qwk = evaluation["metrics"]["phones"]["target_phone_accuracy"]["overall"].get("qwk", 0.0)
        word_total_pearson = evaluation["metrics"]["words"]["target_word_total"]["overall"]["pearson"]
        history.append(
            {
                "epoch": epoch,
                "train_loss": float(np.mean(epoch_loss_values)) if epoch_loss_values else 0.0,
                "selection_score": selection_score,
                "phone_pearson": phone_pearson,
                "phone_spearman": phone_spearman,
                "phone_qwk": phone_qwk,
                "word_total_pearson": word_total_pearson,
                "sentence_total_pearson": sentence_total_pearson,
            }
        )

        checkpoint_payload = {
            "model_state": model.state_dict(),
            "training_config": asdict(config),
            "model_config": asdict(model.config),
            "architecture_version": config.architecture,
            "phone_vocab": manifest_bundle["phone_vocab"],
            "word_vocab": manifest_bundle["word_vocab"],
            "history": history,
        }
        torch.save(checkpoint_payload, checkpoint_dir / "last.pt")
        if selection_score > best_score:
            best_score = selection_score
            torch.save(checkpoint_payload, checkpoint_dir / "best.pt")

    best_checkpoint = torch.load(checkpoint_dir / "best.pt", map_location=device)
    model.load_state_dict(best_checkpoint["model_state"])

    full_predictions = evaluate_model(
        model=model,
        dataloader=dataloaders["full"],
        config=config,
        device=device,
        stress_pos_weight=stress_pos_weight,
        ctc_loss_fn=ctc_loss_fn,
        max_batches=None,
    )
    test_predictions = evaluate_model(
        model=model,
        dataloader=dataloaders["test"],
        config=config,
        device=device,
        stress_pos_weight=stress_pos_weight,
        ctc_loss_fn=ctc_loss_fn,
        max_batches=None,
    )
    test_metrics = test_predictions["metrics"]

    if config.use_phone_calibration:
        phone_calibrator = fit_phone_calibrator(
            phones=full_predictions["phones"],
            words=full_predictions["words"],
            utterances=full_predictions["utterances"],
        )
        if phone_calibrator is not None:
            save_phone_calibrator(phone_calibrator, artifact_dir)
            full_predictions["phones"] = apply_phone_calibrator(
                phones=full_predictions["phones"],
                words=full_predictions["words"],
                utterances=full_predictions["utterances"],
                calibrator=phone_calibrator,
            )
            test_predictions["phones"] = apply_phone_calibrator(
                phones=test_predictions["phones"],
                words=test_predictions["words"],
                utterances=test_predictions["utterances"],
                calibrator=phone_calibrator,
            )
            test_metrics = build_metrics_from_frames(
                phone_frame=test_predictions["phones"],
                word_frame=test_predictions["words"],
                utterance_frame=test_predictions["utterances"],
                mean_total_loss=test_predictions["metrics"]["loss"]["mean_total_loss"],
            )
            test_metrics["calibration"] = {
                "phone_calibration": "ridge_plus_hist_gradient_boosting",
                "phone_prediction_column": "pred_phone_accuracy",
                "raw_phone_prediction_column": "pred_phone_accuracy_raw",
            }

    full_predictions["phones"].to_pickle(prediction_dir / "phones.pkl")
    full_predictions["words"].to_pickle(prediction_dir / "words.pkl")
    full_predictions["utterances"].to_pickle(prediction_dir / "utterances.pkl")
    write_metrics(test_metrics, report_dir / "metrics.json")
    (report_dir / "history.json").write_text(json.dumps(history, indent=2), encoding="utf-8")
    (report_dir / "training_config.json").write_text(json.dumps(asdict(config), indent=2), encoding="utf-8")

    return test_metrics


def calibrate_existing_artifact(artifact_dir: str | Path) -> dict[str, Any]:
    artifact_dir = Path(artifact_dir)
    prediction_dir = artifact_dir / "predictions"
    report_dir = artifact_dir / "reports"
    phones = pd.read_pickle(prediction_dir / "phones.pkl")
    words = pd.read_pickle(prediction_dir / "words.pkl")
    utterances = pd.read_pickle(prediction_dir / "utterances.pkl")

    phone_calibrator = fit_phone_calibrator(phones=phones, words=words, utterances=utterances)
    if phone_calibrator is None:
        raise RuntimeError("Could not fit phone calibrator from the saved training predictions.")

    save_phone_calibrator(phone_calibrator, artifact_dir)
    calibrated_phones = apply_phone_calibrator(
        phones=phones,
        words=words,
        utterances=utterances,
        calibrator=phone_calibrator,
    )
    calibrated_phones.to_pickle(prediction_dir / "phones.pkl")
    metrics = build_metrics_from_frames(
        phone_frame=calibrated_phones.loc[calibrated_phones["split"] == "test"],
        word_frame=words.loc[words["split"] == "test"],
        utterance_frame=utterances.loc[utterances["split"] == "test"],
    )
    metrics["calibration"] = {
        "phone_calibration": "ridge_plus_hist_gradient_boosting",
        "phone_prediction_column": "pred_phone_accuracy",
        "raw_phone_prediction_column": "pred_phone_accuracy_raw",
    }
    write_metrics(metrics, report_dir / "metrics.json")
    return metrics


def load_trained_model(artifact_dir: str | Path, device: torch.device) -> tuple[nn.Module, dict[str, Any]]:
    artifact_dir = Path(artifact_dir)
    checkpoint = torch.load(artifact_dir / "checkpoints" / "best.pt", map_location=device)
    model_config = ModelConfig(**checkpoint["model_config"])
    model = build_pronunciation_model(
        config=model_config,
        phone_vocab_size=len(checkpoint["phone_vocab"]),
        word_vocab_size=len(checkpoint["word_vocab"]),
    )
    model.load_state_dict(checkpoint["model_state"], strict=False)
    model.to(device)
    model.eval()
    return model, checkpoint


def build_prediction_report(artifact_dir: str | Path, utt_id: str) -> dict[str, Any]:
    artifact_dir = Path(artifact_dir)
    utterances = pd.read_pickle(artifact_dir / "predictions" / "utterances.pkl")
    words = pd.read_pickle(artifact_dir / "predictions" / "words.pkl")
    phones = pd.read_pickle(artifact_dir / "predictions" / "phones.pkl")

    utterance_row = utterances.loc[utterances["utt_id"] == utt_id]
    if utterance_row.empty:
        raise KeyError(f"Utterance {utt_id} was not found in saved predictions.")
    utterance_row = utterance_row.iloc[0]
    word_rows = words.loc[words["utt_id"] == utt_id].sort_values("word_index")
    phone_rows = phones.loc[phones["utt_id"] == utt_id].sort_values(["word_index", "phone_index_in_word"])

    return {
        "utt_id": utt_id,
        "split": utterance_row["split"],
        "sentence": {
            "text": utterance_row["text"],
            "predicted": {
                "accuracy": float(utterance_row["pred_sentence_accuracy"]),
                "completeness": float(utterance_row["pred_sentence_completeness"]),
                "fluency": float(utterance_row["pred_sentence_fluency"]),
                "prosodic": float(utterance_row["pred_sentence_prosodic"]),
                "total": float(utterance_row["pred_sentence_total"]),
            },
            "target": {
                "accuracy": float(utterance_row["target_sentence_accuracy"]),
                "completeness": float(utterance_row["target_sentence_completeness"]),
                "fluency": float(utterance_row["target_sentence_fluency"]),
                "prosodic": float(utterance_row["target_sentence_prosodic"]),
                "total": float(utterance_row["target_sentence_total"]),
            },
        },
        "words": [
            {
                "word_index": int(row["word_index"]),
                "text": row["word_text"],
                "predicted": {
                    "accuracy": float(row["pred_word_accuracy"]),
                    "stress": float(row["pred_word_stress"]),
                    "total": float(row["pred_word_total"]),
                },
                "target": {
                    "accuracy": float(row["target_word_accuracy"]),
                    "stress": float(row["target_word_stress"]),
                    "total": float(row["target_word_total"]),
                },
            }
            for _, row in word_rows.iterrows()
        ],
        "phones": [
            {
                "word_index": int(row["word_index"]),
                "phone_index_in_word": int(row["phone_index_in_word"]),
                "symbol": row["phone_symbol"],
                "predicted_accuracy": float(row["pred_phone_accuracy"]),
                "target_accuracy": float(row["target_phone_accuracy"]),
            }
            for _, row in phone_rows.iterrows()
        ],
    }
