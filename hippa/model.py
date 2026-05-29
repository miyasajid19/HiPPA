from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any

import torch
import torch.nn as nn
from transformers import AutoModel, WhisperModel

from .audio import clip_span, weighted_spans

LEGACY_ARCHITECTURE = "legacy"
REFERENCE_CONDITIONED_TRANSFORMER_ARCHITECTURE = "reference_conditioned_transformer"
PHONE_AWARE_TRANSFORMER_ARCHITECTURE = "phone_aware_transformer"


@dataclass(slots=True)
class ModelConfig:
    architecture: str = LEGACY_ARCHITECTURE
    backbone_name: str = "microsoft/wavlm-base-plus"
    freeze_encoder: bool = True
    unfreeze_last_n_layers: int = 2
    dropout: float = 0.1
    word_encoder_layers: int = 2
    word_encoder_heads: int = 8
    max_word_positions: int = 64
    max_phone_positions: int = 32
    phone_context_layers: int = 1
    reference_word_encoder_layers: int = 2
    sentence_encoder_layers: int = 2
    cross_attention_heads: int = 8
    phone_refinement_layers: int = 2
    temporal_conv_kernel_size: int = 5


def infer_backbone_family(backbone_name: str) -> str:
    if "whisper" in backbone_name.lower():
        return "whisper"
    return "wav2vec2_like"


class LearnableLayerWeightedSum(nn.Module):
    def __init__(self, num_layers: int) -> None:
        super().__init__()
        self.weights = nn.Parameter(torch.zeros(num_layers))

    def forward(self, hidden_states: tuple[torch.Tensor, ...]) -> torch.Tensor:
        stacked = torch.stack(hidden_states, dim=0)
        normalized = torch.softmax(self.weights, dim=0).view(-1, 1, 1, 1)
        return (stacked * normalized).sum(dim=0)


class AttentionPool(nn.Module):
    def __init__(self, hidden_size: int) -> None:
        super().__init__()
        self.score = nn.Linear(hidden_size, 1)

    def forward(self, inputs: torch.Tensor, mask: torch.Tensor | None = None) -> torch.Tensor:
        scores = self.score(torch.tanh(inputs)).squeeze(-1)
        if mask is not None:
            scores = scores.masked_fill(~mask, -1e9)
        weights = torch.softmax(scores, dim=-1)
        return torch.sum(inputs * weights.unsqueeze(-1), dim=1)


class RegressionHead(nn.Module):
    def __init__(self, input_dim: int, hidden_dim: int, output_dim: int = 1, dropout: float = 0.1) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, output_dim),
        )

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        return self.net(inputs)


class BoundedRegressionHead(nn.Module):
    def __init__(self, input_dim: int, hidden_dim: int, max_value: float, dropout: float = 0.1) -> None:
        super().__init__()
        self.max_value = float(max_value)
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, 1),
        )

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        return torch.sigmoid(self.net(inputs)) * self.max_value


def build_transformer_encoder(hidden_size: int, heads: int, layers: int, dropout: float) -> nn.TransformerEncoder:
    encoder_layer = nn.TransformerEncoderLayer(
        d_model=hidden_size,
        nhead=heads,
        dim_feedforward=hidden_size * 4,
        dropout=dropout,
        batch_first=True,
        activation="gelu",
    )
    return nn.TransformerEncoder(encoder_layer, num_layers=layers, enable_nested_tensor=False)


class ResidualTemporalConvBlock(nn.Module):
    def __init__(self, hidden_size: int, kernel_size: int, dropout: float) -> None:
        super().__init__()
        padding = kernel_size // 2
        self.layers = nn.Sequential(
            nn.Conv1d(hidden_size, hidden_size, kernel_size=kernel_size, padding=padding),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Conv1d(hidden_size, hidden_size, kernel_size=1),
            nn.Dropout(dropout),
        )
        self.norm = nn.LayerNorm(hidden_size)

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        residual = inputs
        outputs = self.layers(inputs.transpose(1, 2)).transpose(1, 2)
        return self.norm(residual + outputs)


class SpeechBackbone(nn.Module):
    def __init__(self, config: ModelConfig) -> None:
        super().__init__()
        self.config = config
        self.family = infer_backbone_family(config.backbone_name)

        if self.family == "whisper":
            whisper_model = WhisperModel.from_pretrained(config.backbone_name)
            self.encoder = whisper_model.get_encoder()
            self.hidden_size = int(whisper_model.config.d_model)
            self.num_hidden_layers = int(whisper_model.config.encoder_layers)
        else:
            self.encoder = AutoModel.from_pretrained(config.backbone_name)
            self.hidden_size = int(self.encoder.config.hidden_size)
            self.num_hidden_layers = int(self.encoder.config.num_hidden_layers)

        self.layer_mixer = LearnableLayerWeightedSum(self.num_hidden_layers + 1)
        self.supports_ctc = self.family != "whisper" and hasattr(self.encoder, "_get_feat_extract_output_lengths")
        self._configure_encoder_training()

    def _encoder_layers(self) -> list[nn.Module] | None:
        if self.family == "whisper":
            layers = getattr(self.encoder, "layers", None)
        else:
            layers = getattr(getattr(self.encoder, "encoder", None), "layers", None)
        return list(layers) if layers is not None else None

    def _configure_encoder_training(self) -> None:
        if not self.config.freeze_encoder:
            return

        for parameter in self.encoder.parameters():
            parameter.requires_grad = False

        encoder_layers = self._encoder_layers()
        if encoder_layers and self.config.unfreeze_last_n_layers > 0:
            for layer in encoder_layers[-self.config.unfreeze_last_n_layers :]:
                for parameter in layer.parameters():
                    parameter.requires_grad = True

        if self.family == "wav2vec2_like":
            feature_projection = getattr(self.encoder, "feature_projection", None)
            if feature_projection is not None and self.config.unfreeze_last_n_layers > 0:
                for parameter in feature_projection.parameters():
                    parameter.requires_grad = True

    def _infer_whisper_lengths(self, inputs: dict[str, torch.Tensor], hidden_states: torch.Tensor) -> torch.Tensor:
        attention_mask = inputs.get("attention_mask")
        if attention_mask is not None:
            attention_mask = attention_mask.to(hidden_states.device)
            valid_steps = attention_mask.sum(dim=-1).float()
            max_steps = max(int(attention_mask.size(-1)), 1)
        else:
            input_features = inputs["input_features"]
            valid_steps = input_features.abs().sum(dim=1).ne(0).sum(dim=-1).float().to(hidden_states.device)
            max_steps = max(int(input_features.size(-1)), 1)

        scale = hidden_states.size(1) / float(max_steps)
        lengths = torch.round(valid_steps * scale).to(dtype=torch.long, device=hidden_states.device)
        return lengths.clamp(min=1, max=hidden_states.size(1))

    def forward(self, inputs: dict[str, torch.Tensor]) -> tuple[torch.Tensor, torch.Tensor]:
        if self.family == "whisper":
            outputs = self.encoder(
                input_features=inputs["input_features"],
                attention_mask=inputs.get("attention_mask"),
                output_hidden_states=True,
                return_dict=True,
            )
            hidden_states = self.layer_mixer(outputs.hidden_states)
            frame_lengths = self._infer_whisper_lengths(inputs, hidden_states)
            return hidden_states, frame_lengths

        outputs = self.encoder(
            input_values=inputs["input_values"],
            attention_mask=inputs.get("attention_mask"),
            output_hidden_states=True,
            return_dict=True,
        )
        hidden_states = self.layer_mixer(outputs.hidden_states)
        input_lengths = (
            inputs["attention_mask"].sum(dim=-1)
            if "attention_mask" in inputs
            else torch.full(
                (hidden_states.size(0),),
                fill_value=inputs["input_values"].size(1),
                dtype=torch.long,
                device=hidden_states.device,
            )
        )
        frame_lengths = self.encoder._get_feat_extract_output_lengths(input_lengths.to(torch.long)).to(hidden_states.device)
        return hidden_states, frame_lengths


class LegacyHierarchicalPronunciationModel(nn.Module):
    def __init__(self, config: ModelConfig, phone_vocab_size: int, word_vocab_size: int) -> None:
        super().__init__()
        self.config = config
        self.encoder = AutoModel.from_pretrained(config.backbone_name)
        self.hidden_size = int(self.encoder.config.hidden_size)
        self.layer_mixer = LearnableLayerWeightedSum(int(self.encoder.config.num_hidden_layers) + 1)

        self.phone_embedding = nn.Embedding(phone_vocab_size, self.hidden_size)
        self.word_embedding = nn.Embedding(word_vocab_size, self.hidden_size)
        self.word_position_embedding = nn.Embedding(config.max_word_positions, self.hidden_size)

        self.phone_feature_proj = nn.Sequential(
            nn.Linear(6, self.hidden_size),
            nn.LayerNorm(self.hidden_size),
            nn.GELU(),
        )
        self.word_feature_proj = nn.Sequential(
            nn.Linear(6, self.hidden_size),
            nn.LayerNorm(self.hidden_size),
            nn.GELU(),
        )
        self.sentence_feature_proj = nn.Sequential(
            nn.Linear(12, self.hidden_size),
            nn.LayerNorm(self.hidden_size),
            nn.GELU(),
        )

        self.phone_fuse_norm = nn.LayerNorm(self.hidden_size)
        self.word_fuse_norm = nn.LayerNorm(self.hidden_size)
        self.sentence_fuse_norm = nn.LayerNorm(self.hidden_size)

        self.segment_pool = AttentionPool(self.hidden_size)
        word_encoder_layer = nn.TransformerEncoderLayer(
            d_model=self.hidden_size,
            nhead=config.word_encoder_heads,
            dim_feedforward=self.hidden_size * 4,
            dropout=config.dropout,
            batch_first=True,
        )
        self.word_encoder = nn.TransformerEncoder(word_encoder_layer, num_layers=config.word_encoder_layers)
        self.sentence_pool = AttentionPool(self.hidden_size)

        self.phone_head = RegressionHead(self.hidden_size, self.hidden_size, dropout=config.dropout)
        self.word_accuracy_head = RegressionHead(self.hidden_size + 4, self.hidden_size, dropout=config.dropout)
        self.word_stress_error_head = RegressionHead(self.hidden_size + 2, self.hidden_size, dropout=config.dropout)
        self.word_total_head = RegressionHead(self.hidden_size + 4, self.hidden_size, dropout=config.dropout)

        self.sentence_accuracy_head = RegressionHead(self.hidden_size + 6, self.hidden_size, dropout=config.dropout)
        self.sentence_completeness_head = RegressionHead(self.hidden_size + 6, self.hidden_size, dropout=config.dropout)
        self.sentence_fluency_head = RegressionHead(self.hidden_size + 6, self.hidden_size, dropout=config.dropout)
        self.sentence_prosodic_head = RegressionHead(self.hidden_size + 6, self.hidden_size, dropout=config.dropout)
        self.sentence_total_head = RegressionHead(self.hidden_size + 6, self.hidden_size, dropout=config.dropout)

        self.ctc_head = nn.Linear(self.hidden_size, phone_vocab_size)
        self._configure_encoder_training()

    def _configure_encoder_training(self) -> None:
        if not self.config.freeze_encoder:
            return
        for parameter in self.encoder.parameters():
            parameter.requires_grad = False

        encoder_layers = getattr(getattr(self.encoder, "encoder", None), "layers", None)
        if encoder_layers is not None and self.config.unfreeze_last_n_layers > 0:
            for layer in encoder_layers[-self.config.unfreeze_last_n_layers :]:
                for parameter in layer.parameters():
                    parameter.requires_grad = True

        feature_projection = getattr(self.encoder, "feature_projection", None)
        if feature_projection is not None and self.config.unfreeze_last_n_layers > 0:
            for parameter in feature_projection.parameters():
                parameter.requires_grad = True

    def _pool_segment(self, sequence: torch.Tensor) -> torch.Tensor:
        if sequence.size(0) == 0:
            sequence = sequence.new_zeros((1, sequence.size(-1)))
        mask = torch.ones((1, sequence.size(0)), dtype=torch.bool, device=sequence.device)
        return self.segment_pool(sequence.unsqueeze(0), mask).squeeze(0)

    def forward(self, batch: dict[str, Any]) -> dict[str, Any]:
        inputs = batch["inputs"]
        encoder_outputs = self.encoder(
            input_values=inputs["input_values"],
            attention_mask=inputs.get("attention_mask"),
            output_hidden_states=True,
            return_dict=True,
        )
        hidden_states = self.layer_mixer(encoder_outputs.hidden_states)

        input_lengths = (
            inputs["attention_mask"].sum(dim=-1)
            if "attention_mask" in inputs
            else torch.full(
                (hidden_states.size(0),),
                fill_value=inputs["input_values"].size(1),
                dtype=torch.long,
                device=hidden_states.device,
            )
        )
        frame_lengths = self.encoder._get_feat_extract_output_lengths(input_lengths.to(torch.long)).to(hidden_states.device)
        ctc_logits = self.ctc_head(hidden_states)

        phone_predictions: list[torch.Tensor] = []
        phone_targets: list[torch.Tensor] = []
        word_accuracy_predictions: list[torch.Tensor] = []
        word_accuracy_targets: list[torch.Tensor] = []
        word_total_predictions: list[torch.Tensor] = []
        word_total_targets: list[torch.Tensor] = []
        word_stress_error_logits: list[torch.Tensor] = []
        word_stress_error_targets: list[torch.Tensor] = []
        sentence_targets: dict[str, list[torch.Tensor]] = {
            "accuracy": [],
            "completeness": [],
            "fluency": [],
            "prosodic": [],
            "total": [],
        }
        sentence_predictions: dict[str, list[torch.Tensor]] = {
            "accuracy": [],
            "completeness": [],
            "fluency": [],
            "prosodic": [],
            "total": [],
        }

        phone_rows: list[dict[str, Any]] = []
        word_rows: list[dict[str, Any]] = []
        utterance_rows: list[dict[str, Any]] = []

        for batch_index, item in enumerate(batch["items"]):
            valid_frames = int(frame_lengths[batch_index].item())
            utterance_hidden = hidden_states[batch_index, :valid_frames]
            word_weights = [max(len(word["phones"]), 1) for word in item["words"]]
            word_spans = weighted_spans(valid_frames, word_weights)
            sentence_feature_tensor = torch.as_tensor(
                item["sentence_features"], dtype=utterance_hidden.dtype, device=utterance_hidden.device
            )

            word_representations: list[torch.Tensor] = []
            word_accuracy_values: list[torch.Tensor] = []
            word_stress_values: list[torch.Tensor] = []
            word_total_values: list[torch.Tensor] = []

            for word, word_span in zip(item["words"], word_spans, strict=True):
                phone_spans_local = weighted_spans(word_span[1] - word_span[0], [1] * len(word["phones"]))
                phone_representations: list[torch.Tensor] = []
                current_phone_predictions: list[torch.Tensor] = []

                for phone, local_span in zip(word["phones"], phone_spans_local, strict=True):
                    start = word_span[0] + local_span[0]
                    end = word_span[0] + local_span[1]
                    start, end = clip_span(start, end, valid_frames)
                    segment = utterance_hidden[start:end]
                    pooled_segment = self._pool_segment(segment)
                    phone_feature_vector = torch.as_tensor(
                        phone["features"], dtype=utterance_hidden.dtype, device=utterance_hidden.device
                    )
                    phone_id = torch.tensor(phone["phone_id"], dtype=torch.long, device=utterance_hidden.device)
                    phone_representation = self.phone_fuse_norm(
                        pooled_segment
                        + self.phone_embedding(phone_id)
                        + self.phone_feature_proj(phone_feature_vector)
                    )
                    phone_prediction = self.phone_head(phone_representation).squeeze(-1)

                    phone_representations.append(phone_representation)
                    current_phone_predictions.append(phone_prediction)
                    phone_predictions.append(phone_prediction)
                    phone_targets.append(
                        torch.tensor(phone["target_accuracy"], dtype=utterance_hidden.dtype, device=utterance_hidden.device)
                    )
                    phone_rows.append(
                        {
                            "utt_id": item["utt_id"],
                            "split": item["split"],
                            "speaker_id": item["speaker_id"],
                            "age_group": item["age_group"],
                            "gender": item["gender"],
                            "word_index": word["index"],
                            "phone_index_in_word": int(len(current_phone_predictions) - 1),
                            "phone_symbol": phone["symbol"],
                            "target_phone_accuracy": float(phone["target_accuracy"]),
                            "pred_phone_accuracy": float(phone_prediction.detach().cpu().clamp(0.0, 2.0).item()),
                        }
                    )

                phone_tensor = torch.stack(phone_representations, dim=0)
                phone_mask = torch.ones((1, phone_tensor.size(0)), dtype=torch.bool, device=utterance_hidden.device)
                pooled_word = self.segment_pool(phone_tensor.unsqueeze(0), phone_mask).squeeze(0)
                word_feature_vector = torch.as_tensor(
                    word["features"], dtype=utterance_hidden.dtype, device=utterance_hidden.device
                )
                word_id = torch.tensor(word["word_id"], dtype=torch.long, device=utterance_hidden.device)
                word_position = torch.tensor(
                    min(word["index"], self.config.max_word_positions - 1),
                    dtype=torch.long,
                    device=utterance_hidden.device,
                )
                word_representation = self.word_fuse_norm(
                    pooled_word
                    + self.word_embedding(word_id)
                    + self.word_feature_proj(word_feature_vector)
                    + self.word_position_embedding(word_position)
                )
                phone_prediction_tensor = torch.stack(current_phone_predictions, dim=0)
                word_aux = torch.stack(
                    [
                        phone_prediction_tensor.mean(),
                        phone_prediction_tensor.std(unbiased=False),
                        phone_prediction_tensor.min(),
                        phone_prediction_tensor.max(),
                    ]
                )
                stress_aux = torch.stack(
                    [
                        phone_prediction_tensor.mean(),
                        phone_prediction_tensor.min(),
                    ]
                )
                word_accuracy_prediction = self.word_accuracy_head(
                    torch.cat([word_representation, word_aux], dim=0)
                ).squeeze(-1)
                word_total_prediction = self.word_total_head(torch.cat([word_representation, word_aux], dim=0)).squeeze(-1)
                word_stress_error_logit = self.word_stress_error_head(
                    torch.cat([word_representation, stress_aux], dim=0)
                ).squeeze(-1)
                word_stress_prediction = 10.0 - 5.0 * torch.sigmoid(word_stress_error_logit)

                word_representations.append(word_representation)
                word_accuracy_values.append(word_accuracy_prediction)
                word_stress_values.append(word_stress_prediction)
                word_total_values.append(word_total_prediction)

                word_accuracy_predictions.append(word_accuracy_prediction)
                word_accuracy_targets.append(
                    torch.tensor(word["targets"]["accuracy"], dtype=utterance_hidden.dtype, device=utterance_hidden.device)
                )
                word_total_predictions.append(word_total_prediction)
                word_total_targets.append(
                    torch.tensor(word["targets"]["total"], dtype=utterance_hidden.dtype, device=utterance_hidden.device)
                )
                word_stress_error_logits.append(word_stress_error_logit)
                word_stress_error_targets.append(
                    torch.tensor(
                        1.0 if word["targets"]["stress"] < 7.5 else 0.0,
                        dtype=utterance_hidden.dtype,
                        device=utterance_hidden.device,
                    )
                )
                word_rows.append(
                    {
                        "utt_id": item["utt_id"],
                        "split": item["split"],
                        "speaker_id": item["speaker_id"],
                        "age_group": item["age_group"],
                        "gender": item["gender"],
                        "word_index": word["index"],
                        "word_text": word["text"],
                        "target_word_accuracy": float(word["targets"]["accuracy"]),
                        "pred_word_accuracy": float(word_accuracy_prediction.detach().cpu().clamp(0.0, 10.0).item()),
                        "target_word_stress": float(word["targets"]["stress"]),
                        "pred_word_stress": float(word_stress_prediction.detach().cpu().item()),
                        "target_word_total": float(word["targets"]["total"]),
                        "pred_word_total": float(word_total_prediction.detach().cpu().clamp(0.0, 10.0).item()),
                    }
                )

            word_sequence = torch.stack(word_representations, dim=0).unsqueeze(0)
            word_mask = torch.ones((1, word_sequence.size(1)), dtype=torch.bool, device=utterance_hidden.device)
            encoded_words = self.word_encoder(word_sequence)
            pooled_sentence = self.sentence_pool(encoded_words, word_mask).squeeze(0)
            word_accuracy_tensor = torch.stack(word_accuracy_values, dim=0)
            word_stress_tensor = torch.stack(word_stress_values, dim=0)
            word_total_tensor = torch.stack(word_total_values, dim=0)
            sentence_aux = torch.stack(
                [
                    word_accuracy_tensor.mean(),
                    word_accuracy_tensor.std(unbiased=False),
                    word_stress_tensor.mean(),
                    word_total_tensor.mean(),
                    word_total_tensor.min(),
                    word_total_tensor.max(),
                ]
            )
            sentence_representation = self.sentence_fuse_norm(
                pooled_sentence + self.sentence_feature_proj(sentence_feature_tensor)
            )

            sentence_accuracy_prediction = self.sentence_accuracy_head(
                torch.cat([sentence_representation, sentence_aux], dim=0)
            ).squeeze(-1)
            sentence_completeness_prediction = self.sentence_completeness_head(
                torch.cat([sentence_representation, sentence_aux], dim=0)
            ).squeeze(-1)
            sentence_fluency_prediction = self.sentence_fluency_head(
                torch.cat([sentence_representation, sentence_aux], dim=0)
            ).squeeze(-1)
            sentence_prosodic_prediction = self.sentence_prosodic_head(
                torch.cat([sentence_representation, sentence_aux], dim=0)
            ).squeeze(-1)
            sentence_total_prediction = self.sentence_total_head(
                torch.cat([sentence_representation, sentence_aux], dim=0)
            ).squeeze(-1)

            sentence_predictions["accuracy"].append(sentence_accuracy_prediction)
            sentence_predictions["completeness"].append(sentence_completeness_prediction)
            sentence_predictions["fluency"].append(sentence_fluency_prediction)
            sentence_predictions["prosodic"].append(sentence_prosodic_prediction)
            sentence_predictions["total"].append(sentence_total_prediction)

            sentence_targets["accuracy"].append(
                torch.tensor(
                    item["sentence_targets"]["accuracy"], dtype=utterance_hidden.dtype, device=utterance_hidden.device
                )
            )
            sentence_targets["completeness"].append(
                torch.tensor(
                    item["sentence_targets"]["completeness"],
                    dtype=utterance_hidden.dtype,
                    device=utterance_hidden.device,
                )
            )
            sentence_targets["fluency"].append(
                torch.tensor(
                    item["sentence_targets"]["fluency"], dtype=utterance_hidden.dtype, device=utterance_hidden.device
                )
            )
            sentence_targets["prosodic"].append(
                torch.tensor(
                    item["sentence_targets"]["prosodic"], dtype=utterance_hidden.dtype, device=utterance_hidden.device
                )
            )
            sentence_targets["total"].append(
                torch.tensor(
                    item["sentence_targets"]["total"], dtype=utterance_hidden.dtype, device=utterance_hidden.device
                )
            )

            utterance_rows.append(
                {
                    "utt_id": item["utt_id"],
                    "split": item["split"],
                    "speaker_id": item["speaker_id"],
                    "age_group": item["age_group"],
                    "gender": item["gender"],
                    "text": item["text"],
                    "target_sentence_accuracy": float(item["sentence_targets"]["accuracy"]),
                    "pred_sentence_accuracy": float(
                        sentence_accuracy_prediction.detach().cpu().clamp(0.0, 10.0).item()
                    ),
                    "target_sentence_completeness": float(item["sentence_targets"]["completeness"]),
                    "pred_sentence_completeness": float(
                        sentence_completeness_prediction.detach().cpu().clamp(0.0, 10.0).item()
                    ),
                    "target_sentence_fluency": float(item["sentence_targets"]["fluency"]),
                    "pred_sentence_fluency": float(
                        sentence_fluency_prediction.detach().cpu().clamp(0.0, 10.0).item()
                    ),
                    "target_sentence_prosodic": float(item["sentence_targets"]["prosodic"]),
                    "pred_sentence_prosodic": float(
                        sentence_prosodic_prediction.detach().cpu().clamp(0.0, 10.0).item()
                    ),
                    "target_sentence_total": float(item["sentence_targets"]["total"]),
                    "pred_sentence_total": float(sentence_total_prediction.detach().cpu().clamp(0.0, 10.0).item()),
                }
            )

        return {
            "ctc_logits": ctc_logits,
            "frame_lengths": frame_lengths,
            "phone_predictions": torch.stack(phone_predictions) if phone_predictions else hidden_states.new_empty(0),
            "phone_targets": torch.stack(phone_targets) if phone_targets else hidden_states.new_empty(0),
            "word_accuracy_predictions": (
                torch.stack(word_accuracy_predictions) if word_accuracy_predictions else hidden_states.new_empty(0)
            ),
            "word_accuracy_targets": (
                torch.stack(word_accuracy_targets) if word_accuracy_targets else hidden_states.new_empty(0)
            ),
            "word_total_predictions": (
                torch.stack(word_total_predictions) if word_total_predictions else hidden_states.new_empty(0)
            ),
            "word_total_targets": torch.stack(word_total_targets) if word_total_targets else hidden_states.new_empty(0),
            "word_stress_error_logits": (
                torch.stack(word_stress_error_logits) if word_stress_error_logits else hidden_states.new_empty(0)
            ),
            "word_stress_error_targets": (
                torch.stack(word_stress_error_targets) if word_stress_error_targets else hidden_states.new_empty(0)
            ),
            "sentence_predictions": {
                name: torch.stack(values) if values else hidden_states.new_empty(0)
                for name, values in sentence_predictions.items()
            },
            "sentence_targets": {
                name: torch.stack(values) if values else hidden_states.new_empty(0)
                for name, values in sentence_targets.items()
            },
            "rows": {
                "phones": phone_rows,
                "words": word_rows,
                "utterances": utterance_rows,
            },
        }


class ReferenceConditionedTransformerModel(nn.Module):
    def __init__(self, config: ModelConfig, phone_vocab_size: int, word_vocab_size: int) -> None:
        super().__init__()
        self.config = config
        self.backbone = SpeechBackbone(config)
        self.hidden_size = self.backbone.hidden_size

        self.phone_embedding = nn.Embedding(phone_vocab_size, self.hidden_size)
        self.word_embedding = nn.Embedding(word_vocab_size, self.hidden_size)
        self.word_position_embedding = nn.Embedding(config.max_word_positions, self.hidden_size)
        self.phone_position_embedding = nn.Embedding(config.max_phone_positions, self.hidden_size)

        self.phone_feature_proj = nn.Sequential(
            nn.Linear(6, self.hidden_size),
            nn.LayerNorm(self.hidden_size),
            nn.GELU(),
        )
        self.word_feature_proj = nn.Sequential(
            nn.Linear(6, self.hidden_size),
            nn.LayerNorm(self.hidden_size),
            nn.GELU(),
        )
        self.sentence_feature_proj = nn.Sequential(
            nn.Linear(12, self.hidden_size),
            nn.LayerNorm(self.hidden_size),
            nn.GELU(),
        )

        self.segment_pool = AttentionPool(self.hidden_size)
        self.sentence_pool = AttentionPool(self.hidden_size)

        self.reference_phone_norm = nn.LayerNorm(self.hidden_size)
        self.acoustic_phone_norm = nn.LayerNorm(self.hidden_size)
        self.reference_word_norm = nn.LayerNorm(self.hidden_size)
        self.acoustic_word_norm = nn.LayerNorm(self.hidden_size)
        self.word_context_norm = nn.LayerNorm(self.hidden_size)
        self.sentence_fuse_norm = nn.LayerNorm(self.hidden_size)

        self.phone_context_encoder = build_transformer_encoder(
            hidden_size=self.hidden_size,
            heads=config.word_encoder_heads,
            layers=config.phone_context_layers,
            dropout=config.dropout,
        )
        self.reference_word_encoder = build_transformer_encoder(
            hidden_size=self.hidden_size,
            heads=config.word_encoder_heads,
            layers=config.reference_word_encoder_layers,
            dropout=config.dropout,
        )
        self.sentence_encoder = build_transformer_encoder(
            hidden_size=self.hidden_size,
            heads=config.word_encoder_heads,
            layers=config.sentence_encoder_layers,
            dropout=config.dropout,
        )
        self.reference_cross_attention = nn.MultiheadAttention(
            embed_dim=self.hidden_size,
            num_heads=config.cross_attention_heads,
            dropout=config.dropout,
            batch_first=True,
        )
        self.word_cross_fusion = nn.Sequential(
            nn.Linear(self.hidden_size * 3, self.hidden_size),
            nn.GELU(),
            nn.Dropout(config.dropout),
            nn.Linear(self.hidden_size, self.hidden_size),
        )

        self.phone_head = RegressionHead(self.hidden_size, self.hidden_size, dropout=config.dropout)
        self.word_accuracy_head = BoundedRegressionHead(
            self.hidden_size + 4, self.hidden_size, max_value=10.0, dropout=config.dropout
        )
        self.word_stress_head = BoundedRegressionHead(
            self.hidden_size + 4, self.hidden_size, max_value=10.0, dropout=config.dropout
        )
        self.word_total_head = BoundedRegressionHead(
            self.hidden_size + 4, self.hidden_size, max_value=10.0, dropout=config.dropout
        )

        self.sentence_accuracy_head = BoundedRegressionHead(
            self.hidden_size + 6, self.hidden_size, max_value=10.0, dropout=config.dropout
        )
        self.sentence_completeness_head = BoundedRegressionHead(
            self.hidden_size + 6, self.hidden_size, max_value=10.0, dropout=config.dropout
        )
        self.sentence_fluency_head = BoundedRegressionHead(
            self.hidden_size + 6, self.hidden_size, max_value=10.0, dropout=config.dropout
        )
        self.sentence_prosodic_head = BoundedRegressionHead(
            self.hidden_size + 6, self.hidden_size, max_value=10.0, dropout=config.dropout
        )
        self.sentence_total_head = BoundedRegressionHead(
            self.hidden_size + 6, self.hidden_size, max_value=10.0, dropout=config.dropout
        )

        self.ctc_head = nn.Linear(self.hidden_size, phone_vocab_size) if self.backbone.supports_ctc else None

    def _pool_segment(self, sequence: torch.Tensor) -> torch.Tensor:
        if sequence.size(0) == 0:
            sequence = sequence.new_zeros((1, self.hidden_size))
        mask = torch.ones((1, sequence.size(0)), dtype=torch.bool, device=sequence.device)
        return self.segment_pool(sequence.unsqueeze(0), mask).squeeze(0)

    def _reference_phone_representation(
        self,
        utterance_hidden: torch.Tensor,
        phone: dict[str, Any],
        phone_position_in_word: int,
        segment: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        pooled_segment = self._pool_segment(segment)
        phone_feature_vector = torch.as_tensor(
            phone["features"], dtype=utterance_hidden.dtype, device=utterance_hidden.device
        )
        phone_id = torch.tensor(phone["phone_id"], dtype=torch.long, device=utterance_hidden.device)
        phone_position = torch.tensor(
            min(phone_position_in_word, self.config.max_phone_positions - 1),
            dtype=torch.long,
            device=utterance_hidden.device,
        )
        lexical_phone = self.reference_phone_norm(
            self.phone_embedding(phone_id)
            + self.phone_position_embedding(phone_position)
            + self.phone_feature_proj(phone_feature_vector)
        )
        acoustic_phone = self.acoustic_phone_norm(pooled_segment + lexical_phone)
        return lexical_phone, acoustic_phone

    def forward(self, batch: dict[str, Any]) -> dict[str, Any]:
        hidden_states, frame_lengths = self.backbone(batch["inputs"])
        ctc_logits = self.ctc_head(hidden_states) if self.ctc_head is not None else hidden_states.new_empty(0)

        phone_predictions: list[torch.Tensor] = []
        phone_targets: list[torch.Tensor] = []
        word_accuracy_predictions: list[torch.Tensor] = []
        word_accuracy_targets: list[torch.Tensor] = []
        word_stress_predictions: list[torch.Tensor] = []
        word_stress_targets: list[torch.Tensor] = []
        word_total_predictions: list[torch.Tensor] = []
        word_total_targets: list[torch.Tensor] = []
        sentence_targets: dict[str, list[torch.Tensor]] = {
            "accuracy": [],
            "completeness": [],
            "fluency": [],
            "prosodic": [],
            "total": [],
        }
        sentence_predictions: dict[str, list[torch.Tensor]] = {
            "accuracy": [],
            "completeness": [],
            "fluency": [],
            "prosodic": [],
            "total": [],
        }

        phone_rows: list[dict[str, Any]] = []
        word_rows: list[dict[str, Any]] = []
        utterance_rows: list[dict[str, Any]] = []

        for batch_index, item in enumerate(batch["items"]):
            valid_frames = int(frame_lengths[batch_index].item())
            utterance_hidden = hidden_states[batch_index, :valid_frames]
            word_weights = [max(len(word["phones"]), 1) for word in item["words"]]
            word_spans = weighted_spans(valid_frames, word_weights)
            sentence_feature_tensor = torch.as_tensor(
                item["sentence_features"], dtype=utterance_hidden.dtype, device=utterance_hidden.device
            )

            acoustic_word_representations: list[torch.Tensor] = []
            reference_word_representations: list[torch.Tensor] = []
            word_aux_features: list[torch.Tensor] = []

            for word, word_span in zip(item["words"], word_spans, strict=True):
                phone_spans_local = weighted_spans(word_span[1] - word_span[0], [1] * len(word["phones"]))
                acoustic_phone_representations: list[torch.Tensor] = []
                reference_phone_inputs: list[torch.Tensor] = []
                current_phone_predictions: list[torch.Tensor] = []

                for phone_index_in_word, (phone, local_span) in enumerate(
                    zip(word["phones"], phone_spans_local, strict=True)
                ):
                    start = word_span[0] + local_span[0]
                    end = word_span[0] + local_span[1]
                    start, end = clip_span(start, end, valid_frames)
                    segment = utterance_hidden[start:end]
                    reference_phone, acoustic_phone = self._reference_phone_representation(
                        utterance_hidden=utterance_hidden,
                        phone=phone,
                        phone_position_in_word=phone_index_in_word,
                        segment=segment,
                    )
                    phone_prediction = self.phone_head(acoustic_phone).squeeze(-1)

                    reference_phone_inputs.append(reference_phone)
                    acoustic_phone_representations.append(acoustic_phone)
                    current_phone_predictions.append(phone_prediction)
                    phone_predictions.append(phone_prediction)
                    phone_targets.append(
                        torch.tensor(phone["target_accuracy"], dtype=utterance_hidden.dtype, device=utterance_hidden.device)
                    )
                    phone_rows.append(
                        {
                            "utt_id": item["utt_id"],
                            "split": item["split"],
                            "speaker_id": item["speaker_id"],
                            "age_group": item["age_group"],
                            "gender": item["gender"],
                            "word_index": word["index"],
                            "phone_index_in_word": phone_index_in_word,
                            "phone_symbol": phone["symbol"],
                            "target_phone_accuracy": float(phone["target_accuracy"]),
                            "pred_phone_accuracy": float(phone_prediction.detach().cpu().clamp(0.0, 2.0).item()),
                        }
                    )

                acoustic_phone_tensor = torch.stack(acoustic_phone_representations, dim=0)
                reference_phone_tensor = torch.stack(reference_phone_inputs, dim=0).unsqueeze(0)
                phone_mask = torch.ones((1, acoustic_phone_tensor.size(0)), dtype=torch.bool, device=utterance_hidden.device)
                encoded_reference_phones = self.phone_context_encoder(reference_phone_tensor).squeeze(0)

                pooled_acoustic_word = self.segment_pool(acoustic_phone_tensor.unsqueeze(0), phone_mask).squeeze(0)
                pooled_reference_word = self.segment_pool(encoded_reference_phones.unsqueeze(0), phone_mask).squeeze(0)
                word_feature_vector = torch.as_tensor(
                    word["features"], dtype=utterance_hidden.dtype, device=utterance_hidden.device
                )
                word_id = torch.tensor(word["word_id"], dtype=torch.long, device=utterance_hidden.device)
                word_position = torch.tensor(
                    min(word["index"], self.config.max_word_positions - 1),
                    dtype=torch.long,
                    device=utterance_hidden.device,
                )
                lexical_word = self.word_embedding(word_id) + self.word_position_embedding(word_position)
                projected_word_features = self.word_feature_proj(word_feature_vector)

                acoustic_word = self.acoustic_word_norm(pooled_acoustic_word + lexical_word + projected_word_features)
                reference_word = self.reference_word_norm(pooled_reference_word + lexical_word + projected_word_features)
                phone_prediction_tensor = torch.stack(current_phone_predictions, dim=0)
                word_aux = torch.stack(
                    [
                        phone_prediction_tensor.mean(),
                        phone_prediction_tensor.std(unbiased=False),
                        phone_prediction_tensor.min(),
                        phone_prediction_tensor.max(),
                    ]
                )

                acoustic_word_representations.append(acoustic_word)
                reference_word_representations.append(reference_word)
                word_aux_features.append(word_aux)

            acoustic_word_sequence = torch.stack(acoustic_word_representations, dim=0).unsqueeze(0)
            reference_word_sequence = torch.stack(reference_word_representations, dim=0).unsqueeze(0)
            word_mask = torch.ones((1, acoustic_word_sequence.size(1)), dtype=torch.bool, device=utterance_hidden.device)

            encoded_reference_words = self.reference_word_encoder(reference_word_sequence)
            cross_context, _ = self.reference_cross_attention(
                query=acoustic_word_sequence,
                key=encoded_reference_words,
                value=encoded_reference_words,
                need_weights=False,
            )
            fusion_delta = self.word_cross_fusion(
                torch.cat([acoustic_word_sequence, encoded_reference_words, cross_context], dim=-1)
            )
            fused_word_sequence = self.word_context_norm(
                acoustic_word_sequence + encoded_reference_words + cross_context + fusion_delta
            )
            contextual_words = self.sentence_encoder(fused_word_sequence)

            word_accuracy_values: list[torch.Tensor] = []
            word_stress_values: list[torch.Tensor] = []
            word_total_values: list[torch.Tensor] = []

            for word_index, (word, word_aux) in enumerate(zip(item["words"], word_aux_features, strict=True)):
                contextual_word = contextual_words[0, word_index]
                word_input = torch.cat([contextual_word, word_aux], dim=0)
                word_accuracy_prediction = self.word_accuracy_head(word_input).squeeze(-1)
                word_stress_prediction = self.word_stress_head(word_input).squeeze(-1)
                word_total_prediction = self.word_total_head(word_input).squeeze(-1)

                word_accuracy_predictions.append(word_accuracy_prediction)
                word_accuracy_targets.append(
                    torch.tensor(word["targets"]["accuracy"], dtype=utterance_hidden.dtype, device=utterance_hidden.device)
                )
                word_stress_predictions.append(word_stress_prediction)
                word_stress_targets.append(
                    torch.tensor(word["targets"]["stress"], dtype=utterance_hidden.dtype, device=utterance_hidden.device)
                )
                word_total_predictions.append(word_total_prediction)
                word_total_targets.append(
                    torch.tensor(word["targets"]["total"], dtype=utterance_hidden.dtype, device=utterance_hidden.device)
                )

                word_accuracy_values.append(word_accuracy_prediction)
                word_stress_values.append(word_stress_prediction)
                word_total_values.append(word_total_prediction)

                word_rows.append(
                    {
                        "utt_id": item["utt_id"],
                        "split": item["split"],
                        "speaker_id": item["speaker_id"],
                        "age_group": item["age_group"],
                        "gender": item["gender"],
                        "word_index": word["index"],
                        "word_text": word["text"],
                        "target_word_accuracy": float(word["targets"]["accuracy"]),
                        "pred_word_accuracy": float(word_accuracy_prediction.detach().cpu().item()),
                        "target_word_stress": float(word["targets"]["stress"]),
                        "pred_word_stress": float(word_stress_prediction.detach().cpu().item()),
                        "target_word_total": float(word["targets"]["total"]),
                        "pred_word_total": float(word_total_prediction.detach().cpu().item()),
                    }
                )

            pooled_sentence = self.sentence_pool(contextual_words, word_mask).squeeze(0)
            pooled_reference_sentence = self.sentence_pool(encoded_reference_words, word_mask).squeeze(0)
            word_accuracy_tensor = torch.stack(word_accuracy_values, dim=0)
            word_stress_tensor = torch.stack(word_stress_values, dim=0)
            word_total_tensor = torch.stack(word_total_values, dim=0)
            sentence_aux = torch.stack(
                [
                    word_accuracy_tensor.mean(),
                    word_accuracy_tensor.std(unbiased=False),
                    word_stress_tensor.mean(),
                    word_total_tensor.mean(),
                    word_total_tensor.min(),
                    word_total_tensor.max(),
                ]
            )
            sentence_representation = self.sentence_fuse_norm(
                pooled_sentence + pooled_reference_sentence + self.sentence_feature_proj(sentence_feature_tensor)
            )

            sentence_accuracy_prediction = self.sentence_accuracy_head(
                torch.cat([sentence_representation, sentence_aux], dim=0)
            ).squeeze(-1)
            sentence_completeness_prediction = self.sentence_completeness_head(
                torch.cat([sentence_representation, sentence_aux], dim=0)
            ).squeeze(-1)
            sentence_fluency_prediction = self.sentence_fluency_head(
                torch.cat([sentence_representation, sentence_aux], dim=0)
            ).squeeze(-1)
            sentence_prosodic_prediction = self.sentence_prosodic_head(
                torch.cat([sentence_representation, sentence_aux], dim=0)
            ).squeeze(-1)
            sentence_total_prediction = self.sentence_total_head(
                torch.cat([sentence_representation, sentence_aux], dim=0)
            ).squeeze(-1)

            sentence_predictions["accuracy"].append(sentence_accuracy_prediction)
            sentence_predictions["completeness"].append(sentence_completeness_prediction)
            sentence_predictions["fluency"].append(sentence_fluency_prediction)
            sentence_predictions["prosodic"].append(sentence_prosodic_prediction)
            sentence_predictions["total"].append(sentence_total_prediction)

            sentence_targets["accuracy"].append(
                torch.tensor(
                    item["sentence_targets"]["accuracy"], dtype=utterance_hidden.dtype, device=utterance_hidden.device
                )
            )
            sentence_targets["completeness"].append(
                torch.tensor(
                    item["sentence_targets"]["completeness"],
                    dtype=utterance_hidden.dtype,
                    device=utterance_hidden.device,
                )
            )
            sentence_targets["fluency"].append(
                torch.tensor(
                    item["sentence_targets"]["fluency"], dtype=utterance_hidden.dtype, device=utterance_hidden.device
                )
            )
            sentence_targets["prosodic"].append(
                torch.tensor(
                    item["sentence_targets"]["prosodic"], dtype=utterance_hidden.dtype, device=utterance_hidden.device
                )
            )
            sentence_targets["total"].append(
                torch.tensor(
                    item["sentence_targets"]["total"], dtype=utterance_hidden.dtype, device=utterance_hidden.device
                )
            )

            utterance_rows.append(
                {
                    "utt_id": item["utt_id"],
                    "split": item["split"],
                    "speaker_id": item["speaker_id"],
                    "age_group": item["age_group"],
                    "gender": item["gender"],
                    "text": item["text"],
                    "target_sentence_accuracy": float(item["sentence_targets"]["accuracy"]),
                    "pred_sentence_accuracy": float(sentence_accuracy_prediction.detach().cpu().item()),
                    "target_sentence_completeness": float(item["sentence_targets"]["completeness"]),
                    "pred_sentence_completeness": float(sentence_completeness_prediction.detach().cpu().item()),
                    "target_sentence_fluency": float(item["sentence_targets"]["fluency"]),
                    "pred_sentence_fluency": float(sentence_fluency_prediction.detach().cpu().item()),
                    "target_sentence_prosodic": float(item["sentence_targets"]["prosodic"]),
                    "pred_sentence_prosodic": float(sentence_prosodic_prediction.detach().cpu().item()),
                    "target_sentence_total": float(item["sentence_targets"]["total"]),
                    "pred_sentence_total": float(sentence_total_prediction.detach().cpu().item()),
                }
            )

        return {
            "ctc_logits": ctc_logits,
            "frame_lengths": frame_lengths,
            "phone_predictions": torch.stack(phone_predictions) if phone_predictions else hidden_states.new_empty(0),
            "phone_targets": torch.stack(phone_targets) if phone_targets else hidden_states.new_empty(0),
            "word_accuracy_predictions": (
                torch.stack(word_accuracy_predictions) if word_accuracy_predictions else hidden_states.new_empty(0)
            ),
            "word_accuracy_targets": (
                torch.stack(word_accuracy_targets) if word_accuracy_targets else hidden_states.new_empty(0)
            ),
            "word_stress_predictions": (
                torch.stack(word_stress_predictions) if word_stress_predictions else hidden_states.new_empty(0)
            ),
            "word_stress_targets": (
                torch.stack(word_stress_targets) if word_stress_targets else hidden_states.new_empty(0)
            ),
            "word_total_predictions": (
                torch.stack(word_total_predictions) if word_total_predictions else hidden_states.new_empty(0)
            ),
            "word_total_targets": torch.stack(word_total_targets) if word_total_targets else hidden_states.new_empty(0),
            "sentence_predictions": {
                name: torch.stack(values) if values else hidden_states.new_empty(0)
                for name, values in sentence_predictions.items()
            },
            "sentence_targets": {
                name: torch.stack(values) if values else hidden_states.new_empty(0)
                for name, values in sentence_targets.items()
            },
            "rows": {
                "phones": phone_rows,
                "words": word_rows,
                "utterances": utterance_rows,
            },
        }


class PhoneAwareTransformerModel(nn.Module):
    def __init__(self, config: ModelConfig, phone_vocab_size: int, word_vocab_size: int) -> None:
        super().__init__()
        self.config = config
        self.backbone = SpeechBackbone(config)
        self.hidden_size = self.backbone.hidden_size

        self.phone_embedding = nn.Embedding(phone_vocab_size, self.hidden_size)
        self.word_embedding = nn.Embedding(word_vocab_size, self.hidden_size)
        self.word_position_embedding = nn.Embedding(config.max_word_positions, self.hidden_size)
        self.phone_position_embedding = nn.Embedding(config.max_phone_positions, self.hidden_size)

        self.phone_feature_proj = nn.Sequential(
            nn.Linear(6, self.hidden_size),
            nn.LayerNorm(self.hidden_size),
            nn.GELU(),
        )
        self.word_feature_proj = nn.Sequential(
            nn.Linear(6, self.hidden_size),
            nn.LayerNorm(self.hidden_size),
            nn.GELU(),
        )
        self.ctc_feature_proj = nn.Sequential(
            nn.Linear(4, self.hidden_size),
            nn.LayerNorm(self.hidden_size),
            nn.GELU(),
        )
        self.sentence_feature_proj = nn.Sequential(
            nn.Linear(12, self.hidden_size),
            nn.LayerNorm(self.hidden_size),
            nn.GELU(),
        )

        self.temporal_refinement = nn.ModuleList(
            [
                ResidualTemporalConvBlock(
                    hidden_size=self.hidden_size,
                    kernel_size=config.temporal_conv_kernel_size,
                    dropout=config.dropout,
                )
                for _ in range(config.phone_refinement_layers)
            ]
        )

        self.segment_pool = AttentionPool(self.hidden_size)
        self.sentence_pool = AttentionPool(self.hidden_size)

        self.reference_phone_norm = nn.LayerNorm(self.hidden_size)
        self.acoustic_phone_norm = nn.LayerNorm(self.hidden_size)
        self.phone_fusion_norm = nn.LayerNorm(self.hidden_size)
        self.reference_word_norm = nn.LayerNorm(self.hidden_size)
        self.acoustic_word_norm = nn.LayerNorm(self.hidden_size)
        self.word_context_norm = nn.LayerNorm(self.hidden_size)
        self.sentence_fuse_norm = nn.LayerNorm(self.hidden_size)

        self.phone_query_attention = nn.MultiheadAttention(
            embed_dim=self.hidden_size,
            num_heads=config.cross_attention_heads,
            dropout=config.dropout,
            batch_first=True,
        )
        self.reference_phone_encoder = build_transformer_encoder(
            hidden_size=self.hidden_size,
            heads=config.word_encoder_heads,
            layers=config.phone_context_layers,
            dropout=config.dropout,
        )
        self.acoustic_phone_encoder = build_transformer_encoder(
            hidden_size=self.hidden_size,
            heads=config.word_encoder_heads,
            layers=config.phone_context_layers,
            dropout=config.dropout,
        )
        self.reference_word_encoder = build_transformer_encoder(
            hidden_size=self.hidden_size,
            heads=config.word_encoder_heads,
            layers=config.reference_word_encoder_layers,
            dropout=config.dropout,
        )
        self.sentence_encoder = build_transformer_encoder(
            hidden_size=self.hidden_size,
            heads=config.word_encoder_heads,
            layers=config.sentence_encoder_layers,
            dropout=config.dropout,
        )
        self.reference_cross_attention = nn.MultiheadAttention(
            embed_dim=self.hidden_size,
            num_heads=config.cross_attention_heads,
            dropout=config.dropout,
            batch_first=True,
        )
        self.word_cross_fusion = nn.Sequential(
            nn.Linear(self.hidden_size * 3, self.hidden_size),
            nn.GELU(),
            nn.Dropout(config.dropout),
            nn.Linear(self.hidden_size, self.hidden_size),
        )
        self.phone_fusion_gate = nn.Sequential(
            nn.Linear(self.hidden_size * 2, self.hidden_size),
            nn.GELU(),
            nn.Dropout(config.dropout),
            nn.Linear(self.hidden_size, self.hidden_size),
            nn.Sigmoid(),
        )

        self.phone_head = RegressionHead(self.hidden_size, self.hidden_size, dropout=config.dropout)
        self.phone_quality_head = nn.Linear(self.hidden_size, 3)
        self.word_accuracy_head = BoundedRegressionHead(
            self.hidden_size + 4, self.hidden_size, max_value=10.0, dropout=config.dropout
        )
        self.word_stress_head = BoundedRegressionHead(
            self.hidden_size + 4, self.hidden_size, max_value=10.0, dropout=config.dropout
        )
        self.word_total_head = BoundedRegressionHead(
            self.hidden_size + 4, self.hidden_size, max_value=10.0, dropout=config.dropout
        )

        self.sentence_accuracy_head = BoundedRegressionHead(
            self.hidden_size + 6, self.hidden_size, max_value=10.0, dropout=config.dropout
        )
        self.sentence_completeness_head = BoundedRegressionHead(
            self.hidden_size + 6, self.hidden_size, max_value=10.0, dropout=config.dropout
        )
        self.sentence_fluency_head = BoundedRegressionHead(
            self.hidden_size + 6, self.hidden_size, max_value=10.0, dropout=config.dropout
        )
        self.sentence_prosodic_head = BoundedRegressionHead(
            self.hidden_size + 6, self.hidden_size, max_value=10.0, dropout=config.dropout
        )
        self.sentence_total_head = BoundedRegressionHead(
            self.hidden_size + 6, self.hidden_size, max_value=10.0, dropout=config.dropout
        )

        self.ctc_head = nn.Linear(self.hidden_size, phone_vocab_size) if self.backbone.supports_ctc else None

    def _refine_hidden_states(self, hidden_states: torch.Tensor) -> torch.Tensor:
        outputs = hidden_states
        for block in self.temporal_refinement:
            outputs = block(outputs)
        return outputs

    def _pool_segment(self, sequence: torch.Tensor) -> torch.Tensor:
        if sequence.size(0) == 0:
            sequence = sequence.new_zeros((1, self.hidden_size))
        mask = torch.ones((1, sequence.size(0)), dtype=torch.bool, device=sequence.device)
        return self.segment_pool(sequence.unsqueeze(0), mask).squeeze(0)

    def _build_lexical_phone(
        self,
        utterance_hidden: torch.Tensor,
        phone: dict[str, Any],
        phone_position_in_word: int,
    ) -> torch.Tensor:
        phone_feature_vector = torch.as_tensor(
            phone["features"], dtype=utterance_hidden.dtype, device=utterance_hidden.device
        )
        phone_id = torch.tensor(phone["phone_id"], dtype=torch.long, device=utterance_hidden.device)
        phone_position = torch.tensor(
            min(phone_position_in_word, self.config.max_phone_positions - 1),
            dtype=torch.long,
            device=utterance_hidden.device,
        )
        return self.reference_phone_norm(
            self.phone_embedding(phone_id)
            + self.phone_position_embedding(phone_position)
            + self.phone_feature_proj(phone_feature_vector)
        )

    def _encode_phone_segment(self, lexical_phone: torch.Tensor, segment: torch.Tensor) -> torch.Tensor:
        if segment.size(0) == 0:
            return lexical_phone
        pooled_segment = self._pool_segment(segment)
        query = lexical_phone.unsqueeze(0).unsqueeze(0)
        key_value = segment.unsqueeze(0)
        attended_segment, _ = self.phone_query_attention(
            query=query,
            key=key_value,
            value=key_value,
            need_weights=False,
        )
        return pooled_segment + attended_segment.squeeze(0).squeeze(0)

    def _build_ctc_phone_features(
        self,
        ctc_log_probs: torch.Tensor | None,
        phone_id: int,
        start: int,
        end: int,
        valid_frames: int,
        dtype: torch.dtype,
        device: torch.device,
    ) -> torch.Tensor:
        if ctc_log_probs is None:
            return torch.zeros(4, dtype=dtype, device=device)

        segment_log_probs = ctc_log_probs[start:end]
        if segment_log_probs.size(0) == 0:
            return torch.zeros(4, dtype=dtype, device=device)

        segment_probs = segment_log_probs.exp()
        canonical_probs = segment_probs[:, phone_id]
        topk_probs = segment_probs.topk(k=min(2, segment_probs.size(-1)), dim=-1).values
        if topk_probs.size(-1) == 1:
            competitor_probs = torch.zeros_like(canonical_probs)
        else:
            best_indices = segment_probs.argmax(dim=-1)
            competitor_probs = torch.where(best_indices == phone_id, topk_probs[:, 1], topk_probs[:, 0])

        return torch.stack(
            [
                canonical_probs.mean(),
                canonical_probs.max(),
                canonical_probs.mean() - competitor_probs.mean(),
                torch.tensor((end - start) / max(valid_frames, 1), dtype=dtype, device=device),
            ]
        )

    def forward(self, batch: dict[str, Any]) -> dict[str, Any]:
        hidden_states, frame_lengths = self.backbone(batch["inputs"])
        hidden_states = self._refine_hidden_states(hidden_states)
        ctc_logits = self.ctc_head(hidden_states) if self.ctc_head is not None else hidden_states.new_empty(0)

        phone_predictions: list[torch.Tensor] = []
        phone_targets: list[torch.Tensor] = []
        phone_quality_logits: list[torch.Tensor] = []
        word_accuracy_predictions: list[torch.Tensor] = []
        word_accuracy_targets: list[torch.Tensor] = []
        word_stress_predictions: list[torch.Tensor] = []
        word_stress_targets: list[torch.Tensor] = []
        word_total_predictions: list[torch.Tensor] = []
        word_total_targets: list[torch.Tensor] = []
        sentence_targets: dict[str, list[torch.Tensor]] = {
            "accuracy": [],
            "completeness": [],
            "fluency": [],
            "prosodic": [],
            "total": [],
        }
        sentence_predictions: dict[str, list[torch.Tensor]] = {
            "accuracy": [],
            "completeness": [],
            "fluency": [],
            "prosodic": [],
            "total": [],
        }

        phone_rows: list[dict[str, Any]] = []
        word_rows: list[dict[str, Any]] = []
        utterance_rows: list[dict[str, Any]] = []

        for batch_index, item in enumerate(batch["items"]):
            valid_frames = int(frame_lengths[batch_index].item())
            utterance_hidden = hidden_states[batch_index, :valid_frames]
            word_weights = [max(len(word["phones"]), 1) for word in item["words"]]
            word_spans = weighted_spans(valid_frames, word_weights)
            ctc_log_probs = ctc_logits[batch_index, :valid_frames].log_softmax(dim=-1) if ctc_logits.numel() else None
            sentence_feature_tensor = torch.as_tensor(
                item["sentence_features"], dtype=utterance_hidden.dtype, device=utterance_hidden.device
            )

            acoustic_word_representations: list[torch.Tensor] = []
            reference_word_representations: list[torch.Tensor] = []
            word_aux_features: list[torch.Tensor] = []

            for word, word_span in zip(item["words"], word_spans, strict=True):
                phone_spans_local = weighted_spans(word_span[1] - word_span[0], [1] * len(word["phones"]))
                acoustic_phone_inputs: list[torch.Tensor] = []
                reference_phone_inputs: list[torch.Tensor] = []

                for phone_index_in_word, (phone, local_span) in enumerate(
                    zip(word["phones"], phone_spans_local, strict=True)
                ):
                    fallback_start = word_span[0] + local_span[0]
                    fallback_end = word_span[0] + local_span[1]
                    fallback_start, fallback_end = clip_span(fallback_start, fallback_end, valid_frames)
                    fallback_segment = utterance_hidden[fallback_start:fallback_end]

                    lexical_phone = self._build_lexical_phone(
                        utterance_hidden=utterance_hidden,
                        phone=phone,
                        phone_position_in_word=phone_index_in_word,
                    )
                    acoustic_phone = self.acoustic_phone_norm(
                        lexical_phone + self._encode_phone_segment(lexical_phone, fallback_segment)
                    )
                    ctc_feature_vector = self._build_ctc_phone_features(
                        ctc_log_probs=ctc_log_probs,
                        phone_id=int(phone["phone_id"]),
                        start=fallback_start,
                        end=fallback_end,
                        valid_frames=valid_frames,
                        dtype=utterance_hidden.dtype,
                        device=utterance_hidden.device,
                    )
                    acoustic_phone = self.acoustic_phone_norm(acoustic_phone + self.ctc_feature_proj(ctc_feature_vector))
                    reference_phone_inputs.append(lexical_phone)
                    acoustic_phone_inputs.append(acoustic_phone)

                acoustic_phone_tensor = torch.stack(acoustic_phone_inputs, dim=0)
                reference_phone_tensor = torch.stack(reference_phone_inputs, dim=0)
                phone_mask = torch.ones((1, acoustic_phone_tensor.size(0)), dtype=torch.bool, device=utterance_hidden.device)
                encoded_acoustic_phones = self.acoustic_phone_encoder(acoustic_phone_tensor.unsqueeze(0)).squeeze(0)
                encoded_reference_phones = self.reference_phone_encoder(reference_phone_tensor.unsqueeze(0)).squeeze(0)

                fused_phone_representations: list[torch.Tensor] = []
                current_phone_predictions: list[torch.Tensor] = []
                for phone_index_in_word, (phone, encoded_acoustic_phone, encoded_reference_phone) in enumerate(
                    zip(word["phones"], encoded_acoustic_phones, encoded_reference_phones, strict=True)
                ):
                    gate = self.phone_fusion_gate(torch.cat([encoded_acoustic_phone, encoded_reference_phone], dim=0))
                    fused_phone = self.phone_fusion_norm(
                        gate * encoded_acoustic_phone
                        + (1.0 - gate) * encoded_reference_phone
                        + encoded_acoustic_phone
                        + encoded_reference_phone
                    )
                    quality_logits = self.phone_quality_head(fused_phone)
                    phone_prediction = self.phone_head(fused_phone).squeeze(-1)

                    fused_phone_representations.append(fused_phone)
                    current_phone_predictions.append(phone_prediction)
                    phone_predictions.append(phone_prediction)
                    phone_targets.append(
                        torch.tensor(phone["target_accuracy"], dtype=utterance_hidden.dtype, device=utterance_hidden.device)
                    )
                    phone_quality_logits.append(quality_logits)
                    phone_rows.append(
                        {
                            "utt_id": item["utt_id"],
                            "split": item["split"],
                            "speaker_id": item["speaker_id"],
                            "age_group": item["age_group"],
                            "gender": item["gender"],
                            "word_index": word["index"],
                            "phone_index_in_word": phone_index_in_word,
                            "phone_symbol": phone["symbol"],
                            "target_phone_accuracy": float(phone["target_accuracy"]),
                            "pred_phone_accuracy": float(phone_prediction.detach().cpu().clamp(0.0, 2.0).item()),
                        }
                    )

                fused_phone_tensor = torch.stack(fused_phone_representations, dim=0)
                pooled_acoustic_word = self.segment_pool(fused_phone_tensor.unsqueeze(0), phone_mask).squeeze(0)
                pooled_reference_word = self.segment_pool(encoded_reference_phones.unsqueeze(0), phone_mask).squeeze(0)
                word_feature_vector = torch.as_tensor(
                    word["features"], dtype=utterance_hidden.dtype, device=utterance_hidden.device
                )
                word_id = torch.tensor(word["word_id"], dtype=torch.long, device=utterance_hidden.device)
                word_position = torch.tensor(
                    min(word["index"], self.config.max_word_positions - 1),
                    dtype=torch.long,
                    device=utterance_hidden.device,
                )
                lexical_word = self.word_embedding(word_id) + self.word_position_embedding(word_position)
                projected_word_features = self.word_feature_proj(word_feature_vector)

                acoustic_word = self.acoustic_word_norm(pooled_acoustic_word + lexical_word + projected_word_features)
                reference_word = self.reference_word_norm(pooled_reference_word + lexical_word + projected_word_features)
                phone_prediction_tensor = torch.stack(current_phone_predictions, dim=0)
                word_aux = torch.stack(
                    [
                        phone_prediction_tensor.mean(),
                        phone_prediction_tensor.std(unbiased=False),
                        phone_prediction_tensor.min(),
                        phone_prediction_tensor.max(),
                    ]
                )

                acoustic_word_representations.append(acoustic_word)
                reference_word_representations.append(reference_word)
                word_aux_features.append(word_aux)

            acoustic_word_sequence = torch.stack(acoustic_word_representations, dim=0).unsqueeze(0)
            reference_word_sequence = torch.stack(reference_word_representations, dim=0).unsqueeze(0)
            word_mask = torch.ones((1, acoustic_word_sequence.size(1)), dtype=torch.bool, device=utterance_hidden.device)

            encoded_reference_words = self.reference_word_encoder(reference_word_sequence)
            cross_context, _ = self.reference_cross_attention(
                query=acoustic_word_sequence,
                key=encoded_reference_words,
                value=encoded_reference_words,
                need_weights=False,
            )
            fusion_delta = self.word_cross_fusion(
                torch.cat([acoustic_word_sequence, encoded_reference_words, cross_context], dim=-1)
            )
            fused_word_sequence = self.word_context_norm(
                acoustic_word_sequence + encoded_reference_words + cross_context + fusion_delta
            )
            contextual_words = self.sentence_encoder(fused_word_sequence)

            word_accuracy_values: list[torch.Tensor] = []
            word_stress_values: list[torch.Tensor] = []
            word_total_values: list[torch.Tensor] = []

            for word_index, (word, word_aux) in enumerate(zip(item["words"], word_aux_features, strict=True)):
                contextual_word = contextual_words[0, word_index]
                word_input = torch.cat([contextual_word, word_aux], dim=0)
                word_accuracy_prediction = self.word_accuracy_head(word_input).squeeze(-1)
                word_stress_prediction = self.word_stress_head(word_input).squeeze(-1)
                word_total_prediction = self.word_total_head(word_input).squeeze(-1)

                word_accuracy_predictions.append(word_accuracy_prediction)
                word_accuracy_targets.append(
                    torch.tensor(word["targets"]["accuracy"], dtype=utterance_hidden.dtype, device=utterance_hidden.device)
                )
                word_stress_predictions.append(word_stress_prediction)
                word_stress_targets.append(
                    torch.tensor(word["targets"]["stress"], dtype=utterance_hidden.dtype, device=utterance_hidden.device)
                )
                word_total_predictions.append(word_total_prediction)
                word_total_targets.append(
                    torch.tensor(word["targets"]["total"], dtype=utterance_hidden.dtype, device=utterance_hidden.device)
                )

                word_accuracy_values.append(word_accuracy_prediction)
                word_stress_values.append(word_stress_prediction)
                word_total_values.append(word_total_prediction)

                word_rows.append(
                    {
                        "utt_id": item["utt_id"],
                        "split": item["split"],
                        "speaker_id": item["speaker_id"],
                        "age_group": item["age_group"],
                        "gender": item["gender"],
                        "word_index": word["index"],
                        "word_text": word["text"],
                        "target_word_accuracy": float(word["targets"]["accuracy"]),
                        "pred_word_accuracy": float(word_accuracy_prediction.detach().cpu().item()),
                        "target_word_stress": float(word["targets"]["stress"]),
                        "pred_word_stress": float(word_stress_prediction.detach().cpu().item()),
                        "target_word_total": float(word["targets"]["total"]),
                        "pred_word_total": float(word_total_prediction.detach().cpu().item()),
                    }
                )

            pooled_sentence = self.sentence_pool(contextual_words, word_mask).squeeze(0)
            pooled_reference_sentence = self.sentence_pool(encoded_reference_words, word_mask).squeeze(0)
            word_accuracy_tensor = torch.stack(word_accuracy_values, dim=0)
            word_stress_tensor = torch.stack(word_stress_values, dim=0)
            word_total_tensor = torch.stack(word_total_values, dim=0)
            sentence_aux = torch.stack(
                [
                    word_accuracy_tensor.mean(),
                    word_accuracy_tensor.std(unbiased=False),
                    word_stress_tensor.mean(),
                    word_total_tensor.mean(),
                    word_total_tensor.min(),
                    word_total_tensor.max(),
                ]
            )
            sentence_representation = self.sentence_fuse_norm(
                pooled_sentence + pooled_reference_sentence + self.sentence_feature_proj(sentence_feature_tensor)
            )

            sentence_accuracy_prediction = self.sentence_accuracy_head(
                torch.cat([sentence_representation, sentence_aux], dim=0)
            ).squeeze(-1)
            sentence_completeness_prediction = self.sentence_completeness_head(
                torch.cat([sentence_representation, sentence_aux], dim=0)
            ).squeeze(-1)
            sentence_fluency_prediction = self.sentence_fluency_head(
                torch.cat([sentence_representation, sentence_aux], dim=0)
            ).squeeze(-1)
            sentence_prosodic_prediction = self.sentence_prosodic_head(
                torch.cat([sentence_representation, sentence_aux], dim=0)
            ).squeeze(-1)
            sentence_total_prediction = self.sentence_total_head(
                torch.cat([sentence_representation, sentence_aux], dim=0)
            ).squeeze(-1)

            sentence_predictions["accuracy"].append(sentence_accuracy_prediction)
            sentence_predictions["completeness"].append(sentence_completeness_prediction)
            sentence_predictions["fluency"].append(sentence_fluency_prediction)
            sentence_predictions["prosodic"].append(sentence_prosodic_prediction)
            sentence_predictions["total"].append(sentence_total_prediction)

            sentence_targets["accuracy"].append(
                torch.tensor(
                    item["sentence_targets"]["accuracy"], dtype=utterance_hidden.dtype, device=utterance_hidden.device
                )
            )
            sentence_targets["completeness"].append(
                torch.tensor(
                    item["sentence_targets"]["completeness"],
                    dtype=utterance_hidden.dtype,
                    device=utterance_hidden.device,
                )
            )
            sentence_targets["fluency"].append(
                torch.tensor(
                    item["sentence_targets"]["fluency"], dtype=utterance_hidden.dtype, device=utterance_hidden.device
                )
            )
            sentence_targets["prosodic"].append(
                torch.tensor(
                    item["sentence_targets"]["prosodic"], dtype=utterance_hidden.dtype, device=utterance_hidden.device
                )
            )
            sentence_targets["total"].append(
                torch.tensor(
                    item["sentence_targets"]["total"], dtype=utterance_hidden.dtype, device=utterance_hidden.device
                )
            )

            utterance_rows.append(
                {
                    "utt_id": item["utt_id"],
                    "split": item["split"],
                    "speaker_id": item["speaker_id"],
                    "age_group": item["age_group"],
                    "gender": item["gender"],
                    "text": item["text"],
                    "target_sentence_accuracy": float(item["sentence_targets"]["accuracy"]),
                    "pred_sentence_accuracy": float(sentence_accuracy_prediction.detach().cpu().item()),
                    "target_sentence_completeness": float(item["sentence_targets"]["completeness"]),
                    "pred_sentence_completeness": float(sentence_completeness_prediction.detach().cpu().item()),
                    "target_sentence_fluency": float(item["sentence_targets"]["fluency"]),
                    "pred_sentence_fluency": float(sentence_fluency_prediction.detach().cpu().item()),
                    "target_sentence_prosodic": float(item["sentence_targets"]["prosodic"]),
                    "pred_sentence_prosodic": float(sentence_prosodic_prediction.detach().cpu().item()),
                    "target_sentence_total": float(item["sentence_targets"]["total"]),
                    "pred_sentence_total": float(sentence_total_prediction.detach().cpu().item()),
                }
            )

        return {
            "ctc_logits": ctc_logits,
            "frame_lengths": frame_lengths,
            "phone_predictions": torch.stack(phone_predictions) if phone_predictions else hidden_states.new_empty(0),
            "phone_targets": torch.stack(phone_targets) if phone_targets else hidden_states.new_empty(0),
            "phone_quality_logits": (
                torch.stack(phone_quality_logits) if phone_quality_logits else hidden_states.new_empty(0, 3)
            ),
            "word_accuracy_predictions": (
                torch.stack(word_accuracy_predictions) if word_accuracy_predictions else hidden_states.new_empty(0)
            ),
            "word_accuracy_targets": (
                torch.stack(word_accuracy_targets) if word_accuracy_targets else hidden_states.new_empty(0)
            ),
            "word_stress_predictions": (
                torch.stack(word_stress_predictions) if word_stress_predictions else hidden_states.new_empty(0)
            ),
            "word_stress_targets": (
                torch.stack(word_stress_targets) if word_stress_targets else hidden_states.new_empty(0)
            ),
            "word_total_predictions": (
                torch.stack(word_total_predictions) if word_total_predictions else hidden_states.new_empty(0)
            ),
            "word_total_targets": torch.stack(word_total_targets) if word_total_targets else hidden_states.new_empty(0),
            "sentence_predictions": {
                name: torch.stack(values) if values else hidden_states.new_empty(0)
                for name, values in sentence_predictions.items()
            },
            "sentence_targets": {
                name: torch.stack(values) if values else hidden_states.new_empty(0)
                for name, values in sentence_targets.items()
            },
            "rows": {
                "phones": phone_rows,
                "words": word_rows,
                "utterances": utterance_rows,
            },
        }


def build_pronunciation_model(
    config: ModelConfig,
    phone_vocab_size: int,
    word_vocab_size: int,
) -> nn.Module:
    if config.architecture == LEGACY_ARCHITECTURE:
        return LegacyHierarchicalPronunciationModel(config, phone_vocab_size, word_vocab_size)
    if config.architecture == REFERENCE_CONDITIONED_TRANSFORMER_ARCHITECTURE:
        return ReferenceConditionedTransformerModel(config, phone_vocab_size, word_vocab_size)
    if config.architecture == PHONE_AWARE_TRANSFORMER_ARCHITECTURE:
        return PhoneAwareTransformerModel(config, phone_vocab_size, word_vocab_size)
    raise ValueError(f"Unsupported architecture: {config.architecture}")
