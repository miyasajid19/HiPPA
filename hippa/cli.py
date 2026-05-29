from __future__ import annotations

import argparse
import json
from pathlib import Path

from .env import load_project_env

load_project_env()

from .corpus import build_manifest
from .trainer import TrainingConfig, build_prediction_report, calibrate_existing_artifact, train_model


def add_training_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--architecture", default="phone_aware_transformer")
    parser.add_argument("--backbone-name", default="microsoft/wavlm-base-plus")
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--learning-rate", type=float, default=2e-4)
    parser.add_argument("--encoder-learning-rate", type=float, default=5e-6)
    parser.add_argument("--weight-decay", type=float, default=1e-2)
    parser.add_argument("--warmup-ratio", type=float, default=0.1)
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument("--grad-clip", type=float, default=1.0)
    parser.add_argument("--freeze-encoder", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--unfreeze-last-n-layers", type=int, default=2)
    parser.add_argument("--phone-pearson-loss-weight", type=float, default=0.5)
    parser.add_argument("--phone-ranking-loss-weight", type=float, default=0.0)
    parser.add_argument("--ctc-loss-weight", type=float, default=0.8)
    parser.add_argument("--word-encoder-heads", type=int, default=8)
    parser.add_argument("--phone-context-layers", type=int, default=1)
    parser.add_argument("--reference-word-encoder-layers", type=int, default=2)
    parser.add_argument("--sentence-encoder-layers", type=int, default=2)
    parser.add_argument("--cross-attention-heads", type=int, default=8)
    parser.add_argument("--phone-refinement-layers", type=int, default=2)
    parser.add_argument("--temporal-conv-kernel-size", type=int, default=5)
    parser.add_argument("--phone-calibration", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--max-train-batches", type=int, default=None)
    parser.add_argument("--max-eval-batches", type=int, default=None)


def training_config_from_args(args: argparse.Namespace) -> TrainingConfig:
    return TrainingConfig(
        architecture=args.architecture,
        backbone_name=args.backbone_name,
        freeze_encoder=args.freeze_encoder,
        unfreeze_last_n_layers=args.unfreeze_last_n_layers,
        epochs=args.epochs,
        batch_size=args.batch_size,
        learning_rate=args.learning_rate,
        encoder_learning_rate=args.encoder_learning_rate,
        weight_decay=args.weight_decay,
        warmup_ratio=args.warmup_ratio,
        dropout=args.dropout,
        grad_clip=args.grad_clip,
        phone_pearson_loss_weight=args.phone_pearson_loss_weight,
        phone_ranking_loss_weight=args.phone_ranking_loss_weight,
        ctc_loss_weight=args.ctc_loss_weight,
        word_encoder_heads=args.word_encoder_heads,
        phone_context_layers=args.phone_context_layers,
        reference_word_encoder_layers=args.reference_word_encoder_layers,
        sentence_encoder_layers=args.sentence_encoder_layers,
        cross_attention_heads=args.cross_attention_heads,
        phone_refinement_layers=args.phone_refinement_layers,
        temporal_conv_kernel_size=args.temporal_conv_kernel_size,
        use_phone_calibration=args.phone_calibration,
        device=args.device,
        num_workers=args.num_workers,
        max_train_batches=args.max_train_batches,
        max_eval_batches=args.max_eval_batches,
    )


def make_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="HiPPA Transformer for SpeechOcean762")
    subparsers = parser.add_subparsers(dest="command", required=True)

    prepare = subparsers.add_parser("prepare", help="Build the manifest and cached metadata")
    prepare.add_argument("--data-root", required=True)
    prepare.add_argument("--artifact-dir", required=True)
    prepare.add_argument("--limit", type=int, default=None)
    prepare.add_argument("--overwrite", action="store_true")

    train = subparsers.add_parser("train", help="Train the deep hierarchical model")
    train.add_argument("--data-root", required=True)
    train.add_argument("--artifact-dir", required=True)
    train.add_argument("--limit", type=int, default=None)
    train.add_argument("--overwrite", action="store_true")
    add_training_arguments(train)

    run_all = subparsers.add_parser("run-all", help="Prepare and train in one command")
    run_all.add_argument("--data-root", required=True)
    run_all.add_argument("--artifact-dir", required=True)
    run_all.add_argument("--limit", type=int, default=None)
    run_all.add_argument("--overwrite", action="store_true")
    add_training_arguments(run_all)

    predict = subparsers.add_parser("predict", help="Show a saved prediction report for one utterance")
    predict.add_argument("--artifact-dir", required=True)
    predict.add_argument("--utt-id", required=True)
    predict.add_argument("--output", default=None)

    calibrate = subparsers.add_parser("calibrate", help="Fit and apply phone-score calibration to a finished run")
    calibrate.add_argument("--artifact-dir", required=True)

    return parser


def run_prepare(args: argparse.Namespace) -> None:
    print("Preparing manifest...")
    build_manifest(
        data_root=args.data_root,
        artifact_dir=args.artifact_dir,
        limit=args.limit,
        overwrite=args.overwrite,
    )
    print("Manifest preparation complete.")


def run_train(args: argparse.Namespace) -> None:
    print("Training deep hierarchical model...")
    metrics = train_model(
        data_root=args.data_root,
        artifact_dir=args.artifact_dir,
        config=training_config_from_args(args),
        limit=args.limit,
        overwrite=args.overwrite,
    )
    print(json.dumps(metrics, indent=2))


def run_predict(args: argparse.Namespace) -> None:
    report = build_prediction_report(args.artifact_dir, args.utt_id)
    rendered = json.dumps(report, indent=2)
    if args.output:
        Path(args.output).write_text(rendered, encoding="utf-8")
    print(rendered)


def run_calibrate(args: argparse.Namespace) -> None:
    metrics = calibrate_existing_artifact(args.artifact_dir)
    print(json.dumps(metrics, indent=2))


def main() -> None:
    parser = make_parser()
    args = parser.parse_args()
    if args.command == "prepare":
        run_prepare(args)
    elif args.command == "train":
        run_train(args)
    elif args.command == "run-all":
        run_train(args)
    elif args.command == "predict":
        run_predict(args)
    elif args.command == "calibrate":
        run_calibrate(args)
    else:
        raise ValueError(f"Unknown command {args.command}")


if __name__ == "__main__":
    main()
