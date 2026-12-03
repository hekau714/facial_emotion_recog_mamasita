"""Command-line entry points. Importing this module never starts training."""

from __future__ import annotations

import argparse
import json

from .data import DEFAULT_FEATURES, DEFAULT_PREPARED, DEFAULT_RAW_ROOT


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="CNN and deep MLP facial expression experiments")
    commands = parser.add_subparsers(dest="command", required=True)
    prepare = commands.add_parser("prepare", help="Audit images and match existing features; no extraction")
    prepare.add_argument("--raw-root", default=DEFAULT_RAW_ROOT)
    prepare.add_argument("--features", default=DEFAULT_FEATURES)
    prepare.add_argument("--output", default=DEFAULT_PREPARED)
    prepare.add_argument("--seed", type=int, default=42)
    prepare.add_argument("--val-fraction", type=float, default=0.15)
    prepare.add_argument("--test-fraction", type=float, default=0.15)
    prepare.add_argument("--report-dir", default="results/data")
    train = commands.add_parser("train", help="Train the CNN or deep MLP, then evaluate the best checkpoint")
    train.add_argument("model", choices=["cnn", "mlp"])
    train.add_argument("--prepared", default=DEFAULT_PREPARED)
    train.add_argument("--features", default=DEFAULT_FEATURES)
    train.add_argument("--raw-root")
    train.add_argument("--output")
    train.add_argument("--feature-mode", choices=["blendshapes", "landmarks", "combined"], default="blendshapes")
    train.add_argument("--cnn-variant", choices=["small", "wide"], default="small")
    train.add_argument("--epochs", type=int, default=40)
    train.add_argument("--batch-size", type=int, default=128)
    train.add_argument("--learning-rate", type=float, default=1e-3)
    train.add_argument("--weight-decay", type=float, default=1e-4)
    train.add_argument("--patience", type=int, default=8)
    train.add_argument("--scheduler", choices=["plateau", "onecycle"], default="plateau")
    train.add_argument("--max-learning-rate", type=float)
    train.add_argument("--no-early-stopping", action="store_true")
    train.add_argument("--seed", type=int, default=42)
    train.add_argument("--device", default="auto")
    train.add_argument("--workers", type=int, default=0)
    train.add_argument("--no-augment", action="store_true")
    train.add_argument("--no-class-weights", action="store_true")
    train.add_argument("--sampling", choices=["shuffle", "balanced"], default="shuffle")
    train.add_argument("--loss", choices=["cross_entropy", "focal"], default="cross_entropy")
    train.add_argument("--focal-gamma", type=float, default=2.0)
    train.add_argument("--validation-only", action="store_true", help="Train without evaluating the held-out test set")
    train.add_argument("--training-review", help="CSV of explicit training-only label review decisions")
    train.add_argument("--max-per-class", type=int, help="Tiny smoke subsets per split; marks reports as smoke tests")
    evaluate = commands.add_parser("evaluate", help="Regenerate metrics and graphs from a saved checkpoint")
    evaluate.add_argument("run_dir")
    evaluate.add_argument("--prepared")
    evaluate.add_argument("--features")
    evaluate.add_argument("--raw-root")
    evaluate.add_argument("--device", default="auto")
    compare = commands.add_parser("compare", help="Compare held-out predictions on identical faces")
    compare.add_argument("--cnn", default="results/cnn")
    compare.add_argument("--mlp", default="results/mlp")
    compare.add_argument("--output", default="results/comparison")
    camera = commands.add_parser("webcam", help="Open a camera using a saved model")
    camera.add_argument("checkpoint")
    camera.add_argument("--camera", type=int, default=0)
    camera.add_argument("--device", default="auto")
    camera.add_argument("--landmarker", default="face_landmarker.task")
    camera.add_argument("--threshold", type=float, default=0.55)
    camera.add_argument("--smoothing", type=float, default=0.4)
    return parser


def main(argv: list[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    if args.command == "prepare":
        from .data import prepare_data
        from .plots import data_report
        prepare_data(args.raw_root, args.features, args.output, args.seed, args.val_fraction, args.test_fraction)
        result = data_report(args.output, args.report_dir)
    elif args.command == "train":
        from .training import TrainConfig, train_model
        result = train_model(TrainConfig(
            model=args.model, prepared_dir=args.prepared, features_path=args.features, raw_root=args.raw_root,
            output_dir=args.output or f"results/{args.model}", feature_mode=args.feature_mode,
            epochs=args.epochs, batch_size=args.batch_size, learning_rate=args.learning_rate,
            weight_decay=args.weight_decay, patience=args.patience, seed=args.seed, device=args.device,
            workers=args.workers, augment=not args.no_augment, class_weights=not args.no_class_weights,
            max_per_class=args.max_per_class,
            sampling=args.sampling, loss=args.loss, focal_gamma=args.focal_gamma,
            training_review=args.training_review,
            scheduler=args.scheduler, max_learning_rate=args.max_learning_rate,
            early_stopping=not args.no_early_stopping,
            cnn_variant=args.cnn_variant,
        ), evaluate=not args.validation_only)
    elif args.command == "evaluate":
        from .evaluation import evaluate_run
        result = evaluate_run(args.run_dir, args.prepared, args.features, args.raw_root, args.device)
    elif args.command == "compare":
        from .evaluation import compare_runs
        result = compare_runs(args.cnn, args.mlp, args.output)
    else:
        from .inference import webcam
        webcam(args.checkpoint, args.camera, args.device, args.landmarker, args.threshold, args.smoothing)
        return
    print(json.dumps(result, indent=2))
