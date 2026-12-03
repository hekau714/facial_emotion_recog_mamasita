"""Wider four-stage CNN versus the preserved small CNN, both with 80-epoch OneCycle."""

from __future__ import annotations

import csv
import json
from dataclasses import asdict, replace
from datetime import datetime, timezone
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from .data import CLASSES, file_sha256, read_manifest, write_csv, write_json
from .models import CNN_CHANNELS, build_model
from .plots import html_report, save_figure
from .training import TrainConfig, load_checkpoint, train_model

STUDY = Path("results/wide_cnn_study")
BASELINE = Path("results/schedule_study/cnn_onecycle80")
RUN = STUDY / "cnn_wide_onecycle80"
PACKAGE = Path(__file__).resolve().parent


def make_wide_config() -> TrainConfig:
    baseline = TrainConfig(**json.loads((BASELINE / "config.json").read_text()))
    return replace(baseline, output_dir=str(RUN), cnn_variant="wide")


def prepare_wide_plan() -> dict:
    _, audit = read_manifest()
    baseline = TrainConfig(**json.loads((BASELINE / "config.json").read_text()))
    config = make_wide_config()
    if baseline.epochs != 80 or baseline.scheduler != "onecycle" or baseline.early_stopping:
        raise ValueError("The reference must be the completed 80-epoch OneCycle CNN")
    before, after = asdict(baseline), asdict(config)
    changes = {key: {"before": before[key], "after": value} for key, value in after.items() if before[key] != value}
    if set(changes) != {"output_dir", "cnn_variant"}:
        raise ValueError("Only CNN variant and output directory may change in the architecture study")
    mlp_dir = Path("results/balancing/mlp_balanced_ce")
    plan = {
        "baseline_run": str(BASELINE), "baseline_checkpoint_sha256": file_sha256(BASELINE / "best.pt"),
        "mlp_checkpoint_sha256": file_sha256(mlp_dir / "best.pt"), "config": after, "changes": changes,
        "channels": {key: list(value) for key, value in CNN_CHANNELS.items()},
        "parameters": {key: sum(p.numel() for p in build_model("cnn", cnn_variant=key).parameters()) for key in CNN_CHANNELS},
        "manifest_sha256": audit["manifest_sha256"], "features_sha256": audit["features_sha256"],
        "source_snapshot": {name: file_sha256(PACKAGE / name) for name in
                            ("training.py", "models.py", "data.py", "datasets.py", "losses.py", "width_study.py")},
        "selection_rule": "Prefer the architecture with higher best validation macro-F1; freeze the preference before new test evaluation.",
        "controls": "Both CNNs use 80 epochs, identical OneCycle settings, batch 128, seed 42, 48x48 grayscale images, original labels, balanced sampling, mild augmentation, unsmoothed CE and weight decay 0.0001.",
        "architecture_change": "Three stages 32-64-128 become four stages 64-128-256-512. Each stage retains two Conv-BN-ReLU blocks, max pooling and dropout. The 3x3 pooling grid and 128-unit dense-head design remain.",
    }
    path = STUDY / "plan.json"
    if path.exists() and json.loads(path.read_text()) != plan:
        raise ValueError("Recorded wider-CNN study differs; preserve the existing plan")
    write_json(path, plan)
    return plan


def finish_wide_study() -> dict:
    from .evaluation import evaluate_run

    plan = json.loads((STUDY / "plan.json").read_text())
    stats = json.loads((RUN / "training_summary.json").read_text())
    if stats["epochs_completed"] != 80 or stats["early_stopping"]:
        raise ValueError("The wider model has not completed the full 80-epoch schedule")
    if stats["scheduler_steps"] != stats["optimizer_steps"] or stats["optimizer_steps"] != 12080:
        raise ValueError("The wider model must use the same 12,080 optimizer/scheduler updates")
    baseline_val = json.loads((BASELINE / "metrics_val.json").read_text())
    wide_val = json.loads((RUN / "metrics_val.json").read_text())
    with np.load(BASELINE / "predictions_val.npz", allow_pickle=False) as reference:
        reference_ids, reference_labels = reference["sample_ids"], reference["y_true"]
    with np.load(RUN / "predictions_val.npz", allow_pickle=False) as candidate:
        if not np.array_equal(reference_ids, candidate["sample_ids"]) or not np.array_equal(reference_labels, candidate["y_true"]):
            raise ValueError("Validation IDs or labels differ across architectures")
    preferred = "wide80" if wide_val["macro_f1"] > baseline_val["macro_f1"] else "small80"
    selection = {"preferred": preferred, "baseline_val_macro_f1": baseline_val["macro_f1"],
                 "wide_val_macro_f1": wide_val["macro_f1"], "selection_rule": plan["selection_rule"],
                 "baseline_checkpoint_sha256": plan["baseline_checkpoint_sha256"],
                 "wide_checkpoint_sha256": file_sha256(RUN / "best.pt"), "test_results_used_for_selection": False,
                 "frozen_at_utc": datetime.now(timezone.utc).isoformat()}
    path = STUDY / "selection.json"
    if path.exists():
        previous = json.loads(path.read_text())
        if previous["preferred"] != preferred or previous["wide_checkpoint_sha256"] != selection["wide_checkpoint_sha256"]:
            raise ValueError("Refusing to alter the frozen architecture choice")
    else:
        write_json(path, selection)
    if not (RUN / "report.html").exists():
        evaluate_run(RUN, device=plan["config"]["device"])
    return width_comparison()


def width_comparison() -> dict:
    from .evaluation import classification_metrics

    plan = json.loads((STUDY / "plan.json").read_text())
    selection = json.loads((STUDY / "selection.json").read_text())
    table, class_rows, histories, traces = [], [], [], []
    reference = None
    for name, directory in (("small80", BASELINE), ("wide80", RUN)):
        model, payload = load_checkpoint(directory / "best.pt")
        with np.load(directory / "predictions_test_shared.npz", allow_pickle=False) as data:
            ids, labels = data["sample_ids"], data["y_true"]
            if reference is not None and (not np.array_equal(reference[0], ids) or not np.array_equal(reference[1], labels)):
                raise ValueError("Architectures must be compared on identical test IDs and labels")
            reference = (ids.copy(), labels.copy())
            metrics, report = classification_metrics(labels, data["probabilities"])
        val = json.loads((directory / "metrics_val.json").read_text())
        stats = json.loads((directory / "training_summary.json").read_text())
        table.append({"name": name, "channels": "-".join(map(str, model.channels)),
                      "parameters": sum(p.numel() for p in model.parameters()),
                      "preferred_by_validation": name == selection["preferred"],
                      "epochs_completed": stats["epochs_completed"], "best_epoch": stats["best_epoch"],
                      "val_macro_f1": val["macro_f1"], "test_macro_precision": metrics["macro_precision"],
                      "test_macro_recall": metrics["macro_recall"], "test_macro_f1": metrics["macro_f1"],
                      "test_accuracy": metrics["accuracy"], "test_samples": metrics["samples"],
                      "fear_precision": report["fear"]["precision"], "fear_recall": report["fear"]["recall"],
                      "fear_f1": report["fear"]["f1-score"], "training_seconds": stats["training_seconds"]})
        class_rows.extend({"run": name, "class": label, **report[label]} for label in CLASSES)
        with (directory / "history.csv").open(newline="") as stream:
            histories.append((name, list(csv.DictReader(stream))))
        with (directory / "lr_schedule.csv").open(newline="") as stream:
            traces.append(list(csv.DictReader(stream)))
    np.testing.assert_allclose([float(r["learning_rate"]) for r in traces[0]],
                               [float(r["learning_rate"]) for r in traces[1]], rtol=0, atol=0)
    for old, new in zip(histories[0][1], histories[1][1]):
        if any(old[f"train_count_{label}"] != new[f"train_count_{label}"] for label in CLASSES):
            raise ValueError("Observed training class exposure differs across architectures")
    write_csv(STUDY / "comparison.csv", table, list(table[0]))
    write_csv(STUDY / "per_class.csv", class_rows, list(class_rows[0]))
    figures = []
    fig, ax = plt.subplots(figsize=(10, 4))
    for name, history in histories:
        ax.plot([int(r["epoch"]) for r in history], [float(r["val_macro_f1"]) for r in history], label=name)
    ax.set(xlabel="Epoch", ylabel="Validation macro-F1", title="Small and wider CNN: identical 80-epoch OneCycle recipe")
    ax.legend(); ax.grid(alpha=0.2)
    path = STUDY / "validation_curves.png"
    save_figure(fig, path); figures.append(path)
    fig, ax = plt.subplots(figsize=(8, 4))
    keys = ("test_macro_precision", "test_macro_recall", "test_macro_f1")
    x = np.arange(3)
    for offset, row in enumerate(table):
        ax.bar(x + (offset - 0.5) * 0.35, [row[key] for key in keys], width=0.35, label=row["name"])
    ax.set(xticks=x, xticklabels=["Macro precision", "Macro recall", "Macro-F1"], ylim=(0, 1),
           ylabel="Score", title="Same 3,836 held-out test faces")
    ax.legend()
    path = STUDY / "test_macro_metrics.png"
    save_figure(fig, path); figures.append(path)
    for metric in ("precision", "recall", "f1-score"):
        fig, ax = plt.subplots(figsize=(9, 4)); x = np.arange(5)
        for offset, row in enumerate(table):
            scores = [next(r[metric] for r in class_rows if r["run"] == row["name"] and r["class"] == label) for label in CLASSES]
            ax.bar(x + (offset - 0.5) * 0.35, scores, width=0.35, label=row["name"])
        ax.set(xticks=x, xticklabels=CLASSES, ylim=(0, 1), ylabel="Score", title=f"Per-class {metric}")
        ax.legend()
        path = STUDY / f"per_class_{metric}.png"
        save_figure(fig, path); figures.append(path)
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.bar([r["name"] for r in table], [r["parameters"] / 1e6 for r in table])
    ax.set(ylabel="Millions of parameters", title="Model capacity")
    path = STUDY / "parameter_counts.png"
    save_figure(fig, path); figures.append(path)
    figures.extend([RUN / "learning_rate.png", RUN / "learning_curves.png"])
    _, audit = read_manifest()
    verification = {
        "small80_checkpoint_unchanged": file_sha256(BASELINE / "best.pt") == plan["baseline_checkpoint_sha256"],
        "mlp_checkpoint_unchanged": file_sha256("results/balancing/mlp_balanced_ce/best.pt") == plan["mlp_checkpoint_sha256"],
        "manifest_unchanged": audit["manifest_sha256"] == plan["manifest_sha256"],
        "feature_archive_unchanged": file_sha256("datasets/features.npz") == plan["features_sha256"],
        "training_sources_unchanged": all(file_sha256(PACKAGE / name) == digest for name, digest in plan["source_snapshot"].items()),
        "all_80_epochs_completed": len(histories[1][1]) == 80,
        "identical_12080_update_lr_traces": len(traces[0]) == len(traces[1]) == 12080,
        "identical_per_epoch_training_class_counts": True, "same_validation_and_test_ids_and_labels": True,
        "new_test_report_created_after_selection": (RUN / "metrics_test_shared.json").stat().st_mtime >= (STUDY / "selection.json").stat().st_mtime,
        "wide_checkpoint_has_expected_channels": payload["cnn_channels"] == [64, 128, 256, 512],
    }
    if not all(verification.values()):
        raise ValueError(f"Architecture-study verification failed: {verification}")
    write_json(STUDY / "verification.json", verification)
    summary = {"selection": selection, "results": table, "verification": verification,
               "changes": plan["changes"], "architecture_change": plan["architecture_change"], "controls": plan["controls"]}
    write_json(STUDY / "summary.json", summary)
    html_report(STUDY / "report.html", "Small versus wider CNN with the same 80-epoch recipe", summary, figures, [
        plan["architecture_change"], plan["controls"],
        "The preference was frozen using validation macro-F1 before evaluating the new test predictions.",
        "Only the CNN architecture changed. No label smoothing, transfer learning, new features, ensembling or TTA is used.",
        "This is one seed on the existing image-level split, not an independent subject-disjoint or live-camera benchmark.",
    ])
    return summary


def run_wide_study() -> dict:
    prepare_wide_plan()
    if not (RUN / "training_summary.json").exists():
        train_model(make_wide_config(), evaluate=False)
    return finish_wide_study()
