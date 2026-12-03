"""One controlled 80-epoch CNN recipe, compared with the saved 40-epoch baseline."""

from __future__ import annotations

import csv
import json
from dataclasses import asdict, replace
from datetime import datetime, timezone
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from .data import CLASSES, file_sha256, read_manifest, write_csv, write_json
from .plots import html_report, save_figure
from .training import TrainConfig, load_checkpoint, train_model

STUDY = Path("results/schedule_study")
BASELINE = Path("results/balancing/cnn_balanced_ce")
RUN = STUDY / "cnn_onecycle80"
PACKAGE = Path(__file__).resolve().parent


def make_schedule_config() -> TrainConfig:
    baseline = TrainConfig(**json.loads((BASELINE / "config.json").read_text()))
    return replace(baseline, output_dir=str(RUN), epochs=80, scheduler="onecycle",
                   max_learning_rate=2e-3, early_stopping=False)


def prepare_schedule_plan() -> dict:
    _, audit = read_manifest()
    baseline = TrainConfig(**json.loads((BASELINE / "config.json").read_text()))
    config = make_schedule_config()
    before, after = asdict(baseline), asdict(config)
    plan = {
        "baseline_run": str(BASELINE), "baseline_checkpoint_sha256": file_sha256(BASELINE / "best.pt"),
        "config": after, "recipe_changes": {key: {"before": before[key], "after": value}
                                               for key, value in after.items() if before[key] != value},
        "manifest_sha256": audit["manifest_sha256"], "features_sha256": audit["features_sha256"],
        "source_snapshot": {name: file_sha256(PACKAGE / name) for name in
                            ("training.py", "datasets.py", "data.py", "models.py", "losses.py", "schedule_study.py")},
        "selection_rule": "Compare best validation macro-F1; freeze the preference before evaluating the new test predictions.",
        "controls": "Same CNN, 48x48 inputs, balanced sampler, seed 42, batch 128, mild augmentation, original labels, CE without smoothing, AdamW weight decay 0.0001. Fresh seeded initialization.",
        "onecycle": {"max_lr": 0.002, "pct_start": 0.3, "div_factor": 25,
                     "final_div_factor": 10000, "anneal_strategy": "cos", "cycle_momentum": False},
    }
    path = STUDY / "plan.json"
    if path.exists() and json.loads(path.read_text()) != plan:
        raise ValueError("Existing schedule-study plan differs; preserve the recorded experiment")
    write_json(path, plan)
    return plan


def finish_schedule_study() -> dict:
    from .evaluation import evaluate_run

    plan = json.loads((STUDY / "plan.json").read_text())
    if file_sha256(BASELINE / "best.pt") != plan["baseline_checkpoint_sha256"]:
        raise ValueError("Baseline checkpoint changed")
    config = TrainConfig(**plan["config"])
    stats = json.loads((RUN / "training_summary.json").read_text())
    if stats["epochs_completed"] != 80 or stats["optimizer_steps"] != stats["planned_optimizer_steps"]:
        raise ValueError("The full 80-epoch optimization schedule has not completed")
    if stats["scheduler_steps"] != stats["optimizer_steps"] or stats["early_stopping"]:
        raise ValueError("Unexpected scheduler count or early-stopping setting")
    with (RUN / "lr_schedule.csv").open(newline="") as stream:
        trace = list(csv.DictReader(stream))
    if len(trace) != stats["optimizer_steps"]:
        raise ValueError("Learning-rate trace has missing optimizer updates")
    baseline_val = json.loads((BASELINE / "metrics_val.json").read_text())
    new_val = json.loads((RUN / "metrics_val.json").read_text())
    with np.load(BASELINE / "predictions_val.npz", allow_pickle=False) as old:
        baseline_ids, baseline_labels = old["sample_ids"], old["y_true"]
    with np.load(RUN / "predictions_val.npz", allow_pickle=False) as new:
        if not np.array_equal(baseline_ids, new["sample_ids"]) or not np.array_equal(baseline_labels, new["y_true"]):
            raise ValueError("Validation faces or labels differ")
    preferred = "cnn_onecycle80" if new_val["macro_f1"] > baseline_val["macro_f1"] else "cnn_balanced_ce_40"
    selection = {"preferred": preferred, "selection_rule": plan["selection_rule"],
                 "baseline_val_macro_f1": baseline_val["macro_f1"], "onecycle80_val_macro_f1": new_val["macro_f1"],
                 "baseline_checkpoint_sha256": plan["baseline_checkpoint_sha256"],
                 "new_checkpoint_sha256": file_sha256(RUN / "best.pt"),
                 "test_results_used_for_selection": False, "frozen_at_utc": datetime.now(timezone.utc).isoformat()}
    path = STUDY / "selection.json"
    if path.exists():
        existing = json.loads(path.read_text())
        if existing["preferred"] != preferred or existing["new_checkpoint_sha256"] != selection["new_checkpoint_sha256"]:
            raise ValueError("Refusing to alter the frozen schedule-study selection")
        selection = existing
    else:
        write_json(path, selection)
    if not (RUN / "report.html").exists():
        evaluate_run(RUN, device=config.device)
    return schedule_comparison()


def schedule_comparison() -> dict:
    from .evaluation import classification_metrics

    plan = json.loads((STUDY / "plan.json").read_text())
    selection = json.loads((STUDY / "selection.json").read_text())
    results, class_rows, curves = [], [], []
    reference = None
    figures = []
    for name, directory in (("cnn_balanced_ce_40", BASELINE), ("cnn_onecycle80", RUN)):
        with np.load(directory / "predictions_test_shared.npz", allow_pickle=False) as data:
            ids, labels = data["sample_ids"], data["y_true"]
            if reference is not None and (not np.array_equal(reference[0], ids) or not np.array_equal(reference[1], labels)):
                raise ValueError("Comparison must use exactly the same test faces and labels")
            reference = (ids.copy(), labels.copy())
            metrics, report = classification_metrics(labels, data["probabilities"])
        val = json.loads((directory / "metrics_val.json").read_text())
        stats = json.loads((directory / "training_summary.json").read_text())
        results.append({"name": name, "preferred_by_validation": name == selection["preferred"],
                        "epochs_completed": stats["epochs_completed"], "best_epoch": stats["best_epoch"],
                        "val_macro_f1": val["macro_f1"], "test_macro_precision": metrics["macro_precision"],
                        "test_macro_recall": metrics["macro_recall"], "test_macro_f1": metrics["macro_f1"],
                        "test_accuracy": metrics["accuracy"], "test_samples": metrics["samples"],
                        "fear_precision": report["fear"]["precision"], "fear_recall": report["fear"]["recall"],
                        "fear_f1": report["fear"]["f1-score"], "training_seconds": stats["training_seconds"]})
        class_rows.extend({"run": name, "class": label, **report[label]} for label in CLASSES)
        with (directory / "history.csv").open(newline="") as stream:
            curves.append((name, list(csv.DictReader(stream))))
    write_csv(STUDY / "comparison.csv", results, list(results[0]))
    write_csv(STUDY / "per_class.csv", class_rows, list(class_rows[0]))
    fig, ax = plt.subplots(figsize=(10, 4))
    for name, history in curves:
        ax.plot([int(r["epoch"]) for r in history], [float(r["val_macro_f1"]) for r in history], label=name)
    ax.set(xlabel="Epoch", ylabel="Validation macro-F1", title="Current CNN: 40-epoch plateau vs 80-epoch OneCycle")
    ax.legend()
    ax.grid(alpha=0.2)
    path = STUDY / "validation_curves.png"
    save_figure(fig, path)
    figures.append(path)
    fig, ax = plt.subplots(figsize=(8, 4))
    keys = ["test_macro_precision", "test_macro_recall", "test_macro_f1"]
    x = np.arange(3)
    for offset, row in enumerate(results):
        ax.bar(x + (offset - 0.5) * 0.35, [row[key] for key in keys], width=0.35, label=row["name"])
    ax.set(xticks=x, xticklabels=["Macro precision", "Macro recall", "Macro-F1"], ylim=(0, 1),
           ylabel="Score", title="Same 3,836 held-out test faces")
    ax.legend(fontsize=8)
    path = STUDY / "test_macro_metrics.png"
    save_figure(fig, path)
    figures.append(path)
    for metric in ("precision", "recall", "f1-score"):
        fig, ax = plt.subplots(figsize=(9, 4))
        x = np.arange(5)
        for offset, row in enumerate(results):
            scores = [next(r[metric] for r in class_rows if r["run"] == row["name"] and r["class"] == label) for label in CLASSES]
            ax.bar(x + (offset - 0.5) * 0.35, scores, width=0.35, label=row["name"])
        ax.set(xticks=x, xticklabels=CLASSES, ylim=(0, 1), ylabel="Score", title=f"Shared-test per-class {metric}")
        ax.legend(fontsize=8)
        path = STUDY / f"per_class_{metric}.png"
        save_figure(fig, path)
        figures.append(path)
    figures.append(RUN / "learning_rate.png")
    figures.append(RUN / "learning_curves.png")
    _, checkpoint = load_checkpoint(RUN / "best.pt")
    stats = json.loads((RUN / "training_summary.json").read_text())
    _, audit = read_manifest()
    verification = {
        "baseline_checkpoint_unchanged": file_sha256(BASELINE / "best.pt") == plan["baseline_checkpoint_sha256"],
        "manifest_unchanged": audit["manifest_sha256"] == plan["manifest_sha256"],
        "feature_archive_unchanged": file_sha256("datasets/features.npz") == plan["features_sha256"],
        "training_sources_unchanged": all(file_sha256(PACKAGE / name) == digest for name, digest in plan["source_snapshot"].items()),
        "all_80_epochs_completed": stats["epochs_completed"] == 80,
        "one_scheduler_step_per_optimizer_update": stats["scheduler_steps"] == stats["optimizer_steps"] == stats["planned_optimizer_steps"],
        "selected_checkpoint_scheduler_steps": checkpoint["scheduler_state"]["last_epoch"] == checkpoint["optimizer_steps"],
        "new_test_report_created_after_selection": (RUN / "metrics_test_shared.json").stat().st_mtime >= (STUDY / "selection.json").stat().st_mtime,
        "same_validation_and_test_ids_and_labels": True,
    }
    if not all(verification.values()):
        raise ValueError(f"Schedule-study verification failed: {verification}")
    write_json(STUDY / "verification.json", verification)
    summary = {"selection": selection, "results": results, "verification": verification,
               "recipe_changes": plan["recipe_changes"], "controls": plan["controls"]}
    write_json(STUDY / "summary.json", summary)
    html_report(STUDY / "report.html", "Current CNN: longer OneCycle schedule", summary, figures, [
        "Only the current CNN is trained in this step. Architecture, data, balancing, augmentation, weight decay and unsmoothed CE are held fixed.",
        "The recipe changes both the epoch budget and learning-rate policy; it does not isolate their individual contributions.",
        "OneCycle runs all 80 epochs, steps after each optimizer batch, and keeps AdamW momentum fixed. The best checkpoint still uses validation macro-F1.",
        "The preference between the saved baseline and new run was frozen before evaluating the new test predictions.",
        "No label smoothing, pretrained backbone, bigger model, TTA or ensemble is used in this experiment.",
        "These are single-seed image-level split results on the previously reported test set, not an independent subject-disjoint or live-camera evaluation.",
    ])
    return summary


def run_schedule_study() -> dict:
    prepare_schedule_plan()
    if not (RUN / "training_summary.json").exists():
        train_model(make_schedule_config(), evaluate=False)
    return finish_schedule_study()
