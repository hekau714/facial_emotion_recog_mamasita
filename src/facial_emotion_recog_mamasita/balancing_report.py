"""Ablation tables and precision/recall graphs for the frozen balancing study."""

from __future__ import annotations

import csv
import html
import json
from collections import Counter
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from .data import CLASSES, file_sha256, read_manifest, select_rows, write_csv, write_json
from .evaluation import classification_metrics
from .plots import html_report, save_figure


def build_balancing_report(root: str | Path = "results/balancing") -> dict:
    root = Path(root)
    selection = json.loads((root / "selection.json").read_text())
    if selection["test_results_used_for_selection"]:
        raise ValueError("Study selection must use validation results only")
    manifest, audit = read_manifest()
    shared_test = select_rows(manifest, "test", shared=True)
    expected_ids = np.array([r["sample_id"] for r in shared_test])
    expected_labels = np.array([r["label"] for r in shared_test])
    table, per_class = [], []
    validation_cohorts = {}
    for candidate in selection["candidates"]:
        run_dir = Path(candidate["run_dir"])
        if file_sha256(run_dir / "best.pt") != candidate["checkpoint_sha256"]:
            raise ValueError("A selected/candidate checkpoint changed after selection")
        config = json.loads((run_dir / "config.json").read_text())
        training = json.loads((run_dir / "training_summary.json").read_text())
        val_dir = root / candidate["name"] if candidate["name"].startswith("baseline_") else run_dir
        val = json.loads((val_dir / "metrics_val.json").read_text())
        if val["manifest_sha256"] != audit["manifest_sha256"]:
            raise ValueError("Validation manifest differs across the balancing study")
        with np.load(val_dir / "predictions_val.npz", allow_pickle=False) as data:
            cohort = (data["sample_ids"].copy(), data["y_true"].copy())
        model = candidate["model"]
        if model in validation_cohorts:
            if not all(np.array_equal(a, b) for a, b in zip(validation_cohorts[model], cohort)):
                raise ValueError("Validation IDs/labels differ within a model family")
        validation_cohorts[model] = cohort
        with np.load(run_dir / "predictions_test_shared.npz", allow_pickle=False) as data:
            if not np.array_equal(data["sample_ids"], expected_ids) or not np.array_equal(data["y_true"], expected_labels):
                raise ValueError("Study test IDs/labels differ from the fixed shared partition")
            metrics, report = classification_metrics(data["y_true"], data["probabilities"])
        saved_metrics = json.loads((run_dir / "metrics_test_shared.json").read_text())
        if abs(metrics["macro_f1"] - saved_metrics["macro_f1"]) > 1e-12:
            raise ValueError("Saved test metrics differ from recomputed predictions")
        row = {
            "name": candidate["name"], "model": model,
            "selected_by_validation": candidate["name"] == selection["selected"][model]["name"],
            "sampling": config.get("sampling", "shuffle"),
            "loss": config.get("loss", "cross_entropy"), "class_weights": config["class_weights"],
            "augmentation": config["augment"], "reviewed_labels": bool(config.get("training_review")),
            "epochs_completed": training["epochs_completed"], "best_epoch": training["best_epoch"],
            "training_seconds": training["training_seconds"],
            **{f"val_{key}": val[key] for key in ("macro_precision", "macro_recall", "macro_f1", "fear_precision", "fear_recall", "fear_f1")},
            **{f"test_{key}": metrics[key] for key in ("accuracy", "balanced_accuracy", "macro_precision", "macro_recall", "macro_f1")},
            **{f"test_fear_{key}": report["fear"][key] for key in ("precision", "recall")},
            "test_fear_f1": report["fear"]["f1-score"], "test_samples": metrics["samples"],
            "run_dir": str(run_dir),
        }
        table.append(row)
        for name in CLASSES:
            per_class.append({"run": row["name"], "class": name, "selected": row["selected_by_validation"], **report[name]})
    write_csv(root / "ablation.csv", table, list(table[0]))
    write_csv(root / "per_class.csv", per_class, list(per_class[0]))
    figures = []
    abbreviations = {
        "baseline_cnn": "Weighted CE", "baseline_mlp": "Weighted CE",
        "cnn_balanced_ce": "Sampler + CE", "mlp_balanced_ce": "Sampler + CE",
        "cnn_balanced_ce_noaug": "Sampler + CE\n(no augmentation)",
        "cnn_balanced_focal": "Sampler + focal", "mlp_balanced_focal": "Sampler + focal",
        "cnn_balanced_ce_reviewed": "Sampler + CE\n(reviewed labels)",
        "mlp_balanced_ce_reviewed": "Sampler + CE\n(reviewed labels)",
    }
    fig, axes = plt.subplots(1, 2, figsize=(15, 5))
    for ax, kind in zip(axes, ("cnn", "mlp")):
        rows = [r for r in table if r["model"] == kind]
        positions = np.arange(len(rows))
        colors = ["#138579" if r["selected_by_validation"] else "#759ec6" for r in rows]
        ax.bar(positions, [r["val_macro_f1"] for r in rows], color=colors)
        for x, row in zip(positions, rows):
            ax.text(x, row["val_macro_f1"] + 0.008, f"{row['val_macro_f1']:.3f}", ha="center", fontsize=9)
        ax.set(xticks=positions, xticklabels=[abbreviations[r["name"]] for r in rows], ylim=(0, 0.85),
               ylabel="Validation macro-F1", title=f"{kind.upper()}: validation selection (green)")
        ax.tick_params(axis="x", labelsize=8)
    path = root / "validation_selection.png"
    save_figure(fig, path)
    figures.append(path)

    for scope, keys, title in (
        ("macro", ("test_macro_precision", "test_macro_recall", "test_macro_f1"), "Shared-test macro precision / recall / F1"),
        ("fear", ("test_fear_precision", "test_fear_recall", "test_fear_f1"), "Shared-test fear precision / recall / F1"),
    ):
        fig, axes = plt.subplots(1, 2, figsize=(16, 5))
        for ax, kind in zip(axes, ("cnn", "mlp")):
            rows = [r for r in table if r["model"] == kind]
            positions = np.arange(len(rows))
            for offset, key in enumerate(keys):
                ax.bar(positions + (offset - 1) * 0.24, [r[key] for r in rows], width=0.24,
                       label=("Precision", "Recall", "F1")[offset])
            labels = [abbreviations[r["name"]] + ("\n[selected]" if r["selected_by_validation"] else "") for r in rows]
            ax.set(xticks=positions, xticklabels=labels, ylim=(0, 1), ylabel="Score", title=f"{kind.upper()}: {title}")
            ax.tick_params(axis="x", labelsize=8)
            ax.legend(fontsize=8)
        path = root / f"{scope}_precision_recall.png"
        save_figure(fig, path)
        figures.append(path)

    fig, axes = plt.subplots(1, 2, figsize=(13, 4))
    for ax, kind in zip(axes, ("cnn", "mlp")):
        natural = Counter(r["class_name"] for r in manifest if r["split"] == "train" and (kind == "cnn" or r["feature_index"] >= 0))
        with (root / f"{kind}_balanced_ce/history.csv").open(newline="") as stream:
            history = list(csv.DictReader(stream))
        draws = np.array([sum(int(r[f"train_count_{name}"]) for r in history) for name in CLASSES], dtype=float)
        natural_values = np.array([natural[name] for name in CLASSES], dtype=float)
        positions = np.arange(5)
        ax.bar(positions - 0.18, natural_values / natural_values.sum(), width=0.36, label="Original shuffled exposure")
        ax.bar(positions + 0.18, draws / draws.sum(), width=0.36, label="Actual balanced-sampler draws")
        ax.axhline(0.2, linestyle="--", color="gray", alpha=0.5)
        ax.set(xticks=positions, xticklabels=CLASSES, ylabel="Fraction of training examples", ylim=(0, 0.4), title=kind.upper())
        ax.legend(fontsize=8)
    path = root / "training_class_exposure.png"
    save_figure(fig, path)
    figures.append(path)

    if (root / "augmentation_examples.png").exists():
        figures.append(root / "augmentation_examples.png")

    selected = {kind: next(r for r in table if r["model"] == kind and r["selected_by_validation"])
                for kind in ("cnn", "mlp")}
    label_review = json.loads((root / "label_review/review_summary.json").read_text())
    summary = {
        "selection_rule": selection["selection_rule"], "test_results_used_for_selection": False,
        "shared_test_samples": len(shared_test), "selected": selected,
        "label_review": label_review, "experiments": table,
        "checks": {"same_test_ids_and_labels": True, "same_validation_ids_and_labels_within_model": True,
                   "test_metrics_recomputed": True, "frozen_checkpoint_hashes_verified": True},
    }
    write_json(root / "summary.json", summary)
    notes = [
        "Seven new runs and the two original weighted-loss baselines are compared. All use the same saved data partitions and seed 42.",
        "Checkpoint choices and strategy selection use validation macro-F1. Choices were frozen before any new run's test evaluation.",
        "CNN validation uses the complete validation partition; MLP validation uses faces with features. All test comparisons use the same shared faces.",
        "Sampler+CE retains mild CNN augmentation. The no-augmentation run isolates its effect. Focal uses the same balanced sampler and gamma=2.",
        "Reviewed-label variants apply the recorded visual-review decisions only to training copies. Original labels, features, validation and test targets are unchanged.",
        "Reviewed targets come from a single visual review; they are not independent ground truth. The targeted candidate sample cannot estimate overall dataset label noise.",
        "Different training losses have different scales. Compare precision, recall and F1 rather than absolute CE versus focal loss values.",
        "All scores are single-seed, image-level split results. The test set was previously reported for the baselines; this study does not create an independent new holdout.",
    ]
    portable_summary = {"selected": selected, "shared_test_samples": len(shared_test), "checks": summary["checks"],
                        "review_actions": label_review["actions"]}
    html_report(root / "report.html", "Class balancing, augmentation, focal loss and label review",
                portable_summary, figures, notes)
    # Add a compact numeric table above the embedded figures.
    columns = [("name", "Experiment"), ("val_macro_f1", "Val macro-F1"),
               ("test_macro_precision", "Test macro-P"), ("test_macro_recall", "Test macro-R"),
               ("test_macro_f1", "Test macro-F1"), ("test_fear_precision", "Fear P"),
               ("test_fear_recall", "Fear R")]
    cells = ["<style>table{border-collapse:collapse;width:100%;font-size:13px}td,th{padding:8px;"
             "border-bottom:1px solid #ccd6e2;text-align:left}.selected{background:#d8f3ec}</style>",
             "<h2>All experiment results</h2><div style='overflow-x:auto'><table><tr>"]
    cells.extend(f"<th>{html.escape(title)}</th>" for _, title in columns)
    cells.append("</tr>")
    for row in table:
        cells.append("<tr class='selected'>" if row["selected_by_validation"] else "<tr>")
        for key, _ in columns:
            value = row[key]
            cells.append("<td>" + (f"{value:.4f}" if isinstance(value, float) else html.escape(str(value))) + "</td>")
        cells.append("</tr>")
    cells.append("</table></div>")
    path = root / "report.html"
    document = path.read_text(encoding="utf-8")
    document = document.replace("<h2>Results and configuration</h2>", "".join(cells) + "<h2>Selected runs and verification</h2>", 1)
    path.write_text(document, encoding="utf-8")
    return summary
