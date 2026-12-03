"""Held-out evaluation, saved figures, and comparisons on identical faces."""

from __future__ import annotations

import json
import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
from sklearn.metrics import (accuracy_score, balanced_accuracy_score, classification_report,
                             confusion_matrix, f1_score, log_loss, roc_auc_score)

from .data import CLASSES, write_csv, write_json
from .plots import html_report, plot_evaluation, save_figure
from .training import DataBundle, TrainConfig, load_checkpoint, make_data, resolve_device


@torch.inference_mode()
def predict_loader(model, loader, device: torch.device) -> tuple[np.ndarray, np.ndarray]:
    model.eval()
    probabilities, labels = [], []
    for inputs, target in loader:
        probabilities.append(model(inputs.to(device)).softmax(dim=1).cpu().numpy())
        labels.append(target.numpy())
    return np.concatenate(labels), np.concatenate(probabilities)


def classification_metrics(y_true: np.ndarray, probabilities: np.ndarray) -> tuple[dict, dict]:
    probabilities = np.asarray(probabilities, dtype=np.float64)
    if probabilities.shape != (len(y_true), len(CLASSES)) or not np.isfinite(probabilities).all():
        raise ValueError("Invalid prediction probabilities")
    if np.any(probabilities < 0) or not np.allclose(probabilities.sum(axis=1), 1, atol=1e-5):
        raise ValueError("Predictions must be nonnegative probabilities summing to one")
    # Normalize float32 softmax roundoff before passing to metric functions.
    probabilities = probabilities / probabilities.sum(axis=1, keepdims=True)
    predicted = probabilities.argmax(axis=1)
    report = classification_report(y_true, predicted, labels=list(range(5)), target_names=CLASSES,
                                   output_dict=True, zero_division=0)
    metrics = {
        "samples": len(y_true), "accuracy": float(accuracy_score(y_true, predicted)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, predicted)),
        "macro_precision": float(report["macro avg"]["precision"]),
        "macro_recall": float(report["macro avg"]["recall"]),
        "macro_f1": float(f1_score(y_true, predicted, labels=list(range(5)), average="macro", zero_division=0)),
        "weighted_f1": float(f1_score(y_true, predicted, labels=list(range(5)), average="weighted", zero_division=0)),
        "cross_entropy": float(log_loss(y_true, probabilities, labels=list(range(5)))),
        "macro_roc_auc_ovr": float(roc_auc_score(y_true, probabilities, labels=list(range(5)),
                                               multi_class="ovr", average="macro")) if len(np.unique(y_true)) == 5 else None,
        "confusion_matrix": confusion_matrix(y_true, predicted, labels=list(range(5))).tolist(),
    }
    return metrics, report


def validate_run(run_dir: str | Path, output_dir: str | Path | None = None,
                 device: str = "auto", data: DataBundle | None = None) -> dict:
    """Evaluate only the unchanged validation partition; never iterate test loaders."""
    run_dir = Path(run_dir)
    output_dir = Path(output_dir) if output_dir else run_dir
    target_device = resolve_device(device)
    model, checkpoint = load_checkpoint(run_dir / "best.pt", target_device)
    config = TrainConfig(**checkpoint["config"])
    config.device = str(target_device)
    normalization = None
    if checkpoint["model"] == "mlp":
        normalization = (checkpoint["feature_mean"].numpy(), checkpoint["feature_scale"].numpy())
    data = data or make_data(config, normalization)
    if data.audit["manifest_sha256"] != checkpoint["manifest_sha256"]:
        raise ValueError("Validation checkpoint and manifest differ")
    if data.audit["features_sha256"] != checkpoint["features_sha256"]:
        raise ValueError("Validation checkpoint and feature archive differ")
    if data.training_review_sha256 != checkpoint.get("training_review_sha256"):
        raise ValueError("Training review changed since checkpoint creation")
    labels, probabilities = predict_loader(model, data.loaders["val"], target_device)
    metrics, report = classification_metrics(labels, probabilities)
    metrics.update({"model": checkpoint["model"], "best_epoch": checkpoint["epoch"],
                    "manifest_sha256": checkpoint["manifest_sha256"],
                    "features_sha256": checkpoint["features_sha256"],
                    "fear_precision": report["fear"]["precision"],
                    "fear_recall": report["fear"]["recall"], "fear_f1": report["fear"]["f1-score"],
                    "split": "val", "smoke_run": checkpoint["smoke_run"]})
    write_json(output_dir / "metrics_val.json", metrics)
    write_json(output_dir / "classification_report_val.json", report)
    np.savez_compressed(output_dir / "predictions_val.npz", y_true=labels, probabilities=probabilities,
                        sample_ids=np.array([r["sample_id"] for r in data.datasets["val"].rows]))
    return metrics


@torch.inference_mode()
def benchmark_forward(model, example: torch.Tensor, device: torch.device, repeats: int = 30) -> dict:
    """Batch-size-one forward pass; excludes loading, detection and preprocessing."""
    inputs = example.unsqueeze(0).to(device)
    model.eval()
    for _ in range(5):
        model(inputs)
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    timings = []
    for _ in range(repeats):
        start = time.perf_counter()
        model(inputs)
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        timings.append((time.perf_counter() - start) * 1000)
    return {"forward_ms_median": float(np.median(timings)), "benchmark_repeats": repeats,
            "benchmark_scope": "batch=1 model forward only; excludes face detection, preprocessing and transfers",
            "parameters": sum(p.numel() for p in model.parameters()), "device": str(device),
            "device_name": torch.cuda.get_device_name(device) if device.type == "cuda" else "CPU"}


def evaluate_run(run_dir: str | Path, prepared_dir: str | None = None,
                 features_path: str | None = None, raw_root: str | None = None,
                 device: str = "auto", data: DataBundle | None = None) -> dict:
    run_dir = Path(run_dir)
    target_device = resolve_device(device)
    model, checkpoint = load_checkpoint(run_dir / "best.pt", target_device)
    config = TrainConfig(**checkpoint["config"])
    config.device = str(target_device)
    if prepared_dir:
        config.prepared_dir = prepared_dir
    if features_path:
        config.features_path = features_path
    if raw_root:
        config.raw_root = raw_root
    normalization = None
    if checkpoint["model"] == "mlp":
        normalization = (checkpoint["feature_mean"].numpy(), checkpoint["feature_scale"].numpy())
    data = data or make_data(config, normalization)
    if data.audit["manifest_sha256"] != checkpoint["manifest_sha256"]:
        raise ValueError("Checkpoint and evaluation manifest differ")
    if data.audit["features_sha256"] != checkpoint["features_sha256"]:
        raise ValueError("Checkpoint and feature archive provenance differ")
    if data.input_dim != checkpoint["input_dim"]:
        raise ValueError("Checkpoint and evaluation input dimensions differ")
    if data.training_review_sha256 != checkpoint.get("training_review_sha256"):
        raise ValueError("Training review changed since checkpoint creation")
    figures = [run_dir / name for name in ("learning_curves.png", "learning_rate.png") if (run_dir / name).exists()]
    evaluations = {}
    for name in ("test_shared", "test_full"):
        if name not in data.loaders:
            continue
        labels, probabilities = predict_loader(model, data.loaders[name], target_device)
        rows = data.datasets[name].rows
        metrics, report = classification_metrics(labels, probabilities)
        metrics.update(benchmark_forward(model, data.datasets[name][0][0], target_device))
        metrics.update({"manifest_sha256": checkpoint["manifest_sha256"],
                        "features_sha256": checkpoint["features_sha256"],
                        "classes": CLASSES, "model": checkpoint["model"],
                        "best_epoch": checkpoint["epoch"], "smoke_run": checkpoint["smoke_run"]})
        write_json(run_dir / f"metrics_{name}.json", metrics)
        write_json(run_dir / f"classification_report_{name}.json", report)
        write_csv(run_dir / f"per_class_{name}.csv", [{"class": c, **report[c]} for c in CLASSES],
                  ["class", "precision", "recall", "f1-score", "support"])
        np.savez_compressed(run_dir / f"predictions_{name}.npz", y_true=labels, probabilities=probabilities,
                            sample_ids=np.array([r["sample_id"] for r in rows]),
                            relative_paths=np.array([r["relative_path"] for r in rows]))
        prediction_rows = []
        for row, true, scores in zip(rows, labels, probabilities):
            prediction_rows.append({"sample_id": row["sample_id"], "relative_path": row["relative_path"],
                                    "true": CLASSES[int(true)], "predicted": CLASSES[int(scores.argmax())],
                                    **{f"p_{c}": float(score) for c, score in zip(CLASSES, scores)}})
        write_csv(run_dir / f"predictions_{name}.csv", prediction_rows,
                  ["sample_id", "relative_path", "true", "predicted", *[f"p_{c}" for c in CLASSES]])
        figures.extend(plot_evaluation(labels, probabilities, report, rows, data.raw_root, run_dir, name))
        evaluations[name] = metrics
    notes = [
        "The best checkpoint was selected by validation macro-F1. Test data does not select epochs or hyperparameters.",
        "test_shared contains only deduplicated test faces with existing features and is used for the model comparison.",
        "test_full (CNN only) also includes test faces without extracted features.",
        "CNN and MLP have different training coverage; the comparison evaluates complete pipelines, not architecture alone.",
        "Softmax scores are uncalibrated. There is no trained neutral or unknown class.",
        *data.audit["limitations"],
    ]
    if checkpoint["smoke_run"]:
        notes.insert(0, "SMOKE TEST: tiny subsets and short training; these scores are not project results.")
    html_report(run_dir / "report.html", f"{checkpoint['model'].upper()} facial expression experiment",
                {"evaluation": evaluations, "training_config": checkpoint["config"]}, figures, notes)
    return evaluations


def compare_runs(cnn_dir: str | Path = "results/cnn", mlp_dir: str | Path = "results/mlp",
                 output_dir: str | Path = "results/comparison") -> dict:
    cnn_dir, mlp_dir, output_dir = Path(cnn_dir), Path(mlp_dir), Path(output_dir)
    runs = {}
    for kind, directory in (("cnn", cnn_dir), ("mlp", mlp_dir)):
        metrics = json.loads((directory / "metrics_test_shared.json").read_text(encoding="utf-8"))
        if metrics["model"] != kind:
            raise ValueError(f"Expected a {kind} run in {directory}")
        report = json.loads((directory / "classification_report_test_shared.json").read_text(encoding="utf-8"))
        with np.load(directory / "predictions_test_shared.npz", allow_pickle=False) as archive:
            predictions = {key: archive[key] for key in ("sample_ids", "y_true", "probabilities")}
        order = np.argsort(predictions["sample_ids"])
        predictions = {key: value[order] for key, value in predictions.items()}
        if len(set(predictions["sample_ids"].tolist())) != len(predictions["sample_ids"]):
            raise ValueError("A comparison run has repeated test sample IDs")
        runs[kind] = {"metrics": metrics, "report": report, "predictions": predictions}
    first, second = runs["cnn"], runs["mlp"]
    for key in ("manifest_sha256", "features_sha256", "classes", "smoke_run"):
        if first["metrics"][key] != second["metrics"][key]:
            raise ValueError(f"Cannot compare runs with different {key}")
    for key in ("sample_ids", "y_true"):
        if not np.array_equal(first["predictions"][key], second["predictions"][key]):
            raise ValueError("Runs must be evaluated on exactly the same test sample IDs and labels")
    output_dir.mkdir(parents=True, exist_ok=True)
    # Old baseline reports predate the explicit macro precision/recall fields.
    for run in runs.values():
        run["metrics"].setdefault("macro_precision", run["report"]["macro avg"]["precision"])
        run["metrics"].setdefault("macro_recall", run["report"]["macro avg"]["recall"])
    fields = ["model", "samples", "accuracy", "balanced_accuracy", "macro_precision", "macro_recall", "macro_f1", "weighted_f1",
              "cross_entropy", "macro_roc_auc_ovr", "parameters", "forward_ms_median", "device", "device_name"]
    table = [{key: run["metrics"][key] for key in fields} for run in runs.values()]
    write_csv(output_dir / "comparison.csv", table, fields)
    figures = []
    fig, ax = plt.subplots(figsize=(9, 4))
    metrics = ("accuracy", "balanced_accuracy", "macro_f1", "weighted_f1")
    positions = np.arange(len(metrics))
    for offset, (kind, run) in enumerate(runs.items()):
        ax.bar(positions + (offset - 0.5) * 0.35, [run["metrics"][m] for m in metrics], width=0.35, label=kind.upper())
    ax.set(xticks=positions, xticklabels=[m.replace("_", " ") for m in metrics], ylim=(0, 1),
           ylabel="Score", title="Same test faces: CNN vs deep MLP")
    ax.legend()
    path = output_dir / "overall_metrics.png"
    save_figure(fig, path)
    figures.append(path)
    fig, ax = plt.subplots(figsize=(9, 4))
    positions = np.arange(5)
    for offset, (kind, run) in enumerate(runs.items()):
        ax.bar(positions + (offset - 0.5) * 0.35, [run["report"][c]["f1-score"] for c in CLASSES], width=0.35, label=kind.upper())
    ax.set(xticks=positions, xticklabels=CLASSES, ylim=(0, 1), ylabel="F1", title="Per-class F1 on shared test set")
    ax.legend()
    path = output_dir / "per_class_f1.png"
    save_figure(fig, path)
    figures.append(path)
    timing_comparable = all(first["metrics"][k] == second["metrics"][k] for k in ("device", "device_name"))
    if timing_comparable:
        fig, ax = plt.subplots(figsize=(6, 4))
        ax.bar(["CNN", "MLP"], [runs[k]["metrics"]["forward_ms_median"] for k in ("cnn", "mlp")])
        ax.set(ylabel="Median milliseconds per face", title="Forward pass only; excludes detection/preprocessing")
        path = output_dir / "forward_latency.png"
        save_figure(fig, path)
        figures.append(path)
    summary = {"models": table, "shared_test_samples": first["metrics"]["samples"],
               "manifest_sha256": first["metrics"]["manifest_sha256"],
               "features_sha256": first["metrics"]["features_sha256"],
               "smoke_run": first["metrics"]["smoke_run"], "timing_comparable": timing_comparable}
    write_json(output_dir / "comparison.json", summary)
    notes = ["Both models were evaluated on identical held-out faces and labels.",
             "CNN training can include additional faces without extracted features; MLP training cannot.",
             "Latency measures the classifier only, not total webcam speed.",
             "The dataset has no identity metadata; results do not establish performance on unseen people."]
    if summary["smoke_run"]:
        notes.insert(0, "SMOKE TEST RESULTS ONLY: do not report these as final model performance.")
    if not timing_comparable:
        notes.append("Devices differ, so classifier timing is not compared in a chart.")
    html_report(output_dir / "report.html", "CNN and deep MLP comparison", summary, figures, notes)
    return summary
