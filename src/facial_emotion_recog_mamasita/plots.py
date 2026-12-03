"""Saved PNG figures and portable HTML reports; no presentation software needed."""

from __future__ import annotations

import base64
import html
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
from sklearn.metrics import ConfusionMatrixDisplay, precision_recall_curve, roc_curve, auc

from .data import CLASSES, read_manifest, write_json

plt.rcParams.update({"figure.dpi": 120, "savefig.dpi": 150, "axes.spines.top": False,
                     "axes.spines.right": False, "font.size": 10})


def save_figure(fig, path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)


def html_report(path: str | Path, title: str, summary: dict, figures: list[Path], notes: list[str]) -> None:
    """Embed figures in the HTML, so the file can be opened or shared by itself."""
    parts = ["<!doctype html><html lang='en'><meta charset='utf-8'>",
             f"<title>{html.escape(title)}</title>",
             "<style>body{font:16px system-ui;max-width:1100px;margin:36px auto;padding:0 20px;"
             "color:#172033;background:#f8fafc}h1,h2{color:#173d67}img{width:100%;height:auto;"
             "background:white;border-radius:10px}pre{white-space:pre-wrap;background:white;"
             "padding:18px;border-radius:10px}li{margin:10px 0}figure{margin:28px 0}</style>",
             f"<h1>{html.escape(title)}</h1><ul>"]
    parts.extend(f"<li>{html.escape(note)}</li>" for note in notes)
    parts.append("</ul><h2>Results and configuration</h2><pre>" +
                 html.escape(json.dumps(summary, indent=2, allow_nan=False)) + "</pre>")
    for figure in figures:
        encoded = base64.b64encode(figure.read_bytes()).decode("ascii")
        caption = figure.stem.replace("_", " ").capitalize()
        parts.append(f"<figure><h2>{html.escape(caption)}</h2>"
                     f"<img alt='{html.escape(caption)}' src='data:image/png;base64,{encoded}'></figure>")
    Path(path).write_text("\n".join(parts) + "\n</html>\n", encoding="utf-8")


def plot_history(history: list[dict], output_dir: str | Path, loss_name: str = "Weighted cross-entropy") -> Path:
    path = Path(output_dir) / "learning_curves.png"
    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    epochs = [h["epoch"] for h in history]
    for ax, metric, title in zip(axes, ("loss", "accuracy", "macro_f1"),
                                  (loss_name, "Accuracy", "Macro-F1")):
        for split in ("train", "val"):
            ax.plot(epochs, [h[f"{split}_{metric}"] for h in history], label=split, marker="o", markersize=3)
        ax.set(xlabel="Epoch", ylabel=title, title=title)
        ax.legend()
        ax.grid(alpha=0.2)
    save_figure(fig, path)
    return path


def plot_learning_rate(trace: list[dict], output_dir: str | Path) -> Path:
    path = Path(output_dir) / "learning_rate.png"
    fig, ax = plt.subplots(figsize=(9, 4))
    ax.plot([row["step"] for row in trace], [row["learning_rate"] for row in trace])
    ax.set(xlabel="Optimizer update", ylabel="Learning rate used", title="Observed batch learning-rate schedule")
    ax.grid(alpha=0.2)
    save_figure(fig, path)
    return path


def plot_evaluation(y_true: np.ndarray, probabilities: np.ndarray, report: dict,
                    rows: list[dict], raw_root: str | Path, output_dir: str | Path,
                    prefix: str) -> list[Path]:
    output_dir = Path(output_dir)
    figures = []
    predicted = probabilities.argmax(axis=1)
    for normalize, suffix in ((None, "counts"), ("true", "normalized")):
        fig, ax = plt.subplots(figsize=(7, 6))
        ConfusionMatrixDisplay.from_predictions(y_true, predicted, labels=list(range(5)),
                                                display_labels=CLASSES, normalize=normalize,
                                                values_format="d" if normalize is None else ".2f",
                                                cmap="Blues", ax=ax, colorbar=False)
        ax.set_title(f"{prefix}: confusion matrix ({suffix})")
        path = output_dir / f"{prefix}_confusion_{suffix}.png"
        save_figure(fig, path)
        figures.append(path)

    fig, ax = plt.subplots(figsize=(9, 4))
    positions = np.arange(5)
    for offset, metric in enumerate(("precision", "recall", "f1-score")):
        ax.bar(positions + (offset - 1) * 0.25, [report[c][metric] for c in CLASSES],
               width=0.25, label=metric)
    ax.set(xticks=positions, xticklabels=CLASSES, ylim=(0, 1), ylabel="Score", title=f"{prefix}: per-class metrics")
    ax.legend()
    path = output_dir / f"{prefix}_per_class.png"
    save_figure(fig, path)
    figures.append(path)

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    for label, name in enumerate(CLASSES):
        binary = (y_true == label).astype(int)
        if not 0 < binary.sum() < len(binary):
            continue
        fpr, tpr, _ = roc_curve(binary, probabilities[:, label])
        precision, recall, _ = precision_recall_curve(binary, probabilities[:, label])
        axes[0].plot(fpr, tpr, label=f"{name} (AUC={auc(fpr, tpr):.3f})")
        axes[1].plot(recall, precision, label=name)
    axes[0].plot([0, 1], [0, 1], "k--", alpha=0.4)
    axes[0].set(title="One-vs-rest ROC", xlabel="False positive rate", ylabel="True positive rate")
    axes[1].set(title="One-vs-rest precision–recall", xlabel="Recall", ylabel="Precision")
    for ax in axes:
        ax.legend(fontsize=8)
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1.02)
    path = output_dir / f"{prefix}_roc_pr.png"
    save_figure(fig, path)
    figures.append(path)

    fig, ax = plt.subplots(figsize=(8, 4))
    correct = predicted == y_true
    for mask, label in ((correct, "Correct"), (~correct, "Incorrect")):
        ax.hist(probabilities.max(axis=1)[mask], bins=np.linspace(0, 1, 16), alpha=0.6, label=label)
    ax.set(xlabel="Maximum softmax score (uncalibrated)", ylabel="Samples", title=f"{prefix}: prediction scores")
    ax.legend()
    path = output_dir / f"{prefix}_confidence.png"
    save_figure(fig, path)
    figures.append(path)

    # Deterministic examples; no image files are copied or altered.
    for mask, name in ((correct, "correct"), (~correct, "incorrect")):
        indices = np.flatnonzero(mask)[:12]
        if len(indices) == 0:
            continue
        fig, axes = plt.subplots(3, 4, figsize=(10, 8))
        for ax in axes.flat:
            ax.axis("off")
        for ax, index in zip(axes.flat, indices):
            with Image.open(Path(raw_root) / rows[index]["relative_path"]) as image:
                ax.imshow(image.convert("L"), cmap="gray", vmin=0, vmax=255)
            ax.set_title(f"True: {CLASSES[y_true[index]]}\nPred: {CLASSES[predicted[index]]} "
                         f"({probabilities[index].max():.2f})", fontsize=9)
        fig.suptitle(f"{prefix}: {name} predictions")
        path = output_dir / f"{prefix}_{name}_examples.png"
        save_figure(fig, path)
        figures.append(path)
    return figures


def data_report(prepared_dir: str | Path, output_dir: str | Path = "results/data") -> dict:
    rows, audit = read_manifest(prepared_dir)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    figures = []
    fig, axes = plt.subplots(1, 2, figsize=(13, 4))
    positions = np.arange(5)
    for offset, (name, counts) in enumerate((("Original valid crops", audit["valid_image_counts"]),
                                           ("Archive rows", audit["archive_class_counts"]))):
        axes[0].bar(positions + (offset - 0.5) * 0.35, [counts.get(c, 0) for c in CLASSES], width=0.35, label=name)
    axes[0].set(xticks=positions, xticklabels=CLASSES, title="Images and existing features", ylabel="Samples")
    axes[0].legend()
    bottom = np.zeros(5)
    for split in ("train", "val", "test"):
        counts = np.array([sum(r["class_name"] == c and r["split"] == split for r in rows) for c in CLASSES])
        axes[1].bar(positions, counts, bottom=bottom, label=split)
        bottom += counts
    axes[1].set(xticks=positions, xticklabels=CLASSES, title="Cleaned split distribution", ylabel="Unique crops")
    axes[1].legend()
    path = output_dir / "class_distribution.png"
    save_figure(fig, path)
    figures.append(path)

    fig, axes = plt.subplots(5, 6, figsize=(10, 9))
    for label, name in enumerate(CLASSES):
        examples = [r for r in rows if r["label"] == label and r["split"] == "train"][:6]
        for ax in axes[label]:
            ax.axis("off")
        for ax, row in zip(axes[label], examples):
            with Image.open(Path(audit["raw_root"]) / row["relative_path"]) as image:
                ax.imshow(image.convert("L"), cmap="gray", vmin=0, vmax=255)
            ax.set_title(name)
    path = output_dir / "training_examples.png"
    save_figure(fig, path)
    figures.append(path)
    write_json(output_dir / "audit.json", audit)
    html_report(output_dir / "report.html", "Facial expression dataset audit", audit, figures, audit["limitations"])
    return audit
