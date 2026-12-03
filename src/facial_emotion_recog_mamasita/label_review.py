"""Training-only visual review candidates; model disagreement is not a relabeling rule."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
from torch.utils.data import DataLoader

from .data import CLASSES, read_manifest, write_csv, write_json
from .datasets import FaceImages
from .evaluation import predict_loader
from .plots import save_figure
from .training import load_checkpoint, resolve_device, seed_everything


def build_label_review(output_dir="results/balancing/label_review", random_per_class=10,
                       hard_per_class=10, device="auto"):
    """Sample every class randomly and add confident training-set disagreements."""
    seed_everything(42)
    rows, audit = read_manifest()
    rows = [r for r in rows if r["split"] == "train"]
    dataset = FaceImages(rows, audit["raw_root"], augment=False)
    target_device = resolve_device(device)
    model, checkpoint = load_checkpoint("results/cnn/best.pt", target_device)
    if checkpoint["manifest_sha256"] != audit["manifest_sha256"]:
        raise ValueError("Review checkpoint and image manifest differ")
    labels, probabilities = predict_loader(model, DataLoader(dataset, batch_size=256), target_device)
    predicted = probabilities.argmax(axis=1)
    rng = np.random.default_rng(42)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    candidates = []
    for label, name in enumerate(CLASSES):
        indices = np.flatnonzero(labels == label)
        random_indices = rng.choice(indices, size=min(random_per_class, len(indices)), replace=False).tolist()
        random_set = set(random_indices)
        hard = [int(i) for i in indices if predicted[i] != label and i not in random_set]
        hard.sort(key=lambda i: (-(probabilities[i, predicted[i]] - probabilities[i, label]), rows[i]["sample_id"]))
        selections = [(i, "random") for i in random_indices] + [(i, "model_disagreement") for i in hard[:hard_per_class]]
        fig, axes = plt.subplots(4, 5, figsize=(13, 11))
        for ax in axes.flat:
            ax.axis("off")
        for ax, (index, reason) in zip(axes.flat, selections):
            row = rows[index]
            number = len(candidates) + 1
            candidates.append({"review_id": number, "sample_id": row["sample_id"],
                               "relative_path": row["relative_path"], "split": "train", "label": name,
                               "predicted": CLASSES[int(predicted[index])], "p_label": float(probabilities[index, label]),
                               "p_predicted": float(probabilities[index, predicted[index]]), "selection": reason})
            with Image.open(Path(audit["raw_root"]) / row["relative_path"]) as image:
                ax.imshow(image.convert("L"), cmap="gray", vmin=0, vmax=255, interpolation="nearest")
            ax.set_title(f"#{number} {reason}\nPred: {CLASSES[int(predicted[index])]} "
                         f"{probabilities[index,predicted[index]]:.2f}\nLabel score: {probabilities[index,label]:.2f}", fontsize=8)
        fig.suptitle(f"Training labels: {name} — random sample and model disagreements", fontsize=14)
        save_figure(fig, output_dir / f"review_{name}.png")
    write_csv(output_dir / "candidates.csv", candidates, list(candidates[0]))
    write_json(output_dir / "sampling.json", {
        "split": "train", "random_per_class": random_per_class, "hard_per_class": hard_per_class,
        "candidate_count": len(candidates), "seed": 42, "manifest_sha256": audit["manifest_sha256"],
        "selection_model": "original CNN checkpoint", "labels_changed": 0,
        "policy": "Review visible expression and image quality. Disagreement alone never changes a label.",
    })
    return candidates
