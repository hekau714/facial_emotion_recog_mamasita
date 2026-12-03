"""Validate the existing archive, deduplicate face crops, and save one split."""

from __future__ import annotations

import csv
import hashlib
import json
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path, PureWindowsPath

import numpy as np
from PIL import Image, UnidentifiedImageError
from sklearn.model_selection import train_test_split
from tqdm.auto import tqdm

CLASSES = ["angry", "fear", "happy", "sad", "surprised"]
DEFAULT_RAW_ROOT = "datasets/samithsachidanandan/human-face-emotions/versions/2/Data"
DEFAULT_FEATURES = "datasets/features.npz"
DEFAULT_PREPARED = "datasets/prepared"
MANIFEST_FIELDS = ["sample_id", "relative_path", "label", "class_name", "source_class", "feature_index", "split"]


def canonical_class(value: str) -> str:
    name = value.strip().lower()
    if name in {"suprise", "surprise", "suprised"}:
        name = "surprised"
    if name not in CLASSES:
        raise ValueError(f"Unknown class {value!r}; expected {CLASSES}")
    return name


def file_sha256(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def write_json(path: str | Path, value: dict | list) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def write_csv(path: str | Path, rows: list[dict], fields: list[str]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


@dataclass
class FeatureArchive:
    values: np.ndarray
    labels: np.ndarray
    paths: list[str]
    source_classes: list[str]
    mode: str


def load_features(path: str | Path, mode: str = "blendshapes") -> FeatureArchive:
    if mode not in {"blendshapes", "landmarks", "combined"}:
        raise ValueError("Feature mode must be blendshapes, landmarks, or combined")
    with np.load(path, allow_pickle=False) as archive:
        required = {"blendshapes", "landmarks", "y", "paths", "classes"}
        if not required.issubset(archive.files):
            raise ValueError(f"Feature archive is missing {sorted(required - set(archive.files))}")
        source_classes = archive["classes"].tolist()
        if not isinstance(source_classes, list) or sorted(map(canonical_class, source_classes)) != CLASSES:
            raise ValueError("Archive must contain each of the five classes exactly once")
        labels = archive["y"]
        paths_array = archive["paths"]
        if labels.ndim != 1 or labels.dtype.kind not in "iu":
            raise ValueError("y must be a one-dimensional integer array")
        if paths_array.ndim != 1 or paths_array.dtype.kind not in "US":
            raise ValueError("paths must be a one-dimensional string array")
        if len(labels) == 0 or len(paths_array) != len(labels):
            raise ValueError("Feature paths and labels must be nonempty and have equal lengths")
        if labels.min() < 0 or labels.max() >= len(source_classes):
            raise ValueError("Feature label is outside classes array")
        remap = np.array([CLASSES.index(canonical_class(c)) for c in source_classes])
        labels = remap[labels].astype(np.int64)
        parts = []
        if mode in {"blendshapes", "combined"}:
            blend = archive["blendshapes"]
            if blend.shape != (len(labels), 52):
                raise ValueError(f"Expected (N, 52) blendshapes, got {blend.shape}")
            parts.append(blend)
        if mode in {"landmarks", "combined"}:
            landmarks = archive["landmarks"]
            if landmarks.shape != (len(labels), 478, 3):
                raise ValueError(f"Expected (N, 478, 3) landmarks, got {landmarks.shape}")
            parts.append(landmarks.reshape(len(labels), -1))
        values = np.concatenate(parts, axis=1).astype(np.float32)
        if not np.isfinite(values).all():
            raise ValueError("Features contain NaN or infinity")
        return FeatureArchive(values, labels, paths_array.astype(str).tolist(), source_classes, mode)


def feature_path_key(path: str) -> tuple[str, str]:
    """Read Windows or POSIX paths saved on another teammate's machine."""
    parts = PureWindowsPath(path.replace("/", "\\")).parts
    if len(parts) < 2:
        raise ValueError(f"Feature path has no class folder: {path!r}")
    return canonical_class(parts[-2]), parts[-1].lower()


def stratified_partitions(rows: list[dict], seed: int = 42,
                          val_fraction: float = 0.15, test_fraction: float = 0.15) -> list[dict]:
    if not 0 < val_fraction < 1 or not 0 < test_fraction < 1 or val_fraction + test_fraction >= 1:
        raise ValueError("Validation and test fractions must be positive and sum to less than 1")
    indices = np.arange(len(rows))
    labels = np.array([r["label"] for r in rows])
    train_val, test = train_test_split(indices, test_size=test_fraction, stratify=labels, random_state=seed)
    train, val = train_test_split(train_val, test_size=val_fraction / (1 - test_fraction),
                                 stratify=labels[train_val], random_state=seed)
    for split, selected in (("train", train), ("val", val), ("test", test)):
        for index in selected:
            rows[int(index)]["split"] = split
    return rows


def prepare_data(raw_root: str | Path = DEFAULT_RAW_ROOT, features_path: str | Path = DEFAULT_FEATURES,
                 output_dir: str | Path = DEFAULT_PREPARED, seed: int = 42,
                 val_fraction: float = 0.15, test_fraction: float = 0.15) -> dict:
    """Never extracts features. Match saved paths, hash decoded pixels, then split."""
    raw_root, features_path, output_dir = Path(raw_root), Path(features_path), Path(output_dir)
    if not raw_root.is_dir():
        raise FileNotFoundError(f"Original face images not found: {raw_root}")
    archive = load_features(features_path)
    feature_lookup = {}
    for index, path in enumerate(archive.paths):
        key = feature_path_key(path)
        if key[0] != CLASSES[int(archive.labels[index])]:
            raise ValueError(f"Feature path and label disagree at archive row {index}: {path}")
        if key in feature_lookup:
            raise ValueError(f"Ambiguous repeated feature path: {path}")
        feature_lookup[key] = index

    groups = defaultdict(list)
    excluded = []
    original_counts = Counter()
    valid_counts = Counter()
    matched_indices = set()
    folders = sorted(p for p in raw_root.iterdir() if p.is_dir())
    if sorted(canonical_class(p.name) for p in folders) != CLASSES:
        raise ValueError("Raw root must contain exactly one folder for each of the five classes")
    for folder in folders:
        name = canonical_class(folder.name)
        for path in tqdm(sorted(folder.iterdir()), desc=f"Audit {name}"):
            if not path.is_file():
                continue
            original_counts[name] += 1
            relative = path.relative_to(raw_root).as_posix()
            if path.suffix.lower() != ".png":
                excluded.append({"relative_path": relative, "reason": "not_png"})
                continue
            try:
                with Image.open(path) as image:
                    if image.size != (48, 48):
                        excluded.append({"relative_path": relative, "reason": "not_48x48"})
                        continue
                    pixels = np.asarray(image.convert("L"), dtype=np.uint8)
                    sample_id = hashlib.sha256(pixels.tobytes()).hexdigest()
            except (UnidentifiedImageError, OSError, ValueError):
                excluded.append({"relative_path": relative, "reason": "unreadable"})
                continue
            valid_counts[name] += 1
            feature_index = feature_lookup.get((name, path.name.lower()), -1)
            if feature_index >= 0:
                matched_indices.add(feature_index)
            groups[sample_id].append({
                "sample_id": sample_id, "relative_path": relative, "label": CLASSES.index(name),
                "class_name": name, "source_class": folder.name, "feature_index": feature_index,
            })

    rows = []
    conflict_groups = 0
    duplicate_copies = 0
    for group in groups.values():
        if len({r["label"] for r in group}) > 1:
            conflict_groups += 1
            excluded.extend({"relative_path": r["relative_path"], "reason": "conflicting_labels"} for r in group)
            continue
        # Prefer a copy with existing features so a deduplication does not discard MLP coverage.
        group.sort(key=lambda r: (r["feature_index"] < 0, r["relative_path"]))
        rows.append(group[0])
        duplicate_copies += len(group) - 1
        excluded.extend({"relative_path": r["relative_path"], "reason": "duplicate_pixels"} for r in group[1:])
    rows.sort(key=lambda r: r["sample_id"])
    stratified_partitions(rows, seed, val_fraction, test_fraction)
    for split in ("train", "val", "test"):
        shared_counts = Counter(r["class_name"] for r in rows if r["split"] == split and r["feature_index"] >= 0)
        if any(shared_counts[c] == 0 for c in CLASSES):
            raise ValueError(f"The {split} shared subset is missing a class; check feature matching or split sizes")
    output_dir.mkdir(parents=True, exist_ok=True)
    write_csv(output_dir / "manifest.csv", rows, MANIFEST_FIELDS)
    write_csv(output_dir / "excluded.csv", excluded, ["relative_path", "reason"])
    missing = [archive.paths[i] for i in range(len(archive.paths)) if i not in matched_indices]
    audit = {
        "schema_version": 1, "classes": CLASSES, "seed": seed,
        "val_fraction": val_fraction, "test_fraction": test_fraction,
        "raw_root": str(raw_root.resolve()), "features_path": str(features_path.resolve()),
        "features_sha256": file_sha256(features_path),
        "manifest_sha256": file_sha256(output_dir / "manifest.csv"),
        "archive_samples": len(archive.labels),
        "archive_class_counts": dict(zip(CLASSES, np.bincount(archive.labels, minlength=5).tolist())),
        "raw_file_counts": dict(original_counts), "valid_image_counts": dict(valid_counts),
        "conflicting_pixel_groups": conflict_groups, "duplicate_copies_removed": duplicate_copies,
        "excluded_reasons": dict(Counter(r["reason"] for r in excluded)),
        "unmatched_feature_rows": len(missing), "unmatched_feature_examples": missing[:10],
        "retained_images": len(rows),
        "split_counts": {s: {"images": sum(r["split"] == s for r in rows),
                              "with_features": sum(r["split"] == s and r["feature_index"] >= 0 for r in rows)}
                         for s in ("train", "val", "test")},
        "limitations": ["Exact decoded-pixel duplicates are removed; near-duplicates may remain.",
                        "Identity metadata is unavailable, so this is not a subject-disjoint split.",
                        "External features are matched by class and filename; extraction provenance is not verified."],
    }
    write_json(output_dir / "audit.json", audit)
    return audit


def read_manifest(prepared_dir: str | Path = DEFAULT_PREPARED) -> tuple[list[dict], dict]:
    prepared_dir = Path(prepared_dir)
    audit = json.loads((prepared_dir / "audit.json").read_text(encoding="utf-8"))
    if file_sha256(prepared_dir / "manifest.csv") != audit["manifest_sha256"]:
        raise ValueError("Manifest was changed after preparation; regenerate the prepared data")
    with (prepared_dir / "manifest.csv").open(newline="", encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    for row in rows:
        row["label"] = int(row["label"])
        row["feature_index"] = int(row["feature_index"])
        if row["split"] not in {"train", "val", "test"} or row["class_name"] != CLASSES[row["label"]]:
            raise ValueError("Invalid manifest row")
    if len({r["sample_id"] for r in rows}) != len(rows):
        raise ValueError("Manifest contains duplicate sample IDs")
    return rows, audit


def select_rows(rows: list[dict], split: str, shared: bool = False,
                max_per_class: int | None = None) -> list[dict]:
    selected = [r for r in rows if r["split"] == split and (not shared or r["feature_index"] >= 0)]
    if max_per_class is not None:
        if max_per_class < 1:
            raise ValueError("max_per_class must be positive")
        # The sample hash is independent of directory enumeration and archive order.
        counts = Counter()
        limited = []
        for row in sorted(selected, key=lambda r: r["sample_id"]):
            if counts[row["label"]] < max_per_class:
                limited.append(row)
                counts[row["label"]] += 1
        selected = limited
    if not selected:
        raise ValueError(f"No samples for {split} (shared={shared})")
    return selected


def apply_training_review(training_rows: list[dict], manifest_rows: list[dict],
                          review_path: str | Path | None) -> list[dict]:
    """Apply explicit, versioned visual-review decisions to training copies only."""
    if review_path is None:
        return training_rows
    lookup = {r["sample_id"]: r for r in manifest_rows}
    with Path(review_path).open(newline="", encoding="utf-8") as stream:
        decisions = list(csv.DictReader(stream))
    overrides = {}
    for decision in decisions:
        sample_id = decision["sample_id"]
        if sample_id in overrides:
            raise ValueError("Duplicate sample ID in training review")
        row = lookup.get(sample_id)
        if row is None or row["split"] != "train":
            raise ValueError("Training review may only refer to known training samples")
        if canonical_class(decision["original_class"]) != row["class_name"]:
            raise ValueError("Review original label does not match the saved manifest")
        if decision["action"] not in {"retain", "relabel", "exclude"}:
            raise ValueError("Unknown review action")
        if decision["action"] == "relabel":
            canonical_class(decision["new_class"])
        overrides[sample_id] = decision
    selected = []
    for row in training_rows:
        row = dict(row)
        decision = overrides.get(row["sample_id"])
        if decision is not None:
            if decision["action"] == "exclude":
                continue
            if decision["action"] == "relabel":
                row["class_name"] = canonical_class(decision["new_class"])
                row["label"] = CLASSES.index(row["class_name"])
        selected.append(row)
    return selected
