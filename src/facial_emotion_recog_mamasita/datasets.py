"""PyTorch inputs shared by scripts, notebooks, and inference."""

from __future__ import annotations

import random
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageEnhance, ImageOps
from torch.utils.data import Dataset


def image_tensor(image: Image.Image) -> torch.Tensor:
    """The identical non-augmented transformation is used for training and inference."""
    image = image.convert("L").resize((48, 48), Image.Resampling.BILINEAR)
    pixels = np.array(image, dtype=np.float32, copy=True) / 255.0
    return torch.from_numpy((pixels - 0.5) / 0.5).unsqueeze(0)


class FaceImages(Dataset):
    def __init__(self, rows: list[dict], raw_root: str | Path, augment: bool = False):
        self.rows = rows
        self.raw_root = Path(raw_root)
        self.augment = augment

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, index: int):
        row = self.rows[index]
        with Image.open(self.raw_root / row["relative_path"]) as source:
            image = source.convert("L")
        if self.augment:
            if random.random() < 0.5:
                image = ImageOps.mirror(image)
            # Modest transformations: preserve facial-expression cues on tiny images.
            image = image.rotate(random.uniform(-10, 10), resample=Image.Resampling.BILINEAR,
                                 translate=(random.randint(-2, 2), random.randint(-2, 2)), fillcolor=128)
            image = ImageEnhance.Contrast(image).enhance(random.uniform(0.9, 1.1))
        return image_tensor(image), int(row["label"])


class FaceFeatures(Dataset):
    def __init__(self, rows: list[dict], values: np.ndarray, mean: np.ndarray, scale: np.ndarray):
        self.rows = rows
        indices = np.array([r["feature_index"] for r in rows], dtype=np.int64)
        if np.any(indices < 0) or np.any(indices >= len(values)):
            raise ValueError("MLP row has no valid feature index")
        self.inputs = torch.from_numpy(((values[indices] - mean) / scale).astype(np.float32))
        self.labels = torch.tensor([r["label"] for r in rows], dtype=torch.long)

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, index: int):
        return self.inputs[index], self.labels[index]


def fit_feature_normalization(values: np.ndarray, training_rows: list[dict]) -> tuple[np.ndarray, np.ndarray]:
    indices = np.array([r["feature_index"] for r in training_rows], dtype=np.int64)
    if np.any(indices < 0):
        raise ValueError("Cannot fit normalization on missing features")
    training = values[indices]
    mean = training.mean(axis=0, dtype=np.float64).astype(np.float32)
    scale = training.std(axis=0, dtype=np.float64).astype(np.float32)
    scale[scale < 1e-6] = 1.0
    return mean, scale


def seed_worker(worker_id: int) -> None:
    seed = torch.initial_seed() % (2**32)
    np.random.seed(seed)
    random.seed(seed)
