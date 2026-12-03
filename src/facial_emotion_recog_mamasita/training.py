"""Reusable training steps called directly by both notebooks and the CLI."""

from __future__ import annotations

import os
import math
import random
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import accuracy_score, precision_recall_fscore_support
from torch import nn
from torch.utils.data import DataLoader, WeightedRandomSampler
from tqdm.auto import tqdm

from .data import (CLASSES, DEFAULT_FEATURES, DEFAULT_PREPARED, file_sha256,
                   load_features, read_manifest, select_rows, write_csv, write_json, apply_training_review)
from .datasets import FaceFeatures, FaceImages, fit_feature_normalization, seed_worker
from .models import build_model, CNN_CHANNELS
from .losses import FocalLoss
from .plots import plot_history, plot_learning_rate


@dataclass
class TrainConfig:
    model: str = "cnn"
    prepared_dir: str = DEFAULT_PREPARED
    features_path: str = DEFAULT_FEATURES
    raw_root: str | None = None
    output_dir: str = "results/cnn"
    feature_mode: str = "blendshapes"
    epochs: int = 40
    batch_size: int = 128
    learning_rate: float = 1e-3
    weight_decay: float = 1e-4
    patience: int = 8
    min_delta: float = 1e-4
    seed: int = 42
    device: str = "auto"
    workers: int = 0
    augment: bool = True
    class_weights: bool = True
    max_per_class: int | None = None
    sampling: str = "shuffle"
    loss: str = "cross_entropy"
    focal_gamma: float = 2.0
    training_review: str | None = None
    scheduler: str = "plateau"
    early_stopping: bool = True
    max_learning_rate: float | None = None
    onecycle_pct_start: float = 0.3
    onecycle_div_factor: float = 25.0
    onecycle_final_div_factor: float = 10000.0
    cnn_variant: str = "small"

    def validate(self) -> None:
        if self.model not in {"cnn", "mlp"}:
            raise ValueError("model must be cnn or mlp")
        if self.cnn_variant not in CNN_CHANNELS or (self.model == "mlp" and self.cnn_variant != "small"):
            raise ValueError("CNN variant must be small or wide and only applies to CNN models")
        if self.epochs < 1 or self.batch_size < 1 or self.patience < 1 or self.workers < 0:
            raise ValueError("epochs, batch size and patience must be positive; workers cannot be negative")
        if self.learning_rate <= 0 or self.weight_decay < 0 or self.min_delta < 0:
            raise ValueError("Invalid optimizer or early-stopping settings")
        if self.feature_mode not in {"blendshapes", "landmarks", "combined"}:
            raise ValueError("Invalid feature mode")
        if self.sampling not in {"shuffle", "balanced"} or self.loss not in {"cross_entropy", "focal"}:
            raise ValueError("Invalid sampling policy or loss")
        if not math.isfinite(self.focal_gamma) or self.focal_gamma < 0:
            raise ValueError("Focal gamma must be finite and nonnegative")
        if self.sampling == "balanced" and self.class_weights:
            raise ValueError("Balanced sampling requires class_weights=False to avoid double compensation")
        if self.scheduler not in {"plateau", "onecycle"}:
            raise ValueError("scheduler must be plateau or onecycle")
        if self.max_learning_rate is not None and (not math.isfinite(self.max_learning_rate) or self.max_learning_rate <= 0):
            raise ValueError("Maximum learning rate must be finite and positive")
        if not 0 < self.onecycle_pct_start < 1:
            raise ValueError("OneCycle warm-up fraction must be between zero and one")
        if any(not math.isfinite(value) or value <= 0 for value in
               (self.onecycle_div_factor, self.onecycle_final_div_factor)):
            raise ValueError("OneCycle division factors must be finite and positive")


@dataclass
class DataBundle:
    rows: list[dict]
    audit: dict
    datasets: dict
    loaders: dict
    mean: np.ndarray | None
    scale: np.ndarray | None
    input_dim: int
    raw_root: str
    training_review_sha256: str | None = None


def resolve_device(value: str = "auto") -> torch.device:
    if value == "auto":
        value = "cuda" if torch.cuda.is_available() else "cpu"
    device = torch.device(value)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but this PyTorch installation cannot access it; use --device cpu")
    return device


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.set_num_threads(min(4, os.cpu_count() or 1))


def make_data(config: TrainConfig, normalization: tuple[np.ndarray, np.ndarray] | None = None) -> DataBundle:
    config.validate()
    rows, audit = read_manifest(config.prepared_dir)
    raw_root = config.raw_root or audit["raw_root"]
    if not Path(raw_root).is_dir():
        raise FileNotFoundError(f"Original face image root not found: {raw_root}")
    shared = config.model == "mlp"
    selections = {s: select_rows(rows, s, shared, config.max_per_class) for s in ("train", "val")}
    selections["train"] = apply_training_review(selections["train"], rows, config.training_review)
    selections["test_shared"] = select_rows(rows, "test", True, config.max_per_class)
    if config.model == "cnn":
        selections["test_full"] = select_rows(rows, "test", False, config.max_per_class)
    mean = scale = None
    input_dim = 52
    if shared:
        if file_sha256(config.features_path) != audit["features_sha256"]:
            raise ValueError("Feature archive changed since preparation; prepare the data again")
        archive = load_features(config.features_path, config.feature_mode)
        # Fail before indexing if a stale manifest or another archive is supplied.
        for row in rows:
            index = row["feature_index"]
            if index >= 0 and (index >= len(archive.labels) or archive.labels[index] != row["label"]):
                raise ValueError("Feature labels do not match the manifest")
        mean, scale = normalization or fit_feature_normalization(archive.values, selections["train"])
        input_dim = archive.values.shape[1]
        if mean.shape != (input_dim,) or scale.shape != (input_dim,) or np.any(scale <= 0):
            raise ValueError("Invalid saved feature normalization")
        datasets = {name: FaceFeatures(selected, archive.values, mean, scale) for name, selected in selections.items()}
    else:
        datasets = {name: FaceImages(selected, raw_root, augment=(name == "train" and config.augment))
                    for name, selected in selections.items()}
    generator = torch.Generator().manual_seed(config.seed)
    sampler = balanced_sampler(selections["train"], config.seed) if config.sampling == "balanced" else None
    loaders = {name: DataLoader(dataset, batch_size=config.batch_size,
                               shuffle=(name == "train" and sampler is None),
                               sampler=sampler if name == "train" else None,
                               num_workers=config.workers, worker_init_fn=seed_worker,
                               generator=generator if name == "train" else None,
                               pin_memory=resolve_device(config.device).type == "cuda")
               for name, dataset in datasets.items()}
    review_hash = file_sha256(config.training_review) if config.training_review else None
    return DataBundle(rows, audit, datasets, loaders, mean, scale, input_dim, str(raw_root), review_hash)


def balanced_sampler(training_rows: list[dict], seed: int = 42) -> WeightedRandomSampler:
    """Equal class probability in expectation; keep the epoch length fixed."""
    labels = np.array([r["label"] for r in training_rows])
    counts = np.bincount(labels, minlength=5)
    if np.any(counts == 0):
        raise ValueError("Balanced sampling requires all five training classes")
    sample_weights = torch.tensor(1.0 / counts[labels], dtype=torch.double)
    return WeightedRandomSampler(sample_weights, num_samples=len(training_rows), replacement=True,
                                 generator=torch.Generator().manual_seed(seed))


def class_weight_tensor(training_rows: list[dict], device: torch.device, enabled: bool = True) -> torch.Tensor:
    counts = np.bincount([r["label"] for r in training_rows], minlength=5)
    if np.any(counts == 0):
        raise ValueError("Training data must include all five classes")
    weights = len(training_rows) / (len(CLASSES) * counts) if enabled else np.ones(5)
    return torch.tensor(weights, dtype=torch.float32, device=device)


def make_scheduler(optimizer: torch.optim.Optimizer, config: TrainConfig, steps_per_epoch: int):
    """OneCycle changes LR after optimizer batches; plateau changes it after validation."""
    if config.scheduler == "onecycle":
        return torch.optim.lr_scheduler.OneCycleLR(
            optimizer, max_lr=config.max_learning_rate or config.learning_rate,
            epochs=config.epochs, steps_per_epoch=steps_per_epoch,
            pct_start=config.onecycle_pct_start, anneal_strategy="cos",
            div_factor=config.onecycle_div_factor, final_div_factor=config.onecycle_final_div_factor,
            cycle_momentum=False,  # Keep AdamW beta1 fixed; this experiment changes the LR schedule.
        )
    return torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="max", factor=0.5, patience=3)


def run_epoch(model: nn.Module, loader: DataLoader, criterion: nn.Module,
              device: torch.device, optimizer: torch.optim.Optimizer | None = None,
              batch_scheduler=None, lr_log: list[dict] | None = None, epoch_number: int = 0) -> dict:
    training = optimizer is not None
    if not training and batch_scheduler is not None:
        raise ValueError("A batch scheduler must not step during validation")
    model.train(training)
    losses = 0.0
    count = 0
    targets, predictions = [], []
    with torch.set_grad_enabled(training):
        for batch_index, (inputs, labels) in enumerate(tqdm(loader, desc="Train" if training else "Validate", leave=False), start=1):
            inputs, labels = inputs.to(device), labels.to(device)
            if training:
                optimizer.zero_grad(set_to_none=True)
            logits = model(inputs)
            loss = criterion(logits, labels).mean()
            if not torch.isfinite(loss):
                raise RuntimeError("Non-finite loss; check inputs and learning rate")
            if training:
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), 5.0)
                lr_used = float(optimizer.param_groups[0]["lr"])
                optimizer.step()
                if batch_scheduler is not None:
                    batch_scheduler.step()
                if lr_log is not None:
                    lr_log.append({"step": len(lr_log) + 1, "epoch": epoch_number, "batch": batch_index,
                                   "learning_rate": lr_used, "learning_rate_next": float(optimizer.param_groups[0]["lr"])})
            losses += float(loss.detach()) * len(labels)
            count += len(labels)
            targets.extend(labels.detach().cpu().tolist())
            predictions.extend(logits.detach().argmax(dim=1).cpu().tolist())
    precision, recall, f1, _ = precision_recall_fscore_support(
        targets, predictions, labels=list(range(5)), zero_division=0)
    counts = np.bincount(targets, minlength=5)
    return {"loss": losses / count, "accuracy": float(accuracy_score(targets, predictions)),
            "macro_precision": float(precision.mean()), "macro_recall": float(recall.mean()),
            "macro_f1": float(f1.mean()), "fear_precision": float(precision[1]),
            "fear_recall": float(recall[1]), "fear_f1": float(f1[1]),
            **{f"count_{name}": int(counts[i]) for i, name in enumerate(CLASSES)}}


def checkpoint_payload(model: nn.Module, config: TrainConfig, data: DataBundle,
                       epoch: int, val_macro_f1: float) -> dict:
    return {
        "schema_version": 1, "model": config.model, "input_dim": data.input_dim, "classes": CLASSES,
        "state_dict": {name: value.detach().cpu() for name, value in model.state_dict().items()},
        "config": asdict(config), "epoch": epoch, "val_macro_f1": val_macro_f1,
        "manifest_sha256": data.audit["manifest_sha256"], "features_sha256": data.audit["features_sha256"],
        "feature_mean": None if data.mean is None else torch.from_numpy(data.mean.copy()),
        "feature_scale": None if data.scale is None else torch.from_numpy(data.scale.copy()),
        "image_preprocessing": {"grayscale": True, "size": [48, 48], "mean": 0.5, "std": 0.5},
        "torch_version": str(torch.__version__), "smoke_run": config.max_per_class is not None,
        "training_review_sha256": data.training_review_sha256,
        "cnn_variant": config.cnn_variant,
        "cnn_channels": list(model.channels) if config.model == "cnn" else None,
    }


def load_checkpoint(path: str | Path, device: str | torch.device = "cpu") -> tuple[nn.Module, dict]:
    payload = torch.load(path, map_location="cpu", weights_only=True)
    if payload.get("schema_version") != 1 or payload.get("classes") != CLASSES:
        raise ValueError("Unsupported checkpoint schema or class order")
    variant = payload.get("cnn_variant", payload.get("config", {}).get("cnn_variant", "small"))
    if variant != payload.get("config", {}).get("cnn_variant", variant):
        raise ValueError("Checkpoint CNN variant and configuration disagree")
    if payload["model"] == "cnn" and payload.get("cnn_channels") is not None:
        if tuple(payload["cnn_channels"]) != CNN_CHANNELS.get(variant):
            raise ValueError("Checkpoint CNN channel metadata does not match its variant")
    model = build_model(payload["model"], payload["input_dim"], cnn_variant=variant)
    model.load_state_dict(payload["state_dict"])
    model.to(device).eval()
    return model, payload


def train_model(config: TrainConfig, data: DataBundle | None = None,
                model: nn.Module | None = None, evaluate: bool = True) -> dict:
    """Select a checkpoint using validation macro-F1; inspect test data only afterwards."""
    config.validate()
    output_dir = Path(config.output_dir)
    if (output_dir / "best.pt").exists() or (output_dir / "history.csv").exists():
        raise FileExistsError(f"Run already exists: {output_dir}. Choose another output directory to preserve it.")
    seed_everything(config.seed)
    device = resolve_device(config.device)
    data = data or make_data(config)
    model = (model or build_model(config.model, data.input_dim, cnn_variant=config.cnn_variant)).to(device)
    if config.model == "cnn" and getattr(model, "channels", None) != CNN_CHANNELS[config.cnn_variant]:
        raise ValueError("Supplied CNN channels do not match the configured variant")
    # Align stochastic training whether a notebook supplied a prebuilt model or the CLI built it here.
    seed_everything(config.seed)
    weights = class_weight_tensor(data.datasets["train"].rows, device, config.class_weights)
    # Mean of per-sample weighted losses: train and val use the same training-derived weights.
    criterion = (FocalLoss(config.focal_gamma, weights) if config.loss == "focal"
                 else nn.CrossEntropyLoss(weight=weights, reduction="none"))
    loss_name = (f"Focal loss (gamma={config.focal_gamma:g})" if config.loss == "focal" else
                 "Weighted cross-entropy" if config.class_weights else "Cross-entropy")
    optimizer = torch.optim.AdamW(model.parameters(), lr=config.learning_rate, weight_decay=config.weight_decay)
    scheduler = make_scheduler(optimizer, config, len(data.loaders["train"]))
    lr_log = [] if config.scheduler == "onecycle" else None
    output_dir.mkdir(parents=True, exist_ok=True)
    write_json(output_dir / "config.json", asdict(config))
    write_json(output_dir / "environment.json", {
        "torch": str(torch.__version__), "numpy": np.__version__, "device": str(device),
        "device_name": torch.cuda.get_device_name(device) if device.type == "cuda" else "CPU",
        "seed": config.seed, "manifest_sha256": data.audit["manifest_sha256"],
        "features_sha256": data.audit["features_sha256"],
        "train_samples": len(data.datasets["train"]), "val_samples": len(data.datasets["val"]),
        "class_weights": weights.detach().cpu().tolist(),
        "sampling": config.sampling, "loss": config.loss, "focal_gamma": config.focal_gamma,
        "training_review_sha256": data.training_review_sha256,
        "unique_training_class_counts": np.bincount([r["label"] for r in data.datasets["train"].rows], minlength=5).tolist(),
        "scheduler": config.scheduler, "early_stopping": config.early_stopping,
        "planned_optimizer_steps": config.epochs * len(data.loaders["train"]),
        "onecycle_cycle_momentum": False if config.scheduler == "onecycle" else None,
        "cnn_variant": config.cnn_variant,
        "cnn_channels": list(model.channels) if config.model == "cnn" else None,
        "parameters": sum(parameter.numel() for parameter in model.parameters()),
        "reproducibility": "Seeds and deterministic cuDNN are set; exact results can vary across hardware/library versions.",
    })
    (output_dir / "architecture.txt").write_text(str(model) + "\n", encoding="utf-8")
    history = []
    best_score, best_epoch, stale = -1.0, 0, 0
    started = time.perf_counter()
    for epoch in range(1, config.epochs + 1):
        epoch_started = time.perf_counter()
        starting_lr = float(optimizer.param_groups[0]["lr"])
        train = run_epoch(model, data.loaders["train"], criterion, device, optimizer,
                          batch_scheduler=scheduler if config.scheduler == "onecycle" else None,
                          lr_log=lr_log, epoch_number=epoch)
        val = run_epoch(model, data.loaders["val"], criterion, device)
        row = {"epoch": epoch, **{f"train_{k}": v for k, v in train.items()},
               **{f"val_{k}": v for k, v in val.items()}, "learning_rate": optimizer.param_groups[0]["lr"],
               "learning_rate_start": starting_lr, "learning_rate_end": float(optimizer.param_groups[0]["lr"]),
               "seconds": time.perf_counter() - epoch_started}
        history.append(row)
        if val["macro_f1"] > best_score + config.min_delta:
            best_score, best_epoch, stale = val["macro_f1"], epoch, 0
            payload = checkpoint_payload(model, config, data, epoch, best_score)
            payload["optimizer_steps"] = epoch * len(data.loaders["train"])
            payload["scheduler_state"] = scheduler.state_dict()
            torch.save(payload, output_dir / "best.pt")
        else:
            stale += 1
        if config.scheduler == "plateau":
            scheduler.step(val["macro_f1"])
        write_csv(output_dir / "history.csv", history, list(history[0]))
        if lr_log:
            write_csv(output_dir / "lr_schedule.csv", lr_log, list(lr_log[0]))
        plot_history(history, output_dir, loss_name=loss_name)
        print(f"Epoch {epoch:02d}: train loss={train['loss']:.4f}, val loss={val['loss']:.4f}, "
              f"val accuracy={val['accuracy']:.3f}, val macro-F1={val['macro_f1']:.3f}", flush=True)
        if config.early_stopping and stale >= config.patience:
            print(f"Early stopping; best validation macro-F1 at epoch {best_epoch}.", flush=True)
            break
    summary = {"best_epoch": best_epoch, "best_val_macro_f1": best_score,
               "epochs_completed": len(history), "training_seconds": time.perf_counter() - started,
               "smoke_run": config.max_per_class is not None, "scheduler": config.scheduler,
               "early_stopping": config.early_stopping,
               "optimizer_steps": len(history) * len(data.loaders["train"]),
               "scheduler_steps": scheduler.last_epoch,
               "planned_optimizer_steps": config.epochs * len(data.loaders["train"])}
    if lr_log:
        plot_learning_rate(lr_log, output_dir)
    write_json(output_dir / "training_summary.json", summary)
    from .evaluation import validate_run
    summary["validation"] = validate_run(output_dir, device=str(device), data=data)
    if evaluate:
        from .evaluation import evaluate_run
        summary["evaluation"] = evaluate_run(output_dir, data=data, device=str(device))
    return summary
