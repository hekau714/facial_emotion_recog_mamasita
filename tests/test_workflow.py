"""Checks for leakage, archive alignment, checkpoint integrity and real gradients."""

import json
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
import torch
from PIL import Image

from facial_emotion_recog_mamasita.data import (
    CLASSES, canonical_class, feature_path_key, load_features, prepare_data, read_manifest,
)
from facial_emotion_recog_mamasita.datasets import fit_feature_normalization, image_tensor
from facial_emotion_recog_mamasita.evaluation import classification_metrics, compare_runs
from facial_emotion_recog_mamasita.models import EmotionCNN, EmotionMLP
from facial_emotion_recog_mamasita.training import (
    TrainConfig, load_checkpoint, make_data, seed_everything, train_model,
)


@pytest.fixture
def tiny_project(tmp_path):
    rng = np.random.default_rng(9)
    raw = tmp_path / "raw"
    # Archive order intentionally differs from the canonical output order.
    source_classes = ["Happy", "Suprise", "Fear", "Angry", "Sad"]
    labels, paths = [], []
    for label, name in enumerate(source_classes):
        folder = raw / name
        folder.mkdir(parents=True)
        for index in range(20):
            pixels = rng.integers(0, 256, (48, 48), dtype=np.uint8)
            Image.fromarray(pixels).save(folder / f"{index}.png")
            if index < 18:
                labels.append(label)
                paths.append(f"C:\\teammate\\upscaled_borderized\\{name}\\{index}.png")
        # Same decoded pixels with a different file encoding must not cross splits.
        with Image.open(folder / "0.png") as image:
            image.save(folder / "duplicate.png", compress_level=0)
        (folder / "irrelevant.jpg").write_bytes(b"not a training crop")
    conflict = rng.integers(0, 256, (48, 48), dtype=np.uint8)
    Image.fromarray(conflict).save(raw / "Angry" / "conflict.png")
    Image.fromarray(conflict).save(raw / "Happy" / "conflict.png")
    feature_path = tmp_path / "features.npz"
    values = rng.normal(size=(len(labels), 52)).astype(np.float32)
    np.savez_compressed(feature_path, blendshapes=values,
                        landmarks=np.zeros((len(labels), 478, 3), dtype=np.float32),
                        y=np.array(labels), paths=np.array(paths), classes=np.array(source_classes))
    prepared = tmp_path / "prepared"
    audit = prepare_data(raw, feature_path, prepared)
    return {"raw": raw, "features": feature_path, "prepared": prepared, "audit": audit}


def config_for(project, model="mlp", **kwargs):
    return TrainConfig(model=model, prepared_dir=str(project["prepared"]),
                       features_path=str(project["features"]), output_dir=str(project["prepared"].parent / model),
                       epochs=1, batch_size=16, device="cpu", **kwargs)


def test_pixel_deduplication_and_split_integrity(tiny_project):
    rows, audit = read_manifest(tiny_project["prepared"])
    assert len(rows) == 100
    assert audit["duplicate_copies_removed"] == 5
    assert audit["conflicting_pixel_groups"] == 1
    assert audit["excluded_reasons"]["conflicting_labels"] == 2
    assert audit["unmatched_feature_rows"] == 0
    assert len({r["sample_id"] for r in rows}) == len(rows)
    assert all("conflict" not in r["relative_path"] for r in rows)
    for split in ("train", "val", "test"):
        assert {r["class_name"] for r in rows if r["split"] == split} == set(CLASSES)
    archive = load_features(tiny_project["features"])
    for row in rows:
        if row["feature_index"] >= 0:
            assert archive.labels[row["feature_index"]] == row["label"]


def test_split_is_reproducible_and_detects_edits(tiny_project):
    rows, audit = read_manifest(tiny_project["prepared"])
    other = tiny_project["prepared"].parent / "prepared_again"
    prepare_data(tiny_project["raw"], tiny_project["features"], other)
    assert read_manifest(other)[0] == rows
    manifest = tiny_project["prepared"] / "manifest.csv"
    manifest.write_text(manifest.read_text() + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="Manifest was changed"):
        read_manifest(tiny_project["prepared"])


def test_normalization_uses_only_training_rows():
    values = np.array([[1, 2], [3, 2], [1_000_000, -1_000_000]], dtype=np.float32)
    training = [{"feature_index": 0}, {"feature_index": 1}]
    mean, scale = fit_feature_normalization(values, training)
    np.testing.assert_allclose(mean, [2, 2])
    np.testing.assert_allclose(scale, [1, 1])
    values[2] *= 10
    np.testing.assert_array_equal(fit_feature_normalization(values, training)[0], mean)


def test_windows_paths_and_misspelled_class():
    assert feature_path_key("D:\\other\\Suprise\\abc.png") == ("surprised", "abc.png")
    assert feature_path_key("datasets/upscaled_borderized/Suprise/abc.png") == ("surprised", "abc.png")
    assert canonical_class("Happy") == "happy"
    with pytest.raises(ValueError):
        canonical_class("neutral")


@pytest.mark.parametrize("model,inputs", [
    (EmotionCNN, lambda: torch.randn(3, 1, 48, 48)),
    (EmotionMLP, lambda: torch.randn(3, 52)),
])
def test_models_backpropagate_finite_gradients(model, inputs):
    network = model()
    scores = network(inputs())
    assert scores.shape == (3, 5)
    torch.nn.functional.cross_entropy(scores, torch.tensor([0, 2, 4])).backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in network.parameters())


def test_perfect_predictions_have_perfect_metrics():
    labels = np.arange(5)
    probabilities = np.eye(5) * 0.96 + 0.04 / 5
    metrics, report = classification_metrics(labels, probabilities)
    assert metrics["accuracy"] == metrics["macro_f1"] == metrics["balanced_accuracy"] == 1
    assert metrics["macro_roc_auc_ovr"] == 1
    assert report["surprised"]["recall"] == 1
    with pytest.raises(ValueError, match="summing to one"):
        classification_metrics(labels, np.ones((5, 5)))


def test_cnn_preprocessing_matches_inference_range():
    dark = image_tensor(Image.fromarray(np.zeros((48, 48), dtype=np.uint8)))
    bright = image_tensor(Image.fromarray(np.full((48, 48), 255, dtype=np.uint8)))
    assert dark.shape == (1, 48, 48)
    assert torch.all(dark == -1)
    assert torch.all(bright == 1)


def test_saved_mlp_restores_training_normalization_and_logits(tiny_project):
    config = config_for(tiny_project)
    seed_everything(config.seed)
    data = make_data(config)
    result = train_model(config, data=data, evaluate=False)
    assert result["best_epoch"] == 1
    restored, checkpoint = load_checkpoint(Path(config.output_dir) / "best.pt")
    np.testing.assert_array_equal(checkpoint["feature_mean"].numpy(), data.mean)
    rebuilt = make_data(config, normalization=(checkpoint["feature_mean"].numpy(), checkpoint["feature_scale"].numpy()))
    np.testing.assert_array_equal(rebuilt.datasets["test_shared"].inputs, data.datasets["test_shared"].inputs)
    original_output = restored(data.datasets["test_shared"].inputs).detach()
    second, _ = load_checkpoint(Path(config.output_dir) / "best.pt")
    torch.testing.assert_close(second(rebuilt.datasets["test_shared"].inputs), original_output)
    with pytest.raises(FileExistsError):
        train_model(config, evaluate=False)


def test_script_and_notebook_model_construction_are_equivalent(tiny_project):
    config = config_for(tiny_project)
    train_model(config, evaluate=False)
    _, script_checkpoint = load_checkpoint(Path(config.output_dir) / "best.pt")
    notebook_config = replace(config, output_dir=config.output_dir + "_notebook")
    seed_everything(notebook_config.seed)
    notebook_data = make_data(notebook_config)
    notebook_model = EmotionMLP(input_dim=notebook_data.input_dim)
    train_model(notebook_config, data=notebook_data, model=notebook_model, evaluate=False)
    _, notebook_checkpoint = load_checkpoint(Path(notebook_config.output_dir) / "best.pt")
    for name, value in script_checkpoint["state_dict"].items():
        torch.testing.assert_close(value, notebook_checkpoint["state_dict"][name], rtol=0, atol=0)


def test_changed_features_are_rejected(tiny_project):
    config = config_for(tiny_project)
    with tiny_project["features"].open("ab") as stream:
        stream.write(b"changed")
    with pytest.raises(ValueError, match="Feature archive changed"):
        make_data(config)


def test_comparison_rejects_different_test_faces(tmp_path):
    for kind, sample_id in (("cnn", "a"), ("mlp", "b")):
        folder = tmp_path / kind
        folder.mkdir()
        metrics = {"model": kind, "manifest_sha256": "same", "features_sha256": "same",
                   "classes": CLASSES, "smoke_run": False}
        (folder / "metrics_test_shared.json").write_text(json.dumps(metrics))
        (folder / "classification_report_test_shared.json").write_text("{}")
        np.savez(folder / "predictions_test_shared.npz", sample_ids=np.array([sample_id]),
                 y_true=np.array([0]), probabilities=np.array([[1, 0, 0, 0, 0]]))
    with pytest.raises(ValueError, match="exactly the same"):
        compare_runs(tmp_path / "cnn", tmp_path / "mlp", tmp_path / "comparison")
