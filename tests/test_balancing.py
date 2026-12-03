"""Behavioral checks for sampling, focal gradients, review isolation and validation."""

import csv
from pathlib import Path

import numpy as np
import pytest
import torch
from torch.utils.data import SequentialSampler, WeightedRandomSampler

from test_workflow import tiny_project, config_for
from facial_emotion_recog_mamasita.data import apply_training_review, read_manifest, write_csv
from facial_emotion_recog_mamasita.losses import FocalLoss
from facial_emotion_recog_mamasita.training import TrainConfig, balanced_sampler, make_data, train_model


def test_balanced_sampler_has_equal_class_probability_and_repeatable_draws():
    labels = [0] * 50 + [1] * 10 + [2] * 25 + [3] * 5 + [4] * 10
    rows = [{"label": label} for label in labels]
    sampler = balanced_sampler(rows, seed=17)
    weights = sampler.weights.numpy()
    probabilities = weights / weights.sum()
    for label in range(5):
        assert np.isclose(probabilities[np.array(labels) == label].sum(), 0.2)
    first = list(sampler)
    assert len(first) == len(rows)
    assert first == list(balanced_sampler(rows, seed=17))
    assert first != list(balanced_sampler(rows, seed=18))


def test_balancing_is_training_only_and_does_not_change_scaler(tiny_project):
    balanced = config_for(tiny_project, sampling="balanced", class_weights=False)
    ordinary = config_for(tiny_project, class_weights=False)
    first, second = make_data(balanced), make_data(ordinary)
    assert isinstance(first.loaders["train"].sampler, WeightedRandomSampler)
    assert isinstance(first.loaders["val"].sampler, SequentialSampler)
    assert isinstance(first.loaders["test_shared"].sampler, SequentialSampler)
    np.testing.assert_array_equal(first.mean, second.mean)
    np.testing.assert_array_equal(first.scale, second.scale)
    assert first.datasets["test_shared"].rows == second.datasets["test_shared"].rows


def test_full_class_weights_and_balanced_sampling_are_not_combined():
    with pytest.raises(ValueError, match="double compensation"):
        TrainConfig(sampling="balanced", class_weights=True).validate()


def test_focal_gamma_zero_equals_weighted_cross_entropy():
    scores = torch.tensor([[1.0, 3.0, -2.0], [-3.0, 0.0, 1.0]], requires_grad=True)
    labels = torch.tensor([1, 0])
    weights = torch.tensor([0.5, 1.5, 2.0])
    actual = FocalLoss(gamma=0, weight=weights)(scores, labels)
    expected = torch.nn.functional.cross_entropy(scores, labels, weight=weights, reduction="none")
    torch.testing.assert_close(actual, expected)
    actual.mean().backward()
    assert torch.isfinite(scores.grad).all()


def test_focal_downweights_easy_examples_and_handles_extreme_logits():
    scores = torch.tensor([[5.0, 0.0], [0.0, 5.0], [-1000.0, 1000.0]], requires_grad=True)
    labels = torch.tensor([0, 0, 0])
    ce = torch.nn.functional.cross_entropy(scores, labels, reduction="none")
    focal = FocalLoss(2)(scores, labels)
    assert focal[0] / ce[0] < focal[1] / ce[1]
    assert torch.isfinite(focal).all()
    focal.mean().backward()
    assert torch.isfinite(scores.grad).all()
    with pytest.raises(ValueError):
        FocalLoss(float("nan"))


def test_review_only_changes_training_copies(tiny_project):
    rows, _ = read_manifest(tiny_project["prepared"])
    training = [r for r in rows if r["split"] == "train"]
    first = next(r for r in training if r["feature_index"] >= 0)
    new_class = "fear" if first["class_name"] == "happy" else "happy"
    review = tiny_project["prepared"] / "review.csv"
    write_csv(review, [{"sample_id": first["sample_id"], "original_class": first["class_name"],
                       "action": "relabel", "new_class": new_class}],
              ["sample_id", "original_class", "action", "new_class"])
    config = config_for(tiny_project, training_review=str(review))
    data = make_data(config)
    changed = next(r for r in data.datasets["train"].rows if r["sample_id"] == first["sample_id"])
    assert changed["class_name"] == new_class
    assert read_manifest(tiny_project["prepared"])[0] == rows
    assert first["class_name"] != new_class
    assert data.datasets["val"].rows == [r for r in rows if r["split"] == "val" and r["feature_index"] >= 0]
    test_row = next(r for r in rows if r["split"] == "test")
    write_csv(review, [{"sample_id": test_row["sample_id"], "original_class": test_row["class_name"],
                       "action": "exclude", "new_class": ""}],
              ["sample_id", "original_class", "action", "new_class"])
    with pytest.raises(ValueError, match="known training"):
        apply_training_review(training, rows, review)


def test_validation_only_training_saves_no_test_predictions(tiny_project):
    config = config_for(tiny_project, sampling="balanced", class_weights=False, loss="focal")
    result = train_model(config, evaluate=False)
    folder = Path(config.output_dir)
    assert result["validation"]["split"] == "val"
    assert (folder / "predictions_val.npz").exists()
    assert not (folder / "predictions_test_shared.npz").exists()
    assert not (folder / "metrics_test_shared.json").exists()
    rows, _ = read_manifest(tiny_project["prepared"])
    test_ids = {r["sample_id"] for r in rows if r["split"] == "test"}
    with np.load(folder / "predictions_val.npz") as predictions:
        assert not test_ids.intersection(predictions["sample_ids"].tolist())
    with (folder / "history.csv").open(newline="") as stream:
        history = list(csv.DictReader(stream))
    assert "val_fear_recall" in history[0]
