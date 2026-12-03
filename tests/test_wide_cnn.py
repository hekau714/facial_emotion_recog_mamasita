"""Wide-CNN gradients, exact architecture restoration and legacy compatibility."""

from pathlib import Path

import pytest
import torch
from torch import nn

from test_workflow import tiny_project, config_for
from facial_emotion_recog_mamasita.models import CNN_CHANNELS, EmotionCNN, build_model
from facial_emotion_recog_mamasita.training import (
    TrainConfig, checkpoint_payload, load_checkpoint, make_data, train_model,
)


def test_wide_model_has_four_stages_and_finite_gradients():
    model = build_model("cnn", cnn_variant="wide")
    convolutions = [layer for layer in model.features if isinstance(layer, nn.Conv2d)]
    assert [layer.out_channels for layer in convolutions] == [64, 64, 128, 128, 256, 256, 512, 512]
    assert sum(isinstance(layer, nn.MaxPool2d) for layer in model.features) == 4
    assert model.classifier[2].in_features == 512 * 3 * 3
    logits = model(torch.randn(2, 1, 48, 48))
    assert logits.shape == (2, 5)
    nn.functional.cross_entropy(logits, torch.tensor([1, 4])).backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters())
    assert sum(p.numel() for p in model.parameters()) == 5276741


def test_wide_checkpoint_restores_architecture_and_exact_logits(tiny_project):
    config = config_for(tiny_project, model="cnn", cnn_variant="wide")
    data = make_data(config)
    model = build_model("cnn", cnn_variant="wide").eval()
    payload = checkpoint_payload(model, config, data, epoch=1, val_macro_f1=0.2)
    path = tiny_project["prepared"] / "wide.pt"
    torch.save(payload, path)
    restored, saved = load_checkpoint(path)
    assert saved["cnn_variant"] == "wide" and saved["cnn_channels"] == [64, 128, 256, 512]
    assert restored.channels == CNN_CHANNELS["wide"]
    inputs = torch.randn(2, 1, 48, 48)
    with torch.inference_mode():
        torch.testing.assert_close(restored(inputs), model(inputs), rtol=0, atol=0)


def test_legacy_small_checkpoint_loads_without_new_architecture_metadata(tiny_project):
    config = config_for(tiny_project, model="cnn")
    data = make_data(config)
    model = EmotionCNN().eval()
    payload = checkpoint_payload(model, config, data, epoch=1, val_macro_f1=0.2)
    payload.pop("cnn_variant")
    payload.pop("cnn_channels")
    payload["config"].pop("cnn_variant")
    path = tiny_project["prepared"] / "legacy.pt"
    torch.save(payload, path)
    restored, _ = load_checkpoint(path)
    assert restored.channels == (32, 64, 128)
    inputs = torch.randn(2, 1, 48, 48)
    with torch.inference_mode():
        torch.testing.assert_close(restored(inputs), model(inputs), rtol=0, atol=0)


def test_wrong_supplied_architecture_is_rejected_before_training(tiny_project):
    config = config_for(tiny_project, model="cnn", cnn_variant="wide")
    with pytest.raises(ValueError, match="channels do not match"):
        train_model(config, model=EmotionCNN(), evaluate=False)
    assert not (Path(config.output_dir) / "best.pt").exists()


def test_mlp_does_not_accept_a_wide_cnn_flag():
    with pytest.raises(ValueError, match="only applies to CNN"):
        TrainConfig(model="mlp", cnn_variant="wide").validate()
