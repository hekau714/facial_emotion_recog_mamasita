"""OneCycle steps per optimizer update and is independent of validation batches."""

import csv
from pathlib import Path

import pytest
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from test_workflow import tiny_project, config_for
from facial_emotion_recog_mamasita import training
from facial_emotion_recog_mamasita.training import TrainConfig, make_scheduler, run_epoch, train_model, load_checkpoint


def test_onecycle_steps_after_each_optimizer_batch_and_never_during_validation():
    torch.manual_seed(17)
    inputs = torch.randn(20, 3)
    labels = torch.arange(20) % 5
    loader = DataLoader(TensorDataset(inputs, labels), batch_size=4)
    model = nn.Linear(3, 5)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
    config = TrainConfig(epochs=2, scheduler="onecycle", max_learning_rate=2e-3)
    scheduler = make_scheduler(optimizer, config, len(loader))
    initial_rate = optimizer.param_groups[0]["lr"]
    trace = []
    criterion = nn.CrossEntropyLoss(reduction="none")
    run_epoch(model, loader, criterion, torch.device("cpu"), optimizer,
              batch_scheduler=scheduler, lr_log=trace, epoch_number=1)
    assert scheduler.last_epoch == len(loader)
    assert len(trace) == len(loader)
    assert trace[0]["learning_rate"] == pytest.approx(initial_rate)
    assert trace[1]["learning_rate"] == pytest.approx(trace[0]["learning_rate_next"])
    assert optimizer.state[model.weight]["step"].item() == len(loader)
    assert optimizer.param_groups[0]["betas"][0] == 0.9
    before = scheduler.state_dict()
    run_epoch(model, loader, criterion, torch.device("cpu"))
    assert scheduler.state_dict() == before
    with pytest.raises(ValueError, match="validation"):
        run_epoch(model, loader, criterion, torch.device("cpu"), batch_scheduler=scheduler)


def test_disabled_early_stopping_completes_the_cycle_on_a_validation_plateau(tiny_project, monkeypatch):
    original_run_epoch = training.run_epoch

    def controlled_validation(*args, **kwargs):
        metrics = original_run_epoch(*args, **kwargs)
        optimizer = kwargs.get("optimizer", args[4] if len(args) > 4 else None)
        if optimizer is None:
            metrics["macro_f1"] = 0.5
        return metrics

    monkeypatch.setattr(training, "run_epoch", controlled_validation)
    config = config_for(tiny_project)
    config.epochs = 3
    config.patience = 1
    config.scheduler = "onecycle"
    config.max_learning_rate = 2e-3
    config.early_stopping = False
    result = train_model(config, evaluate=False)
    folder = Path(config.output_dir)
    with (folder / "lr_schedule.csv").open(newline="") as stream:
        trace = list(csv.DictReader(stream))
    assert result["epochs_completed"] == 3
    assert result["best_epoch"] == 1
    assert result["scheduler_steps"] == result["optimizer_steps"] == result["planned_optimizer_steps"] == len(trace)
    assert (folder / "learning_rate.png").is_file()
    _, payload = load_checkpoint(folder / "best.pt")
    assert payload["scheduler_state"]["last_epoch"] == payload["optimizer_steps"]
    assert not (folder / "metrics_test_shared.json").exists()


@pytest.mark.parametrize("kwargs", [
    {"scheduler": "bad"}, {"max_learning_rate": -1}, {"max_learning_rate": float("inf")},
    {"onecycle_pct_start": 0}, {"onecycle_div_factor": 0},
])
def test_invalid_schedule_settings_are_rejected(kwargs):
    with pytest.raises(ValueError):
        TrainConfig(**kwargs).validate()
