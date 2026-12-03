"""Strategy selection is frozen from validation, independent of test rankings."""

import json
from pathlib import Path

import pytest

from facial_emotion_recog_mamasita import experiments
from facial_emotion_recog_mamasita.data import write_json


def test_selection_uses_validation_and_cannot_be_changed_after_freezing(tmp_path, monkeypatch):
    monkeypatch.setattr(experiments, "STUDY_DIR", tmp_path)
    plan = {"selection_rule": "Maximum validation macro-F1", "baselines": {}, "runs": [],
            "manifest_sha256": "fixed-manifest", "features_sha256": "fixed-features"}
    for name, kind, val_f1, test_f1 in (("cnn_a", "cnn", 0.7, 0.4),
                                        ("cnn_b", "cnn", 0.6, 0.99),
                                        ("mlp_a", "mlp", 0.5, 0.5)):
        folder = tmp_path / name
        folder.mkdir()
        (folder / "best.pt").write_bytes(name.encode())
        write_json(folder / "metrics_val.json", {"macro_f1": val_f1})
        write_json(folder / "metrics_test_shared.json", {"macro_f1": test_f1})
        plan["runs"].append({"name": name, "config": {"model": kind, "output_dir": str(folder)}})
    selection = experiments.freeze_selection(plan)
    assert selection["selected"]["cnn"]["name"] == "cnn_a"
    assert not selection["test_results_used_for_selection"]
    assert (tmp_path / "selection.json").exists()
    write_json(tmp_path / "cnn_b/metrics_val.json", {"macro_f1": 0.9})
    with pytest.raises(ValueError, match="Refusing to change"):
        experiments.freeze_selection(plan)


def test_old_balancing_plans_keep_working_when_scheduler_defaults_are_added(tmp_path, monkeypatch):
    monkeypatch.setattr(experiments, "STUDY_DIR", tmp_path)
    monkeypatch.setattr(experiments, "read_manifest", lambda: ([], {
        "manifest_sha256": "fixed-manifest", "features_sha256": "fixed-features"}))
    monkeypatch.setattr(experiments, "file_sha256", lambda path: "fixed-checksum")
    original = experiments.prepare_plan()
    new_fields = ("scheduler", "early_stopping", "max_learning_rate", "onecycle_pct_start",
                  "onecycle_div_factor", "onecycle_final_div_factor", "cnn_variant")
    for entry in original["runs"]:
        for key in new_fields:
            entry["config"].pop(key)
    plan_path = tmp_path / "plan.json"
    write_json(plan_path, original)
    recorded_bytes = plan_path.read_bytes()
    assert experiments.prepare_plan() == original
    assert plan_path.read_bytes() == recorded_bytes
    original["runs"][0]["config"]["epochs"] += 1
    write_json(plan_path, original)
    with pytest.raises(ValueError, match="plan differs"):
        experiments.prepare_plan()
