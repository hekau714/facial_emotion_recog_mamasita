"""Fixed balancing study: train first, freeze validation selection, then test."""

from __future__ import annotations

import json
import os
import subprocess
import sys
import threading
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path

from .data import file_sha256, read_manifest, write_json
from .training import TrainConfig

ROOT = Path(__file__).resolve().parents[2]
STUDY_DIR = Path("results/balancing")


def experiment_configs() -> list[tuple[str, TrainConfig]]:
    configurations = []
    variants = [
        ("cnn_balanced_ce", "cnn", "cross_entropy", True, False),
        ("cnn_balanced_ce_noaug", "cnn", "cross_entropy", False, False),
        ("cnn_balanced_focal", "cnn", "focal", True, False),
        ("cnn_balanced_ce_reviewed", "cnn", "cross_entropy", True, True),
        ("mlp_balanced_ce", "mlp", "cross_entropy", False, False),
        ("mlp_balanced_focal", "mlp", "focal", False, False),
        ("mlp_balanced_ce_reviewed", "mlp", "cross_entropy", False, True),
    ]
    for name, model, loss, augment, reviewed in variants:
        configurations.append((name, TrainConfig(
            model=model, output_dir=str(STUDY_DIR / name), device="cuda", epochs=40,
            patience=8, seed=42, batch_size=128, sampling="balanced", class_weights=False,
            augment=augment, loss=loss, focal_gamma=2.0,
            training_review=str(STUDY_DIR / "label_review/decisions.csv") if reviewed else None,
        )))
    return configurations


def prepare_plan() -> dict:
    _, audit = read_manifest()
    plan = {
        "schema_version": 1, "selection_rule": "Highest validation macro-F1 within each model family, including the original baseline.",
        "test_policy": "No new test evaluation until all runs finish and selection.json freezes checkpoint choices.",
        "manifest_sha256": audit["manifest_sha256"], "features_sha256": audit["features_sha256"],
        "training_review_sha256": file_sha256(STUDY_DIR / "label_review/decisions.csv"),
        "baselines": {kind: {"run_dir": f"results/{kind}", "checkpoint_sha256": file_sha256(f"results/{kind}/best.pt")}
                      for kind in ("cnn", "mlp")},
        "runs": [{"name": name, "config": asdict(config)} for name, config in experiment_configs()],
    }
    path = STUDY_DIR / "plan.json"
    if path.exists():
        recorded = json.loads(path.read_text())
        normalized = json.loads(json.dumps(recorded))
        for entry in normalized["runs"]:
            entry["config"] = asdict(TrainConfig(**entry["config"]))
        if normalized != plan:
            raise ValueError("An existing balancing plan differs; do not silently change the study")
        return recorded
    write_json(path, plan)
    return plan


def train_suite() -> dict:
    """Use one process per run, with one CNN lane and one small MLP lane."""
    os.chdir(ROOT)
    plan = prepare_plan()
    lock = threading.Lock()
    status = {"phase": "training", "runs": {r["name"]: "queued" for r in plan["runs"]}}

    def update(name, state):
        with lock:
            status["runs"][name] = state
            write_json(STUDY_DIR / "status.json", status)

    def lane(kind):
        for entry in plan["runs"]:
            config = entry["config"]
            if config["model"] != kind:
                continue
            name = entry["name"]
            run_dir = Path(config["output_dir"])
            if (run_dir / "training_summary.json").exists() and (run_dir / "metrics_val.json").exists():
                update(name, "trained")
                continue
            run_dir.mkdir(parents=True, exist_ok=True)
            relevant = ["training.py", "datasets.py", "data.py", "models.py", "losses.py"]
            snapshot = {filename: file_sha256(ROOT / "src/facial_emotion_recog_mamasita" / filename)
                        for filename in relevant}
            write_json(run_dir / "source_snapshot.json", snapshot)
            command = [sys.executable, "-u", "-m", "facial_emotion_recog_mamasita", "train", kind,
                       "--sampling", "balanced", "--no-class-weights", "--loss", config["loss"],
                       "--focal-gamma", str(config["focal_gamma"]), "--epochs", str(config["epochs"]),
                       "--batch-size", str(config["batch_size"]), "--patience", str(config["patience"]),
                       "--device", config["device"], "--seed", str(config["seed"]),
                       "--output", str(run_dir), "--validation-only"]
            if not config["augment"]:
                command.append("--no-augment")
            if config["training_review"]:
                command.extend(["--training-review", config["training_review"]])
            update(name, "running")
            environment = dict(os.environ, TQDM_DISABLE="1", PYTHONUNBUFFERED="1")
            with (run_dir / "train.log").open("w", encoding="utf-8") as log:
                result = subprocess.run(command, stdout=log, stderr=subprocess.STDOUT, cwd=ROOT, env=environment)
            if result.returncode:
                update(name, "failed")
                raise RuntimeError(f"Run {name} failed; inspect {run_dir / 'train.log'}")
            if any(run_dir.glob("metrics_test*.json")):
                raise RuntimeError("A training-only run unexpectedly evaluated test data")
            update(name, "trained")
            print(f"Completed {name}", flush=True)

    with ThreadPoolExecutor(max_workers=2) as executor:
        futures = [executor.submit(lane, kind) for kind in ("cnn", "mlp")]
        for future in futures:
            future.result()
    status["phase"] = "trained_validation_only"
    write_json(STUDY_DIR / "status.json", status)
    return plan


def freeze_selection(plan: dict) -> dict:
    from .evaluation import validate_run
    rows = []
    for kind, baseline in plan["baselines"].items():
        directory = STUDY_DIR / f"baseline_{kind}"
        metrics = validate_run(baseline["run_dir"], output_dir=directory, device="cuda")
        rows.append({"name": f"baseline_{kind}", "model": kind, "run_dir": baseline["run_dir"],
                     "validation": metrics, "checkpoint_sha256": baseline["checkpoint_sha256"]})
    for entry in plan["runs"]:
        run_dir = Path(entry["config"]["output_dir"])
        metrics = json.loads((run_dir / "metrics_val.json").read_text())
        rows.append({"name": entry["name"], "model": entry["config"]["model"], "run_dir": str(run_dir),
                     "validation": metrics, "checkpoint_sha256": file_sha256(run_dir / "best.pt")})
    selected = {kind: max((row for row in rows if row["model"] == kind), key=lambda r: r["validation"]["macro_f1"])
                for kind in ("cnn", "mlp")}
    selection = {"selection_rule": plan["selection_rule"], "selected": selected, "candidates": rows,
                 "test_results_used_for_selection": False, "frozen_at_utc": datetime.now(timezone.utc).isoformat(),
                 "manifest_sha256": plan["manifest_sha256"], "features_sha256": plan["features_sha256"]}
    path = STUDY_DIR / "selection.json"
    if path.exists():
        existing = json.loads(path.read_text())
        if {k: v["checkpoint_sha256"] for k, v in existing["selected"].items()} != {
                k: v["checkpoint_sha256"] for k, v in selected.items()}:
            raise ValueError("Refusing to change a selection after it was frozen")
        return existing
    write_json(path, selection)
    return selection


def finalize_suite(plan: dict | None = None) -> dict:
    from .evaluation import compare_runs, evaluate_run
    from .balancing_report import build_balancing_report
    plan = plan or json.loads((STUDY_DIR / "plan.json").read_text())
    selection = freeze_selection(plan)
    for entry in plan["runs"]:
        run_dir = Path(entry["config"]["output_dir"])
        if not (run_dir / "metrics_test_shared.json").exists():
            print(f"Final test evaluation: {entry['name']}", flush=True)
            evaluate_run(run_dir, device="cuda")
    compare_runs(selection["selected"]["cnn"]["run_dir"], selection["selected"]["mlp"]["run_dir"],
                 STUDY_DIR / "selected_comparison")
    summary = build_balancing_report()
    status = json.loads((STUDY_DIR / "status.json").read_text())
    status["phase"] = "complete"
    write_json(STUDY_DIR / "status.json", status)
    return summary


def run_suite() -> dict:
    return finalize_suite(train_suite())
