"""Run the fixed balancing study to completion, preserving original baselines."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from facial_emotion_recog_mamasita.experiments import run_suite

if __name__ == "__main__":
    run_suite()
