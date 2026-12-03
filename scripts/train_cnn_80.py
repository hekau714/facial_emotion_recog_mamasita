"""Train only the existing CNN for a complete 80-epoch OneCycle schedule."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from facial_emotion_recog_mamasita.schedule_study import run_schedule_study

if __name__ == "__main__":
    run_schedule_study()
