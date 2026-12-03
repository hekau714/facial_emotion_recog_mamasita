"""Run the wider-CNN architecture comparison without replacing prior models."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from facial_emotion_recog_mamasita.width_study import run_wide_study

if __name__ == "__main__":
    run_wide_study()
