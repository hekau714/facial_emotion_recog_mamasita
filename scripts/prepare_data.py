"""Match the saved feature archive to images; never rerun extraction."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from facial_emotion_recog_mamasita.cli import main

if __name__ == "__main__":
    main(["prepare", *sys.argv[1:]])
