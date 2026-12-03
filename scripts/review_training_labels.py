import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from facial_emotion_recog_mamasita.label_review import build_label_review

if __name__ == "__main__":
    candidates = build_label_review()
    print(f"Saved {len(candidates)} training-only review candidates")
