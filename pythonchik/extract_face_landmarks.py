# this one needs face_landmarker.task from MediaPipe to be present to run. if you don't have it,
# you can get it from https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/latest/face_landmarker.task

from pathlib import Path

import cv2
import numpy as np
import mediapipe as mp
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision
from tqdm import tqdm

DATA_PATH="./datasets/upscaled_borderized"
MODEL_PATH="./face_landmarker.task"
OUT_PATH="datasets/features.npz"
EXTS = {".png"}

def make_landmarker():
    opts = vision.FaceLandmarkerOptions(
        base_options=mp_python.BaseOptions(model_asset_path=MODEL_PATH),
        running_mode=vision.RunningMode.IMAGE,
        num_faces=1,
        output_face_blendshapes=True,
        min_face_detection_confidence=0.3,
        min_face_presence_confidence=0.3,
    )
    return vision.FaceLandmarker.create_from_options(opts)

def normalize_landmarks(lms):
    pts = np.array([[l.x, l.y, l.z] for l in lms], dtype=np.float32)
    pts -= pts[1]
    scale = np.linalg.norm(pts[33, :2] - pts[263, :2])
    return pts / (scale + 1e-8)

def extract(landmarker, path):
    bgr = cv2.imread(str(path))
    if bgr is None:
        return None
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
    res = landmarker.detect(image)
    if not res.face_landmarks:
        return None
    blend = np.array([c.score for c in res.face_blendshapes[0]], dtype=np.float32)
    land = normalize_landmarks(res.face_landmarks[0])
    return blend, land

def main():
    root = Path(DATA_PATH)
    classes = sorted(p.name for p in root.iterdir() if p.is_dir())
    blends, lands, labels, paths = [], [], [], []

    with make_landmarker() as lm:
        for label, cls in enumerate(classes):
            files = [p for p in (root / cls).iterdir() if p.suffix.lower() in EXTS]
            found = 0
            for p in tqdm(files, desc=cls):
                out = extract(lm, p)
                if out is None:
                    continue
                blends.append(out[0])
                lands.append(out[1])
                labels.append(label)
                paths.append(str(p))
                found += 1
            print(f"{cls:10s} detected {found}/{len(files)} ({found / max(len(files), 1):.1%})")

    np.savez_compressed(
        OUT_PATH,
        blendshapes=np.stack(blends),
        landmarks=np.stack(lands),
        y=np.array(labels),
        paths=np.array(paths),
        classes=np.array(classes),
    )
    print("saved", OUT_PATH)


if __name__ == "__main__":
    main()