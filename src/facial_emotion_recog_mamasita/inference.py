"""Face-crop inference and an optional single-face webcam application."""

from __future__ import annotations

import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from .data import CLASSES
from .datasets import image_tensor
from .training import load_checkpoint, resolve_device


def make_landmarker(model_path: str | Path = "face_landmarker.task", video: bool = False):
    import mediapipe as mp
    from mediapipe.tasks.python import vision

    if not Path(model_path).is_file():
        raise FileNotFoundError(f"MediaPipe model bundle not found: {model_path}")
    return vision.FaceLandmarker.create_from_options(vision.FaceLandmarkerOptions(
        base_options=mp.tasks.BaseOptions(model_asset_path=str(model_path)),
        running_mode=vision.RunningMode.VIDEO if video else vision.RunningMode.IMAGE,
        num_faces=1, output_face_blendshapes=True,
        min_face_detection_confidence=0.3, min_face_presence_confidence=0.3,
    ))


def extract_crop_features(image: Image.Image, landmarker, mode: str = "blendshapes") -> np.ndarray | None:
    """Reproduce the teammate's grayscale48 -> border14 -> bicubic256 transform."""
    import cv2
    import mediapipe as mp

    rgb = np.asarray(image.convert("RGB"))
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    gray = cv2.resize(gray, (48, 48), interpolation=cv2.INTER_LINEAR)
    padded = cv2.copyMakeBorder(gray, 14, 14, 14, 14, cv2.BORDER_REPLICATE)
    resized = cv2.resize(padded, (256, 256), interpolation=cv2.INTER_CUBIC)
    prepared = cv2.cvtColor(resized, cv2.COLOR_GRAY2RGB)
    result = landmarker.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=prepared))
    if not result.face_landmarks or not result.face_blendshapes:
        return None
    blend = np.array([c.score for c in result.face_blendshapes[0]], dtype=np.float32)
    points = np.array([[p.x, p.y, p.z] for p in result.face_landmarks[0]], dtype=np.float32)
    points -= points[1]
    scale = np.linalg.norm(points[33, :2] - points[263, :2])
    points = (points / (scale + 1e-8)).ravel()
    if mode == "blendshapes":
        return blend
    if mode == "landmarks":
        return points
    if mode == "combined":
        return np.concatenate([blend, points])
    raise ValueError(f"Unknown feature mode {mode}")


@torch.inference_mode()
def predict_crop(model, checkpoint: dict, image: Image.Image, landmarker=None) -> np.ndarray | None:
    """Input must already be a face crop. A full scene must be detected/cropped first."""
    device = next(model.parameters()).device
    if checkpoint["model"] == "cnn":
        inputs = image_tensor(image)
    else:
        if landmarker is None:
            raise ValueError("MLP inference requires a MediaPipe image-mode landmarker")
        features = extract_crop_features(image, landmarker, checkpoint["config"]["feature_mode"])
        if features is None:
            return None
        mean = checkpoint["feature_mean"].cpu().numpy()
        scale = checkpoint["feature_scale"].cpu().numpy()
        inputs = torch.from_numpy((features - mean) / scale)
    model.eval()
    return model(inputs.unsqueeze(0).to(device)).softmax(dim=1)[0].cpu().numpy()


def webcam(checkpoint_path: str | Path, camera: int = 0, device: str = "auto",
           model_path: str = "face_landmarker.task", threshold: float = 0.55, smoothing: float = 0.4) -> None:
    import cv2
    import mediapipe as mp

    if not 0 <= threshold <= 1 or not 0 < smoothing <= 1:
        raise ValueError("threshold must be in [0,1] and smoothing in (0,1]")
    target_device = resolve_device(device)
    model, checkpoint = load_checkpoint(checkpoint_path, target_device)
    capture = cv2.VideoCapture(camera)
    if not capture.isOpened():
        capture.release()
        raise RuntimeError(f"Could not open camera {camera}")
    detector = feature_landmarker = None
    try:
        detector = make_landmarker(model_path, video=True)
        if checkpoint["model"] == "mlp":
            feature_landmarker = make_landmarker(model_path)
        smoothed = None
        last_timestamp = -1
        while True:
            ok, frame = capture.read()
            if not ok:
                raise RuntimeError("Camera stopped returning frames")
            # Detect and classify the unmirrored input. Mirror neither training features nor live features implicitly.
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            timestamp = max(last_timestamp + 1, int(time.monotonic() * 1000))
            last_timestamp = timestamp
            result = detector.detect_for_video(mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb), timestamp)
            status = "No face"
            if result.face_landmarks:
                height, width = frame.shape[:2]
                points = result.face_landmarks[0]
                xs = np.array([p.x * width for p in points])
                ys = np.array([p.y * height for p in points])
                pad_x, pad_y = 0.1 * np.ptp(xs), 0.1 * np.ptp(ys)
                x1, x2 = max(0, int(xs.min() - pad_x)), min(width, int(xs.max() + pad_x))
                y1, y2 = max(0, int(ys.min() - pad_y)), min(height, int(ys.max() + pad_y))
                scores = None
                if x2 > x1 and y2 > y1:
                    crop = Image.fromarray(rgb[y1:y2, x1:x2])
                    scores = predict_crop(model, checkpoint, crop, feature_landmarker)
                if scores is None:
                    smoothed = None
                    status = "Expression features unavailable"
                else:
                    smoothed = scores if smoothed is None else smoothing * scores + (1 - smoothing) * smoothed
                    label = int(smoothed.argmax())
                    status = f"{CLASSES[label]} {smoothed[label]:.2f}" if smoothed[label] >= threshold else "Uncertain"
                cv2.rectangle(frame, (x1, y1), (x2, y2), (70, 220, 120), 2)
            else:
                smoothed = None
            cv2.putText(frame, status, (15, 35), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (70, 220, 120), 2)
            cv2.putText(frame, "Q / Esc: quit | scores are uncalibrated", (15, frame.shape[0] - 15),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.45, (230, 230, 230), 1)
            cv2.imshow("Facial expression recognition", frame)
            if cv2.waitKey(1) & 0xFF in (ord("q"), 27):
                break
    finally:
        capture.release()
        if detector is not None:
            detector.close()
        if feature_landmarker is not None:
            feature_landmarker.close()
        cv2.destroyAllWindows()
