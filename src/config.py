"""Central configuration for the Hybrid Facial Stress Detection System."""

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
MODELS_DIR = PROJECT_ROOT / "models"

CNN_MODEL_PATH = MODELS_DIR / "cnn_stress_3class.h5"
LANDMARK_MODEL_PATH = MODELS_DIR / "landmark_rf.pkl"
METRICS_PATH = MODELS_DIR / "model_metrics.json"
FACE_LANDMARKER_TASK_PATH = MODELS_DIR / "face_landmarker.task"

# Verified against legacy Facial Emotion- KNOWLEDGE DOCTOR/test.py and
# alphabetical Keras flow_from_directory ordering in faceexp_newds/train_data:
# 0: neutral, 1: non_stress, 2: stress
CLASS_LABELS = ["neutral", "non_stress", "stress"]

CLASS_DISPLAY_NAMES = {
    "neutral": "Neutral",
    "non_stress": "Non-Stress",
    "stress": "Stress",
}

DEFAULT_LANDMARK_WEIGHT = 0.4
DEFAULT_CNN_WEIGHT = 0.6

CNN_INPUT_SIZE = (48, 48)
NUM_LANDMARKS = 468
LANDMARK_FEATURE_COUNT = NUM_LANDMARKS * 2


def normalize_landmarks(coords_xy):
    """Return translation- and scale-invariant 936-length feature vector.

    Accepts array-like of shape (468, 2) or (N, 468, 2) or (936,) or (N, 936)
    in isotropic pixel coordinates. Centers each face at its centroid and
    divides by its RMS radius from the centroid so aspect ratio is preserved
    while removing screen-position and camera-distance leakage.
    """
    import numpy as np

    arr = np.asarray(coords_xy, dtype=np.float32)
    single = arr.ndim == 1 or (arr.ndim == 2 and arr.shape == (NUM_LANDMARKS, 2))
    if single:
        pts = arr.reshape(1, NUM_LANDMARKS, 2)
    elif arr.ndim == 2 and arr.shape[1] == LANDMARK_FEATURE_COUNT:
        pts = arr.reshape(-1, NUM_LANDMARKS, 2)
    elif arr.ndim == 3 and arr.shape[1:] == (NUM_LANDMARKS, 2):
        pts = arr
    else:
        raise ValueError(
            f"Expected landmarks with {NUM_LANDMARKS} (x, y) points, got shape {arr.shape}"
        )

    centers = pts.mean(axis=1, keepdims=True)
    centered = pts - centers
    scales = np.sqrt(np.mean(np.sum(centered ** 2, axis=2, keepdims=True), axis=1, keepdims=True))
    scales = np.where(scales < 1e-6, 1.0, scales)
    normalized = (centered / scales).reshape(pts.shape[0], LANDMARK_FEATURE_COUNT)
    return normalized[0] if single else normalized

