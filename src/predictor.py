"""Hybrid late-fusion predictor, real-time tracker, and frame annotation helpers."""

from __future__ import annotations

import json
import os
import sys
import threading
import time
from collections import deque
from pathlib import Path
from typing import Deque, Dict, Optional, Tuple

# Avoid severe oneDNN thread-contention slowdowns on small CPU batch=1 CNN calls
# (reduces cnn_stress_3class.h5 latency from ~1,190 ms to ~24 ms on Windows CPU).
os.environ.setdefault("TF_ENABLE_ONEDNN_OPTS", "0")

import cv2
import joblib
import numpy as np

from src.config import (
    CLASS_DISPLAY_NAMES,
    CLASS_LABELS,
    CNN_INPUT_SIZE,
    CNN_MODEL_PATH,
    DEFAULT_CNN_WEIGHT,
    DEFAULT_LANDMARK_WEIGHT,
    FACE_LANDMARKER_TASK_PATH,
    LANDMARK_MODEL_PATH,
    METRICS_PATH,
    NUM_LANDMARKS,
)
from src.landmark_extractor import LandmarkExtractionResult, LandmarkExtractor

# BGR colors for real-time OpenCV annotation
STATE_COLORS_BGR: Dict[str, Tuple[int, int, int]] = {
    "non_stress": (0, 200, 0),     # Green
    "neutral": (0, 200, 255),      # Yellow / Amber
    "stress": (0, 0, 255),         # Red
}


def _align_probs(raw_probs: np.ndarray, source_classes) -> Dict[str, float]:
    """Map probability vector onto unified CLASS_LABELS order."""
    raw_map = {str(cls): float(prob) for cls, prob in zip(source_classes, raw_probs)}
    aligned = np.array([raw_map.get(lbl, 0.0) for lbl in CLASS_LABELS], dtype=np.float64)
    total = aligned.sum()
    if total > 0:
        aligned = aligned / total
    return {lbl: float(p) for lbl, p in zip(CLASS_LABELS, aligned)}


def load_metrics(metrics_path: Path = METRICS_PATH) -> Optional[dict]:
    """Load saved evaluation metrics if available."""
    if not metrics_path.exists():
        return None
    with open(metrics_path, "r", encoding="utf-8") as f:
        return json.load(f)


def get_runtime_info() -> dict:
    """Return runtime Python/TensorFlow/device metadata and model file sizes."""
    tf_version = "unavailable"
    device = "CPU"
    try:
        import tensorflow as tf

        tf_version = tf.__version__
        gpus = tf.config.list_physical_devices("GPU")
        device = "GPU" if gpus else "CPU"
    except Exception:
        pass

    model_files = {
        "cnn_stress_3class.h5": CNN_MODEL_PATH,
        "landmark_rf.pkl": LANDMARK_MODEL_PATH,
        "face_landmarker.task": FACE_LANDMARKER_TASK_PATH,
    }
    model_sizes_mb = {
        name: round(path.stat().st_size / (1024 * 1024), 2)
        for name, path in model_files.items()
        if path.exists()
    }

    return {
        "python_version": sys.version.split()[0],
        "tensorflow_version": tf_version,
        "device": device,
        "device_note": (
            "Native Windows TensorFlow >2.10 runs on CPU unless WSL2 or ONNX-GPU is used."
        ),
        "model_sizes_mb": model_sizes_mb,
    }


def annotate_frame(
    frame_bgr: np.ndarray,
    label: Optional[str],
    confidence: float,
    face_box: Optional[Tuple[int, int, int, int]],
    landmarks: Optional[np.ndarray] = None,
    fps: Optional[float] = None,
    show_mesh: bool = False,
) -> np.ndarray:
    """Draw color-coded bounding box, label badge, optional mesh points, and FPS."""
    out = frame_bgr.copy()
    h, w = out.shape[:2]

    if show_mesh and landmarks is not None:
        pts = np.round(landmarks[:NUM_LANDMARKS]).astype(np.int32)
        for x, y in pts:
            if 0 <= x < w and 0 <= y < h:
                cv2.circle(out, (int(x), int(y)), 1, (220, 210, 140), -1, cv2.LINE_AA)

    if face_box is not None and label is not None:
        x1, y1, x2, y2 = face_box
        color = STATE_COLORS_BGR.get(label, (200, 200, 200))
        cv2.rectangle(out, (x1, y1), (x2, y2), color, 2, cv2.LINE_AA)

        display_text = f"{label} | {confidence * 100:.1f}%"
        font = cv2.FONT_HERSHEY_SIMPLEX
        font_scale = 0.62
        thickness = 2
        (tw, th), baseline = cv2.getTextSize(display_text, font, font_scale, thickness)

        badge_y2 = max(th + baseline + 8, y1)
        badge_y1 = max(0, badge_y2 - th - baseline - 8)
        badge_x2 = min(w, x1 + tw + 12)
        badge_x1 = max(0, badge_x2 - (tw + 12))

        cv2.rectangle(out, (badge_x1, badge_y1), (badge_x2, badge_y2), color, -1)
        text_color = (0, 0, 0) if label == "neutral" else (255, 255, 255)
        cv2.putText(
            out,
            display_text,
            (badge_x1 + 6, badge_y2 - baseline - 4),
            font,
            font_scale,
            text_color,
            thickness,
            cv2.LINE_AA,
        )
    elif face_box is None:
        # Subtle status badge when no face is detected
        no_face_text = "No face detected"
        font = cv2.FONT_HERSHEY_SIMPLEX
        (tw, th), baseline = cv2.getTextSize(no_face_text, font, 0.55, 1)
        cv2.rectangle(out, (10, 44), (20 + tw, 54 + th + baseline), (30, 30, 30), -1)
        cv2.putText(
            out,
            no_face_text,
            (15, 49 + th),
            font,
            0.55,
            (200, 200, 200),
            1,
            cv2.LINE_AA,
        )

    if fps is not None:
        fps_text = f"FPS: {fps:.1f}"
        font = cv2.FONT_HERSHEY_SIMPLEX
        (tw, th), baseline = cv2.getTextSize(fps_text, font, 0.62, 2)
        cv2.rectangle(out, (10, 10), (22 + tw, 20 + th + baseline), (20, 20, 20), -1)
        cv2.putText(
            out,
            fps_text,
            (16, 15 + th),
            font,
            0.62,
            (0, 255, 180),
            2,
            cv2.LINE_AA,
        )

    return out


class HybridStressPredictor:
    """Late-fusion predictor combining a Landmark RandomForest and a 48x48 CNN."""

    def __init__(
        self,
        cnn_model_path: Path = CNN_MODEL_PATH,
        landmark_model_path: Path = LANDMARK_MODEL_PATH,
    ) -> None:
        self.cnn_model_path = Path(cnn_model_path)
        self.landmark_model_path = Path(landmark_model_path)
        self._cnn_model = None
        self._landmark_pipeline = None
        self._extractor: Optional[LandmarkExtractor] = None
        self._lock = threading.Lock()

    @property
    def extractor(self) -> LandmarkExtractor:
        if self._extractor is None:
            self._extractor = LandmarkExtractor()
        return self._extractor

    @property
    def cnn_model(self):
        if self._cnn_model is None:
            if not self.cnn_model_path.exists():
                raise FileNotFoundError(f"CNN model not found: {self.cnn_model_path}")
            import tensorflow as tf

            try:
                tf.config.threading.set_intra_op_parallelism_threads(2)
                tf.config.threading.set_inter_op_parallelism_threads(1)
            except RuntimeError:
                pass

            self._cnn_model = tf.keras.models.load_model(
                str(self.cnn_model_path), compile=False
            )
        return self._cnn_model

    @property
    def landmark_pipeline(self):
        if self._landmark_pipeline is None:
            if not self.landmark_model_path.exists():
                raise FileNotFoundError(
                    f"Landmark model not found: {self.landmark_model_path}"
                )
            pipeline = joblib.load(self.landmark_model_path)
            # Avoid joblib threadpool spawn overhead on single-sample inference
            clf = getattr(pipeline, "named_steps", {}).get("clf")
            if clf is not None and hasattr(clf, "n_jobs"):
                clf.n_jobs = 1
            self._landmark_pipeline = pipeline
        return self._landmark_pipeline

    def preload(self) -> None:
        """Eagerly load both models and the landmark extractor."""
        with self._lock:
            _ = self.landmark_pipeline
            _ = self.cnn_model
            _ = self.extractor

    def predict_landmarks(self, features: np.ndarray) -> Dict[str, float]:
        """Predict class probabilities from normalized 936-length landmark vector."""
        vec = np.asarray(features, dtype=np.float32).reshape(1, -1)
        probs = self.landmark_pipeline.predict_proba(vec)[0]
        return _align_probs(probs, self.landmark_pipeline.classes_)

    def preprocess_face_for_cnn(
        self, face_crop_bgr: np.ndarray, clahe_enabled: bool = True
    ) -> np.ndarray:
        """Convert face crop to (1, 48, 48, 1) float32 tensor in [0, 1]."""
        gray = (
            cv2.cvtColor(face_crop_bgr, cv2.COLOR_BGR2GRAY)
            if face_crop_bgr.ndim == 3
            else face_crop_bgr.copy()
        )
        # Apply gentle CLAHE when enabled and image is dim/low-contrast
        if clahe_enabled and (float(gray.mean()) < 90.0 or float(gray.std()) < 30.0):
            clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(4, 4))
            gray = clahe.apply(gray)
        resized = cv2.resize(gray, CNN_INPUT_SIZE, interpolation=cv2.INTER_AREA)
        normalized = resized.astype(np.float32) / 255.0
        return normalized.reshape(1, CNN_INPUT_SIZE[0], CNN_INPUT_SIZE[1], 1).astype(
            np.float32, copy=False
        )

    def predict_cnn(
        self, face_crop_bgr: np.ndarray, clahe_enabled: bool = True
    ) -> Dict[str, float]:
        """Predict class probabilities from a BGR face crop using direct forward pass."""
        batch_tensor = self.preprocess_face_for_cnn(
            face_crop_bgr, clahe_enabled=clahe_enabled
        )
        raw_probs = self.cnn_model(batch_tensor, training=False).numpy()[0]
        return _align_probs(np.asarray(raw_probs, dtype=np.float64), CLASS_LABELS)

    def _fuse(
        self,
        probs_landmark: Dict[str, float],
        probs_cnn: Dict[str, float],
        w_landmark: float,
        w_cnn: float,
    ) -> Dict[str, float]:
        weight_sum = w_landmark + w_cnn
        if weight_sum <= 0:
            wl, wc = DEFAULT_LANDMARK_WEIGHT, DEFAULT_CNN_WEIGHT
        else:
            wl, wc = w_landmark / weight_sum, w_cnn / weight_sum
        return {
            lbl: float(wl * probs_landmark[lbl] + wc * probs_cnn[lbl])
            for lbl in CLASS_LABELS
        }

    def predict(
        self,
        image_bgr: np.ndarray,
        mode: str = "hybrid",
        w_landmark: float = DEFAULT_LANDMARK_WEIGHT,
        w_cnn: float = DEFAULT_CNN_WEIGHT,
        clahe_enabled: bool = True,
        draw_overlay: bool = True,
    ) -> Optional[dict]:
        """Run detection + inference in 'hybrid', 'landmark', or 'cnn' mode.

        Returns None if no face is detected.
        """
        start = time.perf_counter()
        with self._lock:
            extraction: Optional[LandmarkExtractionResult] = self.extractor.extract(
                image_bgr, draw_overlay=draw_overlay
            )
            if extraction is None:
                return None

            probs_landmark: Optional[Dict[str, float]] = None
            probs_cnn: Optional[Dict[str, float]] = None
            probs_hybrid: Optional[Dict[str, float]] = None

            if mode in ("hybrid", "landmark"):
                probs_landmark = self.predict_landmarks(extraction.features)

            if mode in ("hybrid", "cnn"):
                probs_cnn = self.predict_cnn(
                    extraction.face_crop_bgr, clahe_enabled=clahe_enabled
                )

        if mode == "hybrid":
            probs_hybrid = self._fuse(probs_landmark, probs_cnn, w_landmark, w_cnn)
            active_probs = probs_hybrid
        elif mode == "landmark":
            active_probs = probs_landmark
        elif mode == "cnn":
            active_probs = probs_cnn
        else:
            raise ValueError(f"Unsupported mode: {mode!r}")

        top_label = max(active_probs, key=active_probs.get)
        confidence = float(active_probs[top_label])
        latency_ms = (time.perf_counter() - start) * 1000.0

        gray_preview = cv2.cvtColor(extraction.face_crop_bgr, cv2.COLOR_BGR2GRAY)
        if clahe_enabled and (
            float(gray_preview.mean()) < 90.0 or float(gray_preview.std()) < 30.0
        ):
            clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(4, 4))
            gray_preview = clahe.apply(gray_preview)
        face_48_preview = cv2.resize(
            gray_preview, CNN_INPUT_SIZE, interpolation=cv2.INTER_AREA
        )

        return {
            "label": top_label,
            "confidence": confidence,
            "probs_active": active_probs,
            "probs_landmark": probs_landmark,
            "probs_cnn": probs_cnn,
            "probs_hybrid": probs_hybrid,
            "annotated_image_bgr": extraction.annotated_image_bgr,
            "face_crop_bgr": extraction.face_crop_bgr,
            "face_crop_48_gray": face_48_preview,
            "bbox": extraction.bbox,
            "landmarks_xy": extraction.landmarks_xy,
            "latency_ms": round(latency_ms, 2),
            "mode": mode,
        }

    def predict_hybrid(
        self,
        image_bgr: np.ndarray,
        w_landmark: float = DEFAULT_LANDMARK_WEIGHT,
        w_cnn: float = DEFAULT_CNN_WEIGHT,
        clahe_enabled: bool = True,
    ) -> Optional[dict]:
        """Convenience wrapper for hybrid late-fusion prediction."""
        return self.predict(
            image_bgr,
            mode="hybrid",
            w_landmark=w_landmark,
            w_cnn=w_cnn,
            clahe_enabled=clahe_enabled,
        )

    def close(self) -> None:
        with self._lock:
            if self._extractor is not None:
                self._extractor.close()
                self._extractor = None


class SmoothStressTracker:
    """Frame-skipping + rolling-average smoother for real-time video/webcam streams."""

    def __init__(
        self,
        predictor: HybridStressPredictor,
        frame_skip: int = 3,
        window_size: int = 5,
    ) -> None:
        self.predictor = predictor
        self.frame_skip = max(1, int(frame_skip))
        self._window_size = max(1, int(window_size))
        self._history: Deque[np.ndarray] = deque(maxlen=self._window_size)
        self._frame_count: int = 0
        self._last_label: Optional[str] = None
        self._last_confidence: float = 0.0
        self._last_probs: Optional[Dict[str, float]] = None
        self._last_face_box: Optional[Tuple[int, int, int, int]] = None
        self._last_landmarks: Optional[np.ndarray] = None

    @property
    def window_size(self) -> int:
        return self._window_size

    @window_size.setter
    def window_size(self, value: int) -> None:
        new_size = max(1, int(value))
        if new_size != self._window_size:
            self._window_size = new_size
            self._history = deque(self._history, maxlen=new_size)

    def reset(self) -> None:
        """Clear temporal smoothing history and frame counter."""
        self._history.clear()
        self._frame_count = 0
        self._last_label = None
        self._last_confidence = 0.0
        self._last_probs = None
        self._last_face_box = None
        self._last_landmarks = None

    def update(
        self,
        frame_bgr: np.ndarray,
        mode: str = "hybrid",
        landmark_weight: float = DEFAULT_LANDMARK_WEIGHT,
        clahe_enabled: bool = True,
    ) -> Tuple[
        Optional[str],
        float,
        Optional[Dict[str, float]],
        Optional[Tuple[int, int, int, int]],
        Optional[np.ndarray],
        float,
        bool,
    ]:
        """Process a frame and return smoothed prediction state.

        Returns:
            (label, confidence, probs_dict, face_box, landmarks, latency_ms, ran_inference)
        """
        ran_inference = (self._frame_count % max(1, int(self.frame_skip))) == 0
        self._frame_count += 1

        if not ran_inference:
            return (
                self._last_label,
                self._last_confidence,
                self._last_probs,
                self._last_face_box,
                self._last_landmarks,
                0.0,
                False,
            )

        t0 = time.perf_counter()
        w_landmark = max(0.0, min(1.0, float(landmark_weight)))
        w_cnn = 1.0 - w_landmark

        res = self.predictor.predict(
            frame_bgr,
            mode=mode,
            w_landmark=w_landmark,
            w_cnn=w_cnn,
            clahe_enabled=clahe_enabled,
            draw_overlay=False,
        )
        latency_ms = (time.perf_counter() - t0) * 1000.0

        if res is None:
            self._history.clear()
            self._last_label = None
            self._last_confidence = 0.0
            self._last_probs = None
            self._last_face_box = None
            self._last_landmarks = None
            return None, 0.0, None, None, None, round(latency_ms, 2), True

        prob_vec = np.array(
            [res["probs_active"][lbl] for lbl in CLASS_LABELS], dtype=np.float64
        )
        self._history.append(prob_vec)
        avg_vec = np.mean(self._history, axis=0)
        total = float(avg_vec.sum())
        if total > 0:
            avg_vec = avg_vec / total

        smoothed_probs = {lbl: float(p) for lbl, p in zip(CLASS_LABELS, avg_vec)}
        label = max(smoothed_probs, key=smoothed_probs.get)
        confidence = float(smoothed_probs[label])

        self._last_label = label
        self._last_confidence = confidence
        self._last_probs = smoothed_probs
        self._last_face_box = res["bbox"]
        self._last_landmarks = res["landmarks_xy"]

        return (
            label,
            confidence,
            smoothed_probs,
            res["bbox"],
            res["landmarks_xy"],
            round(latency_ms, 2),
            True,
        )
