"""MediaPipe 468-landmark extraction and face crop helper.

Supports both modern MediaPipe Tasks API (FaceLandmarker, mediapipe>=0.10.30 / 1.x)
and legacy mp.solutions.face_mesh (older 0.10.x releases). Always outputs the
468 (x, y) face mesh points (iris points excluded) normalized via
`src.config.normalize_landmarks` so inference matches `src/train_landmarks.py`.
"""

from __future__ import annotations

import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Tuple

import cv2
import numpy as np

from src.config import (
    FACE_LANDMARKER_TASK_PATH,
    NUM_LANDMARKS,
    normalize_landmarks,
)

FACE_LANDMARKER_MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/"
    "face_landmarker/face_landmarker/float16/1/face_landmarker.task"
)


@dataclass
class LandmarkExtractionResult:
    """Output of single-face landmark extraction."""

    features: np.ndarray  # Normalized (936,) float32 vector
    landmarks_xy: np.ndarray  # Raw pixel (468, 2) float32 coordinates
    bbox: Tuple[int, int, int, int]  # (x1, y1, x2, y2) clamped with padding
    face_crop_bgr: np.ndarray  # Cropped face image in BGR
    annotated_image_bgr: np.ndarray  # Image copy with face mesh overlay


def _ensure_task_model(model_path: Path) -> Path:
    """Ensure the MediaPipe FaceLandmarker .task bundle exists locally."""
    model_path = Path(model_path)
    if model_path.exists() and model_path.stat().st_size > 100_000:
        return model_path
    model_path.parent.mkdir(parents=True, exist_ok=True)
    urllib.request.urlretrieve(FACE_LANDMARKER_MODEL_URL, str(model_path))
    return model_path


def _compute_padded_bbox(
    landmarks_xy: np.ndarray, img_w: int, img_h: int, pad_ratio: float = 0.10
) -> Tuple[int, int, int, int]:
    """Compute a padded bounding box around detected landmarks, clamped to image."""
    x_min = float(np.min(landmarks_xy[:, 0]))
    x_max = float(np.max(landmarks_xy[:, 0]))
    y_min = float(np.min(landmarks_xy[:, 1]))
    y_max = float(np.max(landmarks_xy[:, 1]))

    pad_x = (x_max - x_min) * pad_ratio
    pad_y = (y_max - y_min) * pad_ratio

    x1 = max(0, int(np.floor(x_min - pad_x)))
    y1 = max(0, int(np.floor(y_min - pad_y)))
    x2 = min(img_w, int(np.ceil(x_max + pad_x)))
    y2 = min(img_h, int(np.ceil(y_max + pad_y)))

    if x2 <= x1:
        x2 = min(img_w, x1 + 1)
    if y2 <= y1:
        y2 = min(img_h, y1 + 1)
    return x1, y1, x2, y2


def _draw_mesh_overlay(
    image_bgr: np.ndarray,
    landmarks_xy: np.ndarray,
    bbox: Tuple[int, int, int, int],
    tesselation_connections,
    contour_connections,
) -> np.ndarray:
    """Draw a subtle tessellation + crisp contour mesh and bounding box."""
    overlay = image_bgr.copy()
    pts = np.round(landmarks_xy).astype(np.int32)

    if tesselation_connections:
        tess_layer = overlay.copy()
        for conn in tesselation_connections:
            if conn.start < NUM_LANDMARKS and conn.end < NUM_LANDMARKS:
                p1 = tuple(pts[conn.start])
                p2 = tuple(pts[conn.end])
                cv2.line(tess_layer, p1, p2, (190, 180, 160), 1, cv2.LINE_AA)
        cv2.addWeighted(tess_layer, 0.35, overlay, 0.65, 0, overlay)

    if contour_connections:
        for conn in contour_connections:
            if conn.start < NUM_LANDMARKS and conn.end < NUM_LANDMARKS:
                p1 = tuple(pts[conn.start])
                p2 = tuple(pts[conn.end])
                cv2.line(overlay, p1, p2, (255, 196, 86), 1, cv2.LINE_AA)

    x1, y1, x2, y2 = bbox
    cv2.rectangle(overlay, (x1, y1), (x2, y2), (129, 140, 248), 2, cv2.LINE_AA)
    return overlay


class LandmarkExtractor:
    """Extract 468 2D face mesh landmarks and a padded face crop from an image."""

    def __init__(
        self,
        task_model_path: Path = FACE_LANDMARKER_TASK_PATH,
        min_detection_confidence: float = 0.5,
        pad_ratio: float = 0.10,
    ) -> None:
        import mediapipe as mp

        self._mp = mp
        self.pad_ratio = pad_ratio
        self._backend: str
        self._detector = None
        self._tesselation_connections = []
        self._contour_connections = []

        if hasattr(mp, "solutions") and hasattr(mp.solutions, "face_mesh"):
            self._backend = "solutions"
            self._detector = mp.solutions.face_mesh.FaceMesh(
                static_image_mode=True,
                max_num_faces=1,
                refine_landmarks=False,
                min_detection_confidence=min_detection_confidence,
            )
            self._tesselation_connections = list(
                mp.solutions.face_mesh.FACEMESH_TESSELATION
            )
            self._contour_connections = list(mp.solutions.face_mesh.FACEMESH_CONTOURS)
        else:
            from mediapipe.tasks.python import BaseOptions
            from mediapipe.tasks.python.vision import (
                FaceLandmarker,
                FaceLandmarkerOptions,
                FaceLandmarksConnections,
                RunningMode,
            )

            self._backend = "tasks"
            model_file = _ensure_task_model(task_model_path)
            options = FaceLandmarkerOptions(
                base_options=BaseOptions(model_asset_path=str(model_file)),
                running_mode=RunningMode.IMAGE,
                num_faces=1,
                min_face_detection_confidence=min_detection_confidence,
                min_face_presence_confidence=min_detection_confidence,
                output_face_blendshapes=False,
                output_facial_transformation_matrixes=False,
            )
            self._detector = FaceLandmarker.create_from_options(options)
            self._tesselation_connections = list(
                FaceLandmarksConnections.FACE_LANDMARKS_TESSELATION
            )
            self._contour_connections = list(
                FaceLandmarksConnections.FACE_LANDMARKS_CONTOURS
            )

    def _detect_raw_landmarks(self, image_rgb: np.ndarray):
        """Return first detected face's landmark list (normalized [0,1]) or None."""
        if self._backend == "solutions":
            results = self._detector.process(image_rgb)
            if not results.multi_face_landmarks:
                return None
            return results.multi_face_landmarks[0].landmark

        mp_image = self._mp.Image(
            image_format=self._mp.ImageFormat.SRGB,
            data=np.ascontiguousarray(image_rgb),
        )
        results = self._detector.detect(mp_image)
        if not results.face_landmarks:
            return None
        return results.face_landmarks[0]

    def extract(
        self,
        image: np.ndarray,
        is_rgb: bool = False,
        draw_overlay: bool = True,
    ) -> Optional[LandmarkExtractionResult]:
        """Extract normalized 468-point landmarks, crop, and overlay from an image.

        Args:
            image: HxWx3 uint8 image array (BGR by default, or RGB if is_rgb=True).
            is_rgb: Set True if input array is already in RGB channel order.
            draw_overlay: Set False on real-time frames to skip redundant mesh drawing.

        Returns:
            LandmarkExtractionResult, or None if no face is detected.
        """
        if image is None or image.size == 0:
            return None

        if image.ndim == 2:
            image_bgr = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
            image_rgb = cv2.cvtColor(image, cv2.COLOR_GRAY2RGB)
        elif is_rgb:
            image_rgb = image
            image_bgr = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)
        else:
            image_bgr = image
            image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

        raw_landmarks = self._detect_raw_landmarks(image_rgb)
        if raw_landmarks is None or len(raw_landmarks) < NUM_LANDMARKS:
            return None

        img_h, img_w = image_bgr.shape[:2]
        landmarks_xy = np.array(
            [[lm.x * img_w, lm.y * img_h] for lm in raw_landmarks[:NUM_LANDMARKS]],
            dtype=np.float32,
        )

        features = normalize_landmarks(landmarks_xy)
        bbox = _compute_padded_bbox(landmarks_xy, img_w, img_h, pad_ratio=self.pad_ratio)
        x1, y1, x2, y2 = bbox
        face_crop_bgr = image_bgr[y1:y2, x1:x2].copy()

        annotated_image_bgr = (
            _draw_mesh_overlay(
                image_bgr,
                landmarks_xy,
                bbox,
                self._tesselation_connections,
                self._contour_connections,
            )
            if draw_overlay
            else image_bgr
        )

        return LandmarkExtractionResult(
            features=features,
            landmarks_xy=landmarks_xy,
            bbox=bbox,
            face_crop_bgr=face_crop_bgr,
            annotated_image_bgr=annotated_image_bgr,
        )

    def close(self) -> None:
        if self._detector is not None:
            self._detector.close()
            self._detector = None
