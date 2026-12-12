"""MediaPipe Face Landmarker wrapper and facial landmark visualizer."""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Sequence

import cv2
import mediapipe as mp
import numpy as np
from mediapipe.tasks.python import BaseOptions
from mediapipe.tasks.python import vision

import config

logger = logging.getLogger(__name__)

# Standard MediaPipe 478-landmark contours for eyes and mouth visualization
LEFT_EYE_CONTOUR_IDX: tuple[int, ...] = (
    33, 7, 163, 144, 145, 153, 154, 155, 133, 173, 157, 158, 159, 160, 161, 246
)
RIGHT_EYE_CONTOUR_IDX: tuple[int, ...] = (
    362, 382, 381, 380, 374, 373, 390, 249, 263, 466, 388, 387, 386, 385, 384, 398
)
OUTER_LIPS_CONTOUR_IDX: tuple[int, ...] = (
    61, 146, 91, 181, 84, 17, 314, 405, 321, 375, 291, 409, 270, 269, 267, 0, 37, 39, 40, 185
)
INNER_LIPS_CONTOUR_IDX: tuple[int, ...] = (
    78, 95, 88, 178, 87, 14, 317, 402, 318, 324, 308, 415, 310, 311, 312, 13, 82, 81, 80, 191
)

# Landmark subsets used for EAR, MAR, and head pose
LEFT_EYE_EAR_IDX: tuple[int, ...] = (33, 160, 158, 133, 153, 144)
RIGHT_EYE_EAR_IDX: tuple[int, ...] = (362, 385, 387, 263, 373, 380)
MOUTH_MAR_IDX: tuple[int, ...] = (78, 308, 82, 87, 13, 14, 312, 317)
HEAD_POSE_IDX: tuple[int, ...] = (1, 152, 33, 263, 61, 291)

LOW_LIGHT_BRIGHTNESS_THRESHOLD: float = 45.0


class FaceModelError(RuntimeError):
    """Raised when the MediaPipe Face Landmarker model is missing or fails to load."""


@dataclass
class FaceDetectionResult:
    """Output from running MediaPipe Face Landmarker on a single frame."""

    face_detected: bool
    landmarks_px: Optional[np.ndarray]
    landmarks_norm: Optional[np.ndarray]
    brightness: float
    low_light_warning: bool
    latency_ms: float


def compute_frame_brightness(frame_bgr: np.ndarray) -> float:
    """Return average grayscale luminance (0..255) for low-light checks."""
    if frame_bgr is None or frame_bgr.size == 0:
        return 0.0
    gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
    return float(np.mean(gray))


def _draw_closed_contour(
    canvas: np.ndarray,
    landmarks_px: np.ndarray,
    indices: Sequence[int],
    color: tuple[int, int, int],
    thickness: int = 1,
) -> None:
    """Draw a closed polygon contour through the selected pixel landmark indices."""
    if np.max(indices) >= len(landmarks_px):
        return
    pts = np.round(landmarks_px[list(indices)]).astype(np.int32).reshape((-1, 1, 2))
    cv2.polylines(canvas, [pts], isClosed=True, color=color, thickness=thickness, lineType=cv2.LINE_AA)


class FaceLandmarkerDetector:
    """Real-time facial landmark detector backed by MediaPipe Face Landmarker."""

    def __init__(
        self,
        model_path: Path | str = config.FACE_LANDMARKER_MODEL_PATH,
        min_detection_confidence: float = 0.5,
        min_presence_confidence: float = 0.5,
        min_tracking_confidence: float = 0.5,
        use_video_mode: bool = True,
    ) -> None:
        self.model_path = Path(model_path)
        if not self.model_path.exists() or not self.model_path.is_file():
            raise FaceModelError(
                f"MediaPipe model file not found at '{self.model_path}'. "
                f"Download the official model from:\n  {config.FACE_LANDMARKER_MODEL_URL}\n"
                f"and place it at '{self.model_path}'."
            )

        self.use_video_mode = use_video_mode
        running_mode = (
            vision.RunningMode.VIDEO if use_video_mode else vision.RunningMode.IMAGE
        )
        options = vision.FaceLandmarkerOptions(
            base_options=BaseOptions(model_asset_path=str(self.model_path)),
            running_mode=running_mode,
            num_faces=1,
            min_face_detection_confidence=min_detection_confidence,
            min_face_presence_confidence=min_presence_confidence,
            min_tracking_confidence=min_tracking_confidence,
            output_face_blendshapes=False,
            output_facial_transformation_matrixes=False,
        )
        try:
            self._landmarker = vision.FaceLandmarker.create_from_options(options)
        except Exception as exc:
            raise FaceModelError(f"Failed to initialize MediaPipe FaceLandmarker: {exc}") from exc

        self._last_timestamp_ms: int = -1

    def detect(
        self,
        frame_bgr: np.ndarray,
        timestamp_ms: Optional[int] = None,
    ) -> FaceDetectionResult:
        """Detect facial landmarks on a BGR OpenCV frame."""
        if frame_bgr is None or frame_bgr.size == 0:
            raise ValueError("Input frame is empty.")

        start = time.perf_counter()
        brightness = compute_frame_brightness(frame_bgr)
        low_light = brightness < LOW_LIGHT_BRIGHTNESS_THRESHOLD

        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)

        if self.use_video_mode:
            candidate_ms = int(time.perf_counter() * 1000) if timestamp_ms is None else int(timestamp_ms)
            if candidate_ms <= self._last_timestamp_ms:
                candidate_ms = self._last_timestamp_ms + 1
            self._last_timestamp_ms = candidate_ms
            mp_result = self._landmarker.detect_for_video(mp_image, candidate_ms)
        else:
            mp_result = self._landmarker.detect(mp_image)

        latency_ms = (time.perf_counter() - start) * 1000.0

        if not mp_result.face_landmarks:
            return FaceDetectionResult(
                face_detected=False,
                landmarks_px=None,
                landmarks_norm=None,
                brightness=brightness,
                low_light_warning=low_light,
                latency_ms=latency_ms,
            )

        face_lms = mp_result.face_landmarks[0]
        height, width = frame_bgr.shape[:2]
        landmarks_norm = np.array(
            [[lm.x, lm.y, lm.z] for lm in face_lms],
            dtype=np.float64,
        )
        landmarks_px = np.column_stack(
            (landmarks_norm[:, 0] * width, landmarks_norm[:, 1] * height)
        )

        return FaceDetectionResult(
            face_detected=True,
            landmarks_px=landmarks_px,
            landmarks_norm=landmarks_norm,
            brightness=brightness,
            low_light_warning=low_light,
            latency_ms=latency_ms,
        )

    @staticmethod
    def draw_landmarks(
        frame_bgr: np.ndarray,
        result: FaceDetectionResult,
        draw_eyes: bool = True,
        draw_mouth: bool = True,
        draw_pose_points: bool = True,
    ) -> np.ndarray:
        """Render eye, mouth, and key facial landmarks onto a copy of the frame."""
        annotated = frame_bgr.copy()
        if not result.face_detected or result.landmarks_px is None:
            return annotated

        lms = result.landmarks_px
        if draw_eyes:
            _draw_closed_contour(annotated, lms, LEFT_EYE_CONTOUR_IDX, color=(255, 210, 0), thickness=1)
            _draw_closed_contour(annotated, lms, RIGHT_EYE_CONTOUR_IDX, color=(255, 210, 0), thickness=1)
            for idx in LEFT_EYE_EAR_IDX + RIGHT_EYE_EAR_IDX:
                if idx < len(lms):
                    pt = tuple(np.round(lms[idx]).astype(int))
                    cv2.circle(annotated, pt, 2, (0, 255, 255), -1, lineType=cv2.LINE_AA)

        if draw_mouth:
            _draw_closed_contour(annotated, lms, OUTER_LIPS_CONTOUR_IDX, color=(0, 180, 255), thickness=1)
            _draw_closed_contour(annotated, lms, INNER_LIPS_CONTOUR_IDX, color=(0, 255, 160), thickness=1)
            for idx in MOUTH_MAR_IDX:
                if idx < len(lms):
                    pt = tuple(np.round(lms[idx]).astype(int))
                    cv2.circle(annotated, pt, 2, (0, 255, 160), -1, lineType=cv2.LINE_AA)

        if draw_pose_points:
            for idx in HEAD_POSE_IDX:
                if idx < len(lms):
                    pt = tuple(np.round(lms[idx]).astype(int))
                    cv2.circle(annotated, pt, 3, (255, 120, 60), -1, lineType=cv2.LINE_AA)

        return annotated

    def close(self) -> None:
        """Release underlying MediaPipe resources."""
        if getattr(self, "_landmarker", None) is not None:
            self._landmarker.close()
            self._landmarker = None

    def __enter__(self) -> "FaceLandmarkerDetector":
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        self.close()
