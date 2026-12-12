"""Tests for MediaPipe Face Landmarker wrapper (`src/face_detection.py`)."""

from pathlib import Path

import numpy as np
import pytest

import config
from src.face_detection import FaceLandmarkerDetector, FaceModelError


def test_missing_model_raises_clear_error(tmp_path: Path) -> None:
    missing_model = tmp_path / "missing_face_landmarker.task"
    with pytest.raises(FaceModelError, match="MediaPipe model file not found"):
        FaceLandmarkerDetector(model_path=missing_model)


def test_detector_handles_blank_frame_without_face() -> None:
    if not config.FACE_LANDMARKER_MODEL_PATH.exists():
        pytest.skip("face_landmarker.task not present")

    blank_frame = np.zeros((240, 320, 3), dtype=np.uint8)
    with FaceLandmarkerDetector(model_path=config.FACE_LANDMARKER_MODEL_PATH) as detector:
        result = detector.detect(blank_frame)
        annotated = detector.draw_landmarks(blank_frame, result)

    assert result.face_detected is False
    assert result.landmarks_px is None
    assert result.low_light_warning is True
    assert result.latency_ms >= 0.0
    assert annotated.shape == blank_frame.shape
