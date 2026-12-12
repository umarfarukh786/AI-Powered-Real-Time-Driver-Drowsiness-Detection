"""Unit tests for Eye Aspect Ratio (EAR) and head pose estimation (`src/features.py`)."""

import math

import cv2
import numpy as np
import pytest

from src.face_detection import HEAD_POSE_IDX
from src.features import _MODEL_3D_POINTS, compute_ear, compute_eye_aspects, estimate_head_pose


def test_compute_ear_open_vs_closed_eye() -> None:
    open_eye = np.array(
        [
            [0.0, 0.0],
            [10.0, -8.0],
            [20.0, -8.0],
            [30.0, 0.0],
            [20.0, 8.0],
            [10.0, 8.0],
        ]
    )
    closed_eye = np.array(
        [
            [0.0, 0.0],
            [10.0, -1.0],
            [20.0, -1.0],
            [30.0, 0.0],
            [20.0, 1.0],
            [10.0, 1.0],
        ]
    )

    ear_open = compute_ear(open_eye)
    ear_closed = compute_ear(closed_eye)

    assert ear_open == pytest.approx((16.0 + 16.0) / (2.0 * 30.0), rel=1e-5)
    assert ear_closed == pytest.approx((2.0 + 2.0) / (2.0 * 30.0), rel=1e-5)
    assert ear_open > 0.4
    assert ear_closed < 0.1


def test_compute_ear_zero_horizontal_returns_zero() -> None:
    degenerate = np.zeros((6, 2), dtype=np.float64)
    assert compute_ear(degenerate) == 0.0


def test_compute_ear_invalid_shape_raises_value_error() -> None:
    with pytest.raises(ValueError, match="expects shape"):
        compute_ear(np.zeros((5, 2)))


def test_compute_eye_aspects_averages_left_and_right() -> None:
    landmarks = np.zeros((478, 2), dtype=np.float64)
    # Left eye open (~0.33)
    landmarks[[33, 160, 158, 133, 153, 144]] = [
        [100, 100], [110, 95], [120, 95], [130, 100], [120, 105], [110, 105]
    ]
    # Right eye wider (~0.50)
    landmarks[[362, 385, 387, 263, 373, 380]] = [
        [200, 100], [210, 92.5], [220, 92.5], [230, 100], [220, 107.5], [210, 107.5]
    ]

    left, right, avg = compute_eye_aspects(landmarks)
    assert left == pytest.approx(1 / 3, rel=1e-5)
    assert right == pytest.approx(0.5, rel=1e-5)
    assert avg == pytest.approx(0.5 * (left + right), rel=1e-5)


def test_estimate_head_pose_detects_downward_pitch() -> None:
    width, height = 640, 480
    camera_matrix = np.array(
        [[width, 0.0, width / 2.0], [0.0, width, height / 2.0], [0.0, 0.0, 1.0]],
        dtype=np.float64,
    )
    # Simulate a 25-degree downward head pitch (negative rotation about +X)
    angle = math.radians(-25.0)
    rot_x = np.array(
        [
            [1.0, 0.0, 0.0],
            [0.0, math.cos(angle), -math.sin(angle)],
            [0.0, math.sin(angle), math.cos(angle)],
        ]
    )
    rvec, _ = cv2.Rodrigues(rot_x)
    tvec = np.array([[0.0], [0.0], [500.0]])
    proj, _ = cv2.projectPoints(_MODEL_3D_POINTS, rvec, tvec, camera_matrix, np.zeros((4, 1)))

    landmarks = np.zeros((478, 2), dtype=np.float64)
    landmarks[list(HEAD_POSE_IDX)] = proj.reshape(-1, 2)

    pose = estimate_head_pose(landmarks, (height, width, 3))
    assert pose.pitch == pytest.approx(25.0, abs=1.5)
    assert abs(pose.yaw) < 2.0
    assert abs(pose.roll) < 2.0
