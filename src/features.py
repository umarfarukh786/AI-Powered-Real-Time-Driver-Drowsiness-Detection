"""Facial geometric feature extraction: EAR, MAR, and 3D head pose estimation."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Tuple

import cv2
import numpy as np

from src.face_detection import (
    HEAD_POSE_IDX,
    LEFT_EYE_EAR_IDX,
    MOUTH_MAR_IDX,
    RIGHT_EYE_EAR_IDX,
)

# Canonical 3D facial model points (in mm) aligned to OpenCV image axes:
# +X = image right, +Y = image down, +Z = deeper away from camera relative to nose tip.
_MODEL_3D_POINTS = np.array(
    [
        [0.0, 0.0, 0.0],        # Nose tip (1)
        [0.0, 63.6, 12.5],      # Chin (152)
        [-43.3, -32.7, 26.0],   # Image-left eye outer corner (33)
        [43.3, -32.7, 26.0],    # Image-right eye outer corner (263)
        [-28.9, 28.9, 24.1],    # Image-left mouth corner (61)
        [28.9, 28.9, 24.1],     # Image-right mouth corner (291)
    ],
    dtype=np.float64,
)


@dataclass(frozen=True)
class HeadPose:
    """Estimated 3D head orientation in degrees.

    Conventions:
    - pitch > 0: head tilted downward (nodding down)
    - yaw > 0: head turned toward image-right
    - roll > 0: clockwise tilt in image plane
    """

    pitch: float
    yaw: float
    roll: float


@dataclass(frozen=True)
class FrameFeatures:
    """Per-frame facial features extracted from MediaPipe landmarks."""

    left_ear: float
    right_ear: float
    avg_ear: float
    mar: float
    head_pose: HeadPose

    def to_feature_vector(self) -> np.ndarray:
        """Return a numeric feature vector suitable for time-series/LSTM pipelines."""
        return np.array(
            [
                self.left_ear,
                self.right_ear,
                self.avg_ear,
                self.mar,
                self.head_pose.pitch,
                self.head_pose.yaw,
                self.head_pose.roll,
            ],
            dtype=np.float32,
        )


def _euclidean(p1: np.ndarray, p2: np.ndarray) -> float:
    """Return Euclidean distance between two 2D points."""
    return float(np.linalg.norm(np.asarray(p1, dtype=np.float64) - np.asarray(p2, dtype=np.float64)))


def compute_ear(eye_points: np.ndarray) -> float:
    """Calculate Eye Aspect Ratio (EAR) from 6 ordered (x, y) eye landmarks.

    Order: [outer_corner, upper_1, upper_2, inner_corner, lower_2, lower_1]
    EAR = (||p2 - p6|| + ||p3 - p5||) / (2.0 * ||p1 - p4||)
    """
    pts = np.asarray(eye_points, dtype=np.float64)
    if pts.shape != (6, 2):
        raise ValueError(f"compute_ear expects shape (6, 2), got {pts.shape}.")

    horizontal = _euclidean(pts[0], pts[3])
    if horizontal <= 1e-6:
        return 0.0

    vertical_1 = _euclidean(pts[1], pts[5])
    vertical_2 = _euclidean(pts[2], pts[4])
    return float((vertical_1 + vertical_2) / (2.0 * horizontal))


def compute_eye_aspects(landmarks_px: np.ndarray) -> Tuple[float, float, float]:
    """Return (left_ear, right_ear, avg_ear) from full face landmarks."""
    left_ear = compute_ear(landmarks_px[list(LEFT_EYE_EAR_IDX)])
    right_ear = compute_ear(landmarks_px[list(RIGHT_EYE_EAR_IDX)])
    avg_ear = 0.5 * (left_ear + right_ear)
    return left_ear, right_ear, float(avg_ear)


def compute_mar(mouth_points: np.ndarray) -> float:
    """Calculate Mouth Aspect Ratio (MAR) from 8 inner-lip (x, y) landmarks.

    Order: [left_corner, right_corner, upper_1, lower_1, upper_2, lower_2, upper_3, lower_3]
    MAR = (||u1 - l1|| + ||u2 - l2|| + ||u3 - l3||) / (3.0 * ||left - right||)
    """
    pts = np.asarray(mouth_points, dtype=np.float64)
    if pts.shape != (8, 2):
        raise ValueError(f"compute_mar expects shape (8, 2), got {pts.shape}.")

    width = _euclidean(pts[0], pts[1])
    if width <= 1e-6:
        return 0.0

    v1 = _euclidean(pts[2], pts[3])
    v2 = _euclidean(pts[4], pts[5])
    v3 = _euclidean(pts[6], pts[7])
    return float((v1 + v2 + v3) / (3.0 * width))


def _rotation_matrix_to_euler_deg(rot_mat: np.ndarray) -> tuple[float, float, float]:
    """Convert a 3x3 rotation matrix (XYZ Euler) to (pitch, yaw, roll) in degrees."""
    sy = math.sqrt(rot_mat[0, 0] ** 2 + rot_mat[1, 0] ** 2)
    singular = sy < 1e-6

    if not singular:
        x_rad = math.atan2(rot_mat[2, 1], rot_mat[2, 2])
        y_rad = math.atan2(-rot_mat[2, 0], sy)
        z_rad = math.atan2(rot_mat[1, 0], rot_mat[0, 0])
    else:
        x_rad = math.atan2(-rot_mat[1, 2], rot_mat[1, 1])
        y_rad = math.atan2(-rot_mat[2, 0], sy)
        z_rad = 0.0

    return math.degrees(x_rad), math.degrees(y_rad), math.degrees(z_rad)


def estimate_head_pose(landmarks_px: np.ndarray, frame_shape: tuple[int, ...]) -> HeadPose:
    """Estimate head pitch, yaw, and roll (in degrees) via solvePnP."""
    height, width = frame_shape[:2]
    image_points = np.asarray(landmarks_px[list(HEAD_POSE_IDX)], dtype=np.float64)

    focal_length = float(width)
    center = (width / 2.0, height / 2.0)
    camera_matrix = np.array(
        [
            [focal_length, 0.0, center[0]],
            [0.0, focal_length, center[1]],
            [0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )
    dist_coeffs = np.zeros((4, 1), dtype=np.float64)

    success, rvec, _tvec = cv2.solvePnP(
        _MODEL_3D_POINTS,
        image_points,
        camera_matrix,
        dist_coeffs,
        flags=cv2.SOLVEPNP_ITERATIVE,
    )
    if not success:
        return HeadPose(pitch=0.0, yaw=0.0, roll=0.0)

    rot_mat, _ = cv2.Rodrigues(rvec)
    raw_pitch, yaw, roll = _rotation_matrix_to_euler_deg(rot_mat)
    # In our +Y-down camera coordinates, tilting the head downward rotates around +X negatively.
    # Negate raw_pitch so downward nodding is positive.
    pitch = -raw_pitch
    return HeadPose(pitch=round(pitch, 2), yaw=round(yaw, 2), roll=round(roll, 2))


def extract_features(landmarks_px: np.ndarray, frame_shape: tuple[int, ...]) -> FrameFeatures:
    """Extract EAR, MAR, and head pose metrics from MediaPipe pixel landmarks."""
    left_ear, right_ear, avg_ear = compute_eye_aspects(landmarks_px)
    mar = compute_mar(landmarks_px[list(MOUTH_MAR_IDX)])
    head_pose = estimate_head_pose(landmarks_px, frame_shape)
    return FrameFeatures(
        left_ear=left_ear,
        right_ear=right_ear,
        avg_ear=avg_ear,
        mar=mar,
        head_pose=head_pose,
    )
