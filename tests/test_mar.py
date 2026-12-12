"""Unit tests for Mouth Aspect Ratio (MAR) (`src/features.py`)."""

import numpy as np
import pytest

from src.features import compute_mar


def test_compute_mar_closed_speaking_and_yawning() -> None:
    closed_mouth = np.array(
        [
            [0.0, 0.0],   # left corner
            [60.0, 0.0],  # right corner
            [15.0, -1.0], [15.0, 1.0],
            [30.0, -1.5], [30.0, 1.5],
            [45.0, -1.0], [45.0, 1.0],
        ]
    )
    speaking_mouth = np.array(
        [
            [0.0, 0.0],
            [56.0, 0.0],
            [14.0, -7.0], [14.0, 7.0],
            [28.0, -9.0], [28.0, 9.0],
            [42.0, -7.0], [42.0, 7.0],
        ]
    )
    yawning_mouth = np.array(
        [
            [0.0, 0.0],
            [45.0, 0.0],
            [11.0, -15.0], [11.0, 15.0],
            [22.5, -18.0], [22.5, 18.0],
            [34.0, -15.0], [34.0, 15.0],
        ]
    )

    mar_closed = compute_mar(closed_mouth)
    mar_speaking = compute_mar(speaking_mouth)
    mar_yawning = compute_mar(yawning_mouth)

    assert mar_closed < 0.1
    assert 0.2 < mar_speaking < 0.45
    assert mar_yawning > 0.65


def test_compute_mar_zero_width_returns_zero() -> None:
    assert compute_mar(np.zeros((8, 2))) == 0.0


def test_compute_mar_invalid_shape_raises_value_error() -> None:
    with pytest.raises(ValueError, match="expects shape"):
        compute_mar(np.zeros((6, 2)))
