"""Supervised driver-specific baseline EAR calibration and profile management."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
from typing import List, Optional

import numpy as np

import config


@dataclass(frozen=True)
class CalibrationProfile:
    """Driver-specific eye baseline and derived closure threshold."""

    profile_name: str
    baseline_ear: float
    eye_threshold: float
    calibration_date: str
    sample_count: int
    is_calibrated: bool = True


class DriverCalibrator:
    """Collects supervised alert-posture samples to compute personalized EAR thresholds."""

    def __init__(
        self,
        duration_sec: float = config.CALIBRATION_DURATION_SEC,
        min_samples: int = config.CALIBRATION_MIN_SAMPLES,
        threshold_ratio: float = config.EAR_THRESHOLD_RATIO,
    ) -> None:
        self.duration_sec = float(duration_sec)
        self.min_samples = int(min_samples)
        self.threshold_ratio = float(threshold_ratio)

        self._active: bool = False
        self._profile_name: str = "Default Driver"
        self._start_ts: Optional[float] = None
        self._samples: List[float] = []
        self._completed_profile: Optional[CalibrationProfile] = None

    @property
    def is_active(self) -> bool:
        return self._active

    @property
    def sample_count(self) -> int:
        return len(self._samples)

    def start(self, profile_name: str = "Default Driver", timestamp: Optional[float] = None) -> None:
        """Begin a supervised calibration window."""
        self._active = True
        self._profile_name = profile_name.strip() or "Default Driver"
        self._start_ts = timestamp
        self._samples = []
        self._completed_profile = None

    def cancel(self) -> None:
        """Abort an in-progress calibration."""
        self._active = False
        self._start_ts = None
        self._samples = []

    def progress(self, timestamp: float) -> float:
        """Return completion fraction in [0.0, 1.0]."""
        if not self._active or self._start_ts is None or self.duration_sec <= 0:
            return 0.0
        elapsed = max(0.0, timestamp - self._start_ts)
        return min(1.0, elapsed / self.duration_sec)

    def update(
        self,
        avg_ear: float,
        face_detected: bool,
        head_pitch: float,
        head_yaw: float,
        timestamp: float,
    ) -> Optional[CalibrationProfile]:
        """Add a frame sample during calibration if driver is forward-facing and face is visible."""
        if not self._active:
            return None

        if self._start_ts is None:
            self._start_ts = timestamp

        # Reject frames where face is missing or driver is looking far away.
        if face_detected and abs(head_pitch) <= 20.0 and abs(head_yaw) <= 25.0 and avg_ear > 0.08:
            self._samples.append(float(avg_ear))

        elapsed = timestamp - self._start_ts
        if elapsed >= self.duration_sec:
            if len(self._samples) < self.min_samples:
                # Not enough valid samples; extend calibration slightly or fail cleanly if empty.
                if len(self._samples) == 0:
                    self._active = False
                    raise ValueError(
                        "Calibration failed: no valid forward-facing face samples were captured."
                    )
            baseline = self._compute_robust_baseline(self._samples)
            threshold = self.compute_threshold(baseline, self.threshold_ratio)
            profile = CalibrationProfile(
                profile_name=self._profile_name,
                baseline_ear=round(baseline, 4),
                eye_threshold=round(threshold, 4),
                calibration_date=datetime.now(timezone.utc).isoformat(timespec="seconds"),
                sample_count=len(self._samples),
                is_calibrated=True,
            )
            self._completed_profile = profile
            self._active = False
            return profile

        return None

    @staticmethod
    def _compute_robust_baseline(samples: List[float]) -> float:
        """Compute baseline EAR using upper-75% median to ignore natural blinks during calibration."""
        arr = np.asarray(samples, dtype=np.float64)
        q25 = float(np.percentile(arr, 25))
        open_eye_samples = arr[arr >= q25]
        baseline = float(np.median(open_eye_samples))
        return float(np.clip(baseline, 0.16, 0.45))

    @staticmethod
    def compute_threshold(baseline_ear: float, threshold_ratio: float = config.EAR_THRESHOLD_RATIO) -> float:
        """Compute eye-closed threshold relative to personalized baseline EAR."""
        ratio = float(np.clip(threshold_ratio, 0.55, 0.90))
        return float(np.clip(baseline_ear * ratio, 0.12, 0.35))
