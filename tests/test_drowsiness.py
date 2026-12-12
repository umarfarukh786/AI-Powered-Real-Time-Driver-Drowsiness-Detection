"""Unit tests for calibration, blink, PERCLOS, yawn, and risk engine (`src/calibration.py`, `src/drowsiness.py`)."""

import pytest

from src.calibration import DriverCalibrator
from src.drowsiness import (
    BlinkPerclosTracker,
    DriverState,
    DrowsinessRiskEngine,
    DrowsinessThresholds,
    YawnTracker,
)
from src.features import FrameFeatures, HeadPose


def _make_features(ear: float = 0.30, mar: float = 0.15, pitch: float = 0.0) -> FrameFeatures:
    return FrameFeatures(
        left_ear=ear,
        right_ear=ear,
        avg_ear=ear,
        mar=mar,
        head_pose=HeadPose(pitch=pitch, yaw=0.0, roll=0.0),
    )


def test_supervised_calibration_computes_personalized_threshold() -> None:
    cal = DriverCalibrator(duration_sec=2.0, min_samples=10, threshold_ratio=0.75)
    cal.start("Driver A", timestamp=0.0)
    profile = None
    for i in range(25):
        ts = i * 0.1
        # Simulate mostly open eyes (0.32) with one brief blink (0.14)
        ear = 0.14 if i == 10 else 0.32
        profile = cal.update(ear, face_detected=True, head_pitch=2.0, head_yaw=1.0, timestamp=ts)
        if profile is not None:
            break

    assert profile is not None
    assert profile.baseline_ear == pytest.approx(0.32, abs=0.01)
    assert profile.eye_threshold == pytest.approx(0.24, abs=0.01)


def test_blink_and_perclos_timestamps() -> None:
    thresholds = DrowsinessThresholds(ear_threshold=0.22, perclos_window_sec=10.0)
    tracker = BlinkPerclosTracker(thresholds)

    # 1.8s open, 0.2s closed (1 blink), 8.0s open -> ~2% PERCLOS over 10s
    t = 0.0
    for _ in range(18):
        tracker.update(0.30, t)
        t += 0.1
    for _ in range(2):
        tracker.update(0.14, t)
        t += 0.1
    for _ in range(80):
        res = tracker.update(0.30, t)
        t += 0.1

    assert res["total_blinks"] == 1
    assert res["perclos_pct"] == pytest.approx(2.0, abs=0.6)


def test_yawn_ignores_brief_mouth_movement_and_counts_sustained_yawn() -> None:
    thresholds = DrowsinessThresholds(mar_threshold=0.60, yawn_min_sec=1.2, yawn_cooldown_sec=2.0)
    tracker = YawnTracker(thresholds)

    # Brief 0.4s mouth opening (speaking) should NOT count as a yawn
    for i in range(5):
        res = tracker.update(0.75, i * 0.1)
    res = tracker.update(0.15, 0.5)
    assert res["total_yawns"] == 0

    # Sustained 1.5s wide opening SHOULD count as 1 yawn
    t = 1.0
    for _ in range(16):
        res = tracker.update(0.75, t)
        t += 0.1
    assert res["yawning_now"] is True
    assert res["total_yawns"] == 1


def test_risk_engine_handles_no_face_separately_and_recovers() -> None:
    engine = DrowsinessRiskEngine(
        thresholds=DrowsinessThresholds(perclos_window_sec=10.0),
        state_hold_sec=0.4,
    )

    # Missing face must report NO_FACE, never NORMAL
    no_face_metrics = engine.process_frame(None, face_detected=False, timestamp=0.0)
    assert no_face_metrics.state == DriverState.NO_FACE

    # Prolonged eye closure + downward nod drives score high
    t = 1.0
    last = None
    for _ in range(45):
        last = engine.process_frame(_make_features(ear=0.12, mar=0.20, pitch=22.0), face_detected=True, timestamp=t)
        t += 0.1
    assert last is not None
    assert last.risk_score >= 50.0
    assert last.state in (DriverState.DROWSY, DriverState.CRITICAL)

    # Recovery: open eyes, upright head until 10s PERCLOS window clears
    for _ in range(130):
        last = engine.process_frame(_make_features(ear=0.32, mar=0.12, pitch=0.0), face_detected=True, timestamp=t)
        t += 0.1
    assert last is not None
    assert last.risk_score < 25.0
    assert last.state == DriverState.NORMAL
