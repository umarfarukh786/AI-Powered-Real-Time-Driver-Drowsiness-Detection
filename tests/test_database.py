"""Unit tests for SQLite persistence (`src/database.py`) and session lifecycle."""

from pathlib import Path

import pytest

from src.database import DatabaseError, DrowsinessDatabase


def test_database_session_events_and_export(tmp_path: Path) -> None:
    db = DrowsinessDatabase(db_path=tmp_path / "test_drowsiness.db")

    session_id = db.create_session("2026-12-10T10:00:00+00:00")
    assert session_id >= 1

    ev1 = db.insert_event(
        session_id=session_id,
        timestamp="2026-12-10T10:01:00+00:00",
        event_type="YAWN_DETECTED",
        risk_score=45.0,
        severity="WARNING",
    )
    ev2 = db.insert_event(
        session_id=session_id,
        timestamp="2026-12-10T10:02:00+00:00",
        event_type="PROLONGED_EYE_CLOSURE",
        risk_score=78.5,
        severity="CRITICAL",
    )
    assert ev2 > ev1

    db.finalize_session(
        session_id=session_id,
        end_time="2026-12-10T10:05:00+00:00",
        duration=300.0,
        total_alerts=2,
        average_risk=32.5,
        maximum_risk=78.5,
        total_blinks=40,
        total_yawns=1,
    )

    session = db.get_session(session_id)
    assert session is not None
    assert session["duration"] == 300.0
    assert session["total_alerts"] == 2
    assert session["maximum_risk"] == 78.5

    filtered = db.get_events(event_type="YAWN_DETECTED", date_prefix="2026-12-10")
    assert len(filtered) == 1
    assert filtered[0]["event_type"] == "YAWN_DETECTED"

    analytics = db.get_session_analytics()
    assert analytics["total_sessions"] == 1
    assert analytics["peak_risk"] == 78.5

    csv_text = db.export_session_report_csv(session_id)
    assert "SESSION SUMMARY" in csv_text
    assert "PROLONGED_EYE_CLOSURE" in csv_text


def test_calibration_profile_persistence(tmp_path: Path) -> None:
    db = DrowsinessDatabase(db_path=tmp_path / "cal_test.db")
    pid = db.save_calibration_profile(
        baseline_ear=0.3125,
        eye_threshold=0.2344,
        calibration_date="2026-12-10T10:10:00+00:00",
        profile_name="Umar",
    )
    assert pid >= 1

    latest = db.get_latest_calibration_profile("Umar")
    assert latest is not None
    assert latest["baseline_ear"] == pytest.approx(0.3125)
    assert latest["eye_threshold"] == pytest.approx(0.2344)


def test_missing_session_export_raises_database_error(tmp_path: Path) -> None:
    db = DrowsinessDatabase(db_path=tmp_path / "missing_test.db")
    with pytest.raises(DatabaseError, match="does not exist"):
        db.export_session_report_csv(9999)


def test_session_manager_persists_video_session(tmp_path: Path) -> None:
    import time
    import cv2
    import numpy as np
    import config
    from src.session_manager import SessionManager

    if not config.FACE_LANDMARKER_MODEL_PATH.exists():
        pytest.skip("face_landmarker.task not present")

    vid_path = tmp_path / "session_sample.avi"
    writer = cv2.VideoWriter(str(vid_path), cv2.VideoWriter_fourcc(*"MJPG"), 15.0, (160, 120))
    for _ in range(10):
        writer.write(np.zeros((120, 160, 3), dtype=np.uint8))
    writer.release()

    db = DrowsinessDatabase(db_path=tmp_path / "sm.db")
    manager = SessionManager(db=db, enable_audio=False)
    try:
        manager.start(vid_path, loop_video=True)
        time.sleep(0.35)
        snap = manager.get_snapshot()
        summary = manager.stop()
        assert snap.running is True
        assert summary is not None
        assert summary["session_id"] == 1
        assert db.get_session(1) is not None
    finally:
        manager.shutdown()
