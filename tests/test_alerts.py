"""Unit tests for audio and visual alerts (`src/alerts.py`)."""

from pathlib import Path

import numpy as np

from src.alerts import AlertManager, draw_alert_overlay, ensure_alert_wav, ensure_logo_png
from src.drowsiness import DriverState


def test_assets_generation(tmp_path: Path) -> None:
    wav_path = ensure_alert_wav(tmp_path / "alert.wav")
    logo_path = ensure_logo_png(tmp_path / "logo.png")
    assert wav_path.exists() and wav_path.stat().st_size > 1000
    assert logo_path.exists() and logo_path.stat().st_size > 500


def test_alert_cooldown_and_mute_logic(tmp_path: Path, monkeypatch) -> None:
    manager = AlertManager(
        sound_path=tmp_path / "alert.wav",
        volume=0.8,
        cooldown_sec=5.0,
        muted=False,
        enable_audio=False,
    )
    play_calls = []
    monkeypatch.setattr(manager, "_play_sound", lambda: play_calls.append(1) or True)

    # Normal & warning should never trigger audio
    d_norm = manager.evaluate(DriverState.NORMAL, timestamp=1.0)
    d_warn = manager.evaluate(DriverState.WARNING, timestamp=2.0)
    assert d_norm.audio_triggered is False
    assert d_warn.visual_level == "warning"
    assert d_warn.audio_triggered is False

    # Drowsy triggers once, then respects 5s cooldown
    d1 = manager.evaluate(DriverState.DROWSY, timestamp=10.0)
    d2 = manager.evaluate(DriverState.DROWSY, timestamp=11.0)
    d3 = manager.evaluate(DriverState.DROWSY, timestamp=15.5)
    assert d1.audio_triggered is True
    assert d2.audio_triggered is False
    assert d3.audio_triggered is True
    assert len(play_calls) == 2

    # Critical repeats faster (cooldown * 0.4 = 2.0s)
    c1 = manager.evaluate(DriverState.CRITICAL, timestamp=18.0)
    assert c1.audio_triggered is True

    # Draw visual overlay smoke check
    frame = np.zeros((240, 320, 3), dtype=np.uint8)
    out = draw_alert_overlay(frame, c1, risk_score=85.0, fps=24.0, low_light_warning=True)
    assert out.shape == frame.shape
