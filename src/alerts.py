"""Audio and visual alert system with cooldown, volume, mute, and sound testing."""

from __future__ import annotations

import logging
import math
import struct
import wave
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import cv2
import numpy as np

import config
from src.drowsiness import DriverState

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class AlertDecision:
    """Describes the visual and audio alert actions taken for a frame."""

    state: DriverState
    visual_level: str  # "none", "info", "warning", "drowsy", "critical"
    message: str
    audio_triggered: bool


def ensure_alert_wav(path: Path = config.ALERT_SOUND_PATH) -> Path:
    """Create a crisp dual-tone WAV alert file if it does not already exist."""
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists() and path.stat().st_size > 100:
        return path

    sample_rate = 44100
    duration_sec = 0.65
    num_samples = int(sample_rate * duration_sec)
    amplitude = 0.45

    with wave.open(str(path), "w") as wav_file:
        wav_file.setnchannels(1)
        wav_file.setsampwidth(2)
        wav_file.setframerate(sample_rate)

        frames = bytearray()
        for i in range(num_samples):
            t = i / sample_rate
            # Two-pulse chime: 880 Hz then 1175 Hz with smooth envelope
            freq = 880.0 if t < 0.30 else 1175.0
            local_t = t if t < 0.30 else (t - 0.30)
            env = math.sin(math.pi * min(1.0, local_t / 0.30))
            if 0.27 <= t <= 0.32:
                env *= 0.2
            sample = int(max(-1.0, min(1.0, amplitude * env * math.sin(2.0 * math.pi * freq * t))) * 32767)
            frames.extend(struct.pack("<h", sample))

        wav_file.writeframes(bytes(frames))
    return path


def ensure_logo_png(path: Path = config.LOGO_PATH) -> Path:
    """Generate a clean dark-navy and cyan monitoring emblem PNG if missing."""
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists() and path.stat().st_size > 100:
        return path

    size = 256
    img = np.zeros((size, size, 4), dtype=np.uint8)
    # Dark navy circular badge
    cv2.circle(img, (128, 128), 118, (35, 20, 12, 255), -1, lineType=cv2.LINE_AA)
    cv2.circle(img, (128, 128), 116, (255, 205, 56, 255), 4, lineType=cv2.LINE_AA)
    # Stylized cyan eye outline
    cv2.ellipse(img, (128, 128), (74, 38), 0, 0, 360, (255, 225, 64, 255), 5, lineType=cv2.LINE_AA)
    cv2.circle(img, (128, 128), 22, (255, 190, 30, 255), -1, lineType=cv2.LINE_AA)
    cv2.circle(img, (128, 128), 10, (25, 16, 10, 255), -1, lineType=cv2.LINE_AA)
    cv2.circle(img, (135, 121), 4, (255, 255, 255, 255), -1, lineType=cv2.LINE_AA)
    cv2.imwrite(str(path), img)
    return path


class AlertManager:
    """Manages cooldown-protected Pygame audio alerts and visual warnings."""

    def __init__(
        self,
        sound_path: Path = config.ALERT_SOUND_PATH,
        volume: float = config.DEFAULT_ALERT_VOLUME,
        cooldown_sec: float = config.DEFAULT_ALERT_COOLDOWN_SEC,
        muted: bool = False,
        enable_audio: bool = True,
    ) -> None:
        self.sound_path = ensure_alert_wav(Path(sound_path))
        self.volume = float(np.clip(volume, 0.0, 1.0))
        self.cooldown_sec = max(0.5, float(cooldown_sec))
        self.muted = bool(muted)
        self.enable_audio = bool(enable_audio)

        self._sound = None
        self._audio_available = False
        self._last_alert_ts: float = -1e9
        self._init_audio()

    def _init_audio(self) -> None:
        if not self.enable_audio:
            return
        try:
            import pygame

            if not pygame.mixer.get_init():
                pygame.mixer.init(frequency=44100, size=-16, channels=1, buffer=512)
            self._sound = pygame.mixer.Sound(str(self.sound_path))
            self._sound.set_volume(self.volume)
            self._audio_available = True
        except Exception as exc:
            logger.warning("Audio output unavailable (%s); continuing with visual alerts only.", exc)
            self._audio_available = False
            self._sound = None

    @property
    def audio_available(self) -> bool:
        return self._audio_available

    def configure(
        self,
        volume: Optional[float] = None,
        cooldown_sec: Optional[float] = None,
        muted: Optional[bool] = None,
    ) -> None:
        """Update volume, cooldown, and mute state dynamically."""
        if volume is not None:
            self.volume = float(np.clip(volume, 0.0, 1.0))
            if self._sound is not None:
                self._sound.set_volume(self.volume)
        if cooldown_sec is not None:
            self.cooldown_sec = max(0.5, float(cooldown_sec))
        if muted is not None:
            self.muted = bool(muted)

    def _play_sound(self) -> bool:
        if self.muted or not self.enable_audio:
            return False
        if not self._audio_available or self._sound is None:
            return False
        try:
            self._sound.set_volume(self.volume)
            self._sound.play()
            return True
        except Exception as exc:
            logger.warning("Failed to play alert sound: %s", exc)
            return False

    def test_sound(self) -> bool:
        """Play the alert sound immediately for Settings sound verification."""
        was_muted = self.muted
        try:
            self.muted = False
            return self._play_sound()
        finally:
            self.muted = was_muted

    def evaluate(self, state: DriverState, timestamp: float) -> AlertDecision:
        """Determine visual warning level and play cooldown-gated audio for the state."""
        if state == DriverState.NO_FACE:
            return AlertDecision(
                state=state,
                visual_level="info",
                message="No driver face detected — adjust camera or lighting.",
                audio_triggered=False,
            )
        if state == DriverState.NORMAL:
            return AlertDecision(
                state=state,
                visual_level="none",
                message="Driver alert — normal monitoring.",
                audio_triggered=False,
            )
        if state == DriverState.WARNING:
            return AlertDecision(
                state=state,
                visual_level="warning",
                message="WARNING: Early fatigue signs detected.",
                audio_triggered=False,
            )

        if state == DriverState.DROWSY:
            elapsed = timestamp - self._last_alert_ts
            triggered = False
            if elapsed >= self.cooldown_sec:
                triggered = self._play_sound()
                if triggered or self.muted or not self._audio_available:
                    # Still update cooldown timestamp to gate state alerts consistently
                    self._last_alert_ts = timestamp
            return AlertDecision(
                state=state,
                visual_level="drowsy",
                message="DROWSY ALERT: Sustained fatigue detected! Stay focused or pull over.",
                audio_triggered=triggered,
            )

        # CRITICAL: shorter repeat interval for urgent audible reminders
        critical_repeat = max(1.5, self.cooldown_sec * 0.4)
        elapsed = timestamp - self._last_alert_ts
        triggered = False
        if elapsed >= critical_repeat:
            triggered = self._play_sound()
            if triggered or self.muted or not self._audio_available:
                self._last_alert_ts = timestamp
        return AlertDecision(
            state=state,
            visual_level="critical",
            message="CRITICAL DROWSINESS: Wake up and pull over safely immediately!",
            audio_triggered=triggered,
        )

    def reset(self) -> None:
        self._last_alert_ts = -1e9

    def close(self) -> None:
        if self._sound is not None:
            try:
                self._sound.stop()
            except Exception:
                pass
            self._sound = None


def draw_alert_overlay(
    frame_bgr: np.ndarray,
    decision: AlertDecision,
    risk_score: float,
    fps: float,
    low_light_warning: bool = False,
) -> np.ndarray:
    """Draw non-blocking visual HUD status and warning banner onto the frame."""
    canvas = frame_bgr.copy()
    height, width = canvas.shape[:2]

    color_map = {
        "none": (200, 180, 30),      # Cyan/blue
        "info": (180, 140, 90),      # Steel blue
        "warning": (0, 195, 255),    # Amber
        "drowsy": (0, 115, 255),     # Orange-red
        "critical": (30, 30, 240),   # Red
    }
    accent = color_map.get(decision.visual_level, (200, 180, 30))

    # Top translucent telemetry bar
    overlay = canvas.copy()
    cv2.rectangle(overlay, (0, 0), (width, 38), (18, 12, 8), -1)
    cv2.addWeighted(overlay, 0.65, canvas, 0.35, 0, canvas)

    hud_text = f"STATUS: {decision.state.value}  |  RISK: {risk_score:.0f}/100  |  FPS: {fps:.1f}"
    cv2.putText(canvas, hud_text, (12, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.58, accent, 2, cv2.LINE_AA)

    if low_light_warning:
        cv2.putText(
            canvas,
            "LOW LIGHT",
            (max(12, width - 125), 25),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (0, 215, 255),
            2,
            cv2.LINE_AA,
        )

    if decision.visual_level in ("warning", "drowsy", "critical", "info"):
        banner = canvas.copy()
        cv2.rectangle(banner, (0, height - 44), (width, height), accent, -1)
        cv2.addWeighted(banner, 0.72, canvas, 0.28, 0, canvas)
        cv2.putText(
            canvas,
            decision.message[:68],
            (12, height - 15),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.54,
            (255, 255, 255),
            2,
            cv2.LINE_AA,
        )

    return canvas
