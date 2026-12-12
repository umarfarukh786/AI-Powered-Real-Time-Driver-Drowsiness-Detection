"""Temporal drowsiness detectors (Blink, PERCLOS, Yawn, Head Nod) and Risk Engine."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
from enum import Enum
from typing import Deque, List, Optional, Tuple

import numpy as np

import config
from src.features import FrameFeatures


class DriverState(str, Enum):
    """Drowsiness monitoring states."""

    NO_FACE = "NO_FACE"
    NORMAL = "NORMAL"
    WARNING = "WARNING"
    DROWSY = "DROWSY"
    CRITICAL = "CRITICAL"


@dataclass
class DrowsinessThresholds:
    """Configurable software thresholds for drowsiness detection."""

    ear_threshold: float = config.DEFAULT_BASELINE_EAR * config.EAR_THRESHOLD_RATIO
    prolonged_closure_sec: float = config.EAR_CONSECUTIVE_CLOSED_SEC
    min_blink_sec: float = config.MIN_BLINK_DURATION_SEC
    max_blink_sec: float = config.MAX_BLINK_DURATION_SEC
    perclos_window_sec: float = config.PERCLOS_WINDOW_SEC
    mar_threshold: float = config.MAR_THRESHOLD
    yawn_min_sec: float = config.YAWN_MIN_DURATION_SEC
    yawn_cooldown_sec: float = config.YAWN_COOLDOWN_SEC
    head_pitch_down_deg: float = config.HEAD_PITCH_DOWN_DEG
    head_nod_min_sec: float = config.HEAD_NOD_MIN_DURATION_SEC


@dataclass
class DrowsinessMetrics:
    """Full snapshot of live drowsiness features, events, and risk status."""

    timestamp: float
    face_detected: bool
    state: DriverState
    risk_score: float
    raw_risk_score: float
    left_ear: float
    right_ear: float
    avg_ear: float
    mar: float
    pitch: float
    yaw: float
    roll: float
    eyes_closed: bool
    eye_closure_duration_sec: float
    perclos_pct: float
    blink_count: int
    blink_rate_bpm: float
    yawning_now: bool
    yawn_count: int
    head_nodding_now: bool
    head_nod_duration_sec: float
    new_events: List[Tuple[str, str]] = field(default_factory=list)


class BlinkPerclosTracker:
    """Timestamp-based blink detector and rolling-window PERCLOS calculator."""

    def __init__(self, thresholds: DrowsinessThresholds) -> None:
        self.thresholds = thresholds
        self._last_ts: Optional[float] = None
        self._closed_start_ts: Optional[float] = None
        self._prolonged_event_emitted: bool = False
        # Rolling window entries: (timestamp, dt_sec, is_closed)
        self._history: Deque[Tuple[float, float, bool]] = deque()
        # Timestamps of completed blinks within rolling 60s window
        self._blink_timestamps: Deque[float] = deque()
        self.total_blinks: int = 0

    def reset(self) -> None:
        self._last_ts = None
        self._closed_start_ts = None
        self._prolonged_event_emitted = False
        self._history.clear()
        self._blink_timestamps.clear()
        self.total_blinks = 0

    def update(self, avg_ear: float, timestamp: float) -> dict[str, object]:
        """Update eye closure state, blink counters, and rolling PERCLOS percentage."""
        dt = 0.0 if self._last_ts is None else max(0.0, min(timestamp - self._last_ts, 1.0))
        self._last_ts = timestamp

        is_closed = avg_ear < self.thresholds.ear_threshold
        blink_detected = False
        prolonged_closure_event = False

        if dt > 0.0:
            self._history.append((timestamp, dt, is_closed))

        # Prune history older than PERCLOS window
        cutoff = timestamp - self.thresholds.perclos_window_sec
        while self._history and self._history[0][0] < cutoff:
            self._history.popleft()

        while self._blink_timestamps and self._blink_timestamps[0] < (timestamp - 60.0):
            self._blink_timestamps.popleft()

        if is_closed:
            if self._closed_start_ts is None:
                self._closed_start_ts = timestamp
                self._prolonged_event_emitted = False
            closure_duration = timestamp - self._closed_start_ts
            if closure_duration >= self.thresholds.prolonged_closure_sec and not self._prolonged_event_emitted:
                prolonged_closure_event = True
                self._prolonged_event_emitted = True
        else:
            if self._closed_start_ts is not None:
                closed_dur = timestamp - self._closed_start_ts
                if self.thresholds.min_blink_sec <= closed_dur <= self.thresholds.max_blink_sec:
                    self.total_blinks += 1
                    self._blink_timestamps.append(timestamp)
                    blink_detected = True
            self._closed_start_ts = None
            self._prolonged_event_emitted = False
            closure_duration = 0.0

        total_dt = sum(item[1] for item in self._history)
        closed_dt = sum(item[1] for item in self._history if item[2])
        perclos_pct = (closed_dt / total_dt) * 100.0 if total_dt > 0.0 else 0.0

        return {
            "eyes_closed": is_closed,
            "closure_duration_sec": closure_duration,
            "perclos_pct": perclos_pct,
            "blink_detected": blink_detected,
            "prolonged_closure_event": prolonged_closure_event,
            "blink_rate_bpm": float(len(self._blink_timestamps)),
            "total_blinks": self.total_blinks,
        }

    def pause(self, timestamp: float) -> None:
        """Pause closure timer when face is temporarily lost without creating false blinks."""
        self._last_ts = timestamp
        self._closed_start_ts = None
        self._prolonged_event_emitted = False


class YawnTracker:
    """Detects sustained yawning via MAR duration and cooldown filtering."""

    def __init__(self, thresholds: DrowsinessThresholds) -> None:
        self.thresholds = thresholds
        self._mouth_open_start_ts: Optional[float] = None
        self._event_emitted_for_open: bool = False
        self._last_yawn_ts: float = -1e9
        self._recent_yawn_timestamps: Deque[float] = deque()
        self.total_yawns: int = 0

    def reset(self) -> None:
        self._mouth_open_start_ts = None
        self._event_emitted_for_open = False
        self._last_yawn_ts = -1e9
        self._recent_yawn_timestamps.clear()
        self.total_yawns = 0

    def update(self, mar: float, timestamp: float) -> dict[str, object]:
        """Update yawning state; count yawn only after sustained high MAR."""
        while self._recent_yawn_timestamps and self._recent_yawn_timestamps[0] < (timestamp - 180.0):
            self._recent_yawn_timestamps.popleft()

        mouth_wide_open = mar >= self.thresholds.mar_threshold
        yawn_detected = False
        yawning_now = False
        open_duration = 0.0

        if mouth_wide_open:
            if self._mouth_open_start_ts is None:
                self._mouth_open_start_ts = timestamp
                self._event_emitted_for_open = False

            open_duration = timestamp - self._mouth_open_start_ts
            if open_duration >= self.thresholds.yawn_min_sec:
                yawning_now = True
                cooldown_ok = (timestamp - self._last_yawn_ts) >= self.thresholds.yawn_cooldown_sec
                if not self._event_emitted_for_open and cooldown_ok:
                    self.total_yawns += 1
                    self._last_yawn_ts = timestamp
                    self._recent_yawn_timestamps.append(timestamp)
                    self._event_emitted_for_open = True
                    yawn_detected = True
        else:
            self._mouth_open_start_ts = None
            self._event_emitted_for_open = False

        return {
            "yawning_now": yawning_now,
            "yawn_detected": yawn_detected,
            "open_duration_sec": open_duration,
            "recent_yawn_count": len(self._recent_yawn_timestamps),
            "total_yawns": self.total_yawns,
        }

    def pause(self) -> None:
        self._mouth_open_start_ts = None
        self._event_emitted_for_open = False


class HeadPoseTracker:
    """Detects sustained downward head tilt / nodding while ignoring quick glances."""

    def __init__(self, thresholds: DrowsinessThresholds) -> None:
        self.thresholds = thresholds
        self._down_start_ts: Optional[float] = None
        self._nod_event_emitted: bool = False

    def reset(self) -> None:
        self._down_start_ts = None
        self._nod_event_emitted = False

    def update(self, pitch: float, timestamp: float) -> dict[str, object]:
        is_tilted_down = pitch >= self.thresholds.head_pitch_down_deg
        nodding_now = False
        nod_event = False
        down_duration = 0.0

        if is_tilted_down:
            if self._down_start_ts is None:
                self._down_start_ts = timestamp
                self._nod_event_emitted = False
            down_duration = timestamp - self._down_start_ts
            if down_duration >= self.thresholds.head_nod_min_sec:
                nodding_now = True
                if not self._nod_event_emitted:
                    nod_event = True
                    self._nod_event_emitted = True
        else:
            self._down_start_ts = None
            self._nod_event_emitted = False

        return {
            "head_nodding_now": nodding_now,
            "head_nod_event": nod_event,
            "head_nod_duration_sec": down_duration,
        }

    def pause(self) -> None:
        self._down_start_ts = None
        self._nod_event_emitted = False


class SequenceFeatureBuffer:
    """Rolling time-series feature buffer prepared for future LSTM fatigue models."""

    def __init__(self, max_steps: int = 90) -> None:
        self.max_steps = max_steps
        self._buffer: Deque[np.ndarray] = deque(maxlen=max_steps)

    def append(self, features: FrameFeatures, perclos_pct: float) -> None:
        vec = np.append(features.to_feature_vector(), np.float32(perclos_pct))
        self._buffer.append(vec)

    def as_array(self) -> np.ndarray:
        """Return array of shape (T, 8) for downstream sequence classifiers."""
        if not self._buffer:
            return np.zeros((0, 8), dtype=np.float32)
        return np.stack(list(self._buffer), axis=0)

    def clear(self) -> None:
        self._buffer.clear()


class DrowsinessRiskEngine:
    """Rule-based temporal risk scoring engine with smoothing and hysteresis."""

    def __init__(
        self,
        thresholds: Optional[DrowsinessThresholds] = None,
        smoothing_alpha: float = 0.28,
        state_hold_sec: float = 0.75,
    ) -> None:
        self.thresholds = thresholds or DrowsinessThresholds()
        self.smoothing_alpha = float(smoothing_alpha)
        self.state_hold_sec = float(state_hold_sec)

        self.eye_tracker = BlinkPerclosTracker(self.thresholds)
        self.yawn_tracker = YawnTracker(self.thresholds)
        self.head_tracker = HeadPoseTracker(self.thresholds)
        self.sequence_buffer = SequenceFeatureBuffer()

        self._smoothed_risk: float = 0.0
        self._current_state: DriverState = DriverState.NORMAL
        self._pending_state: Optional[DriverState] = None
        self._pending_since_ts: float = 0.0

    def update_thresholds(self, **kwargs: float) -> None:
        """Update configurable thresholds dynamically from settings or calibration."""
        for key, value in kwargs.items():
            if hasattr(self.thresholds, key):
                setattr(self.thresholds, key, float(value))

    def reset(self) -> None:
        """Reset all trackers and smoothed risk score for a new session."""
        self.eye_tracker.reset()
        self.yawn_tracker.reset()
        self.head_tracker.reset()
        self.sequence_buffer.clear()
        self._smoothed_risk = 0.0
        self._current_state = DriverState.NORMAL
        self._pending_state = None
        self._pending_since_ts = 0.0

    def process_frame(
        self,
        features: Optional[FrameFeatures],
        face_detected: bool,
        timestamp: float,
    ) -> DrowsinessMetrics:
        """Compute updated drowsiness metrics, risk score, and discrete state."""
        if not face_detected or features is None:
            self.eye_tracker.pause(timestamp)
            self.yawn_tracker.pause()
            self.head_tracker.pause()
            self._pending_state = None
            return DrowsinessMetrics(
                timestamp=timestamp,
                face_detected=False,
                state=DriverState.NO_FACE,
                risk_score=round(self._smoothed_risk, 1),
                raw_risk_score=0.0,
                left_ear=0.0,
                right_ear=0.0,
                avg_ear=0.0,
                mar=0.0,
                pitch=0.0,
                yaw=0.0,
                roll=0.0,
                eyes_closed=False,
                eye_closure_duration_sec=0.0,
                perclos_pct=0.0,
                blink_count=self.eye_tracker.total_blinks,
                blink_rate_bpm=0.0,
                yawning_now=False,
                yawn_count=self.yawn_tracker.total_yawns,
                head_nodding_now=False,
                head_nod_duration_sec=0.0,
                new_events=[],
            )

        eye_info = self.eye_tracker.update(features.avg_ear, timestamp)
        yawn_info = self.yawn_tracker.update(features.mar, timestamp)
        head_info = self.head_tracker.update(features.head_pose.pitch, timestamp)
        self.sequence_buffer.append(features, float(eye_info["perclos_pct"]))

        raw_risk = self._compute_raw_risk(eye_info, yawn_info, head_info)

        # Asymmetric smoothing: react faster to rising drowsiness than recovery
        alpha = self.smoothing_alpha if raw_risk >= self._smoothed_risk else self.smoothing_alpha * 0.65
        self._smoothed_risk = float(np.clip((1.0 - alpha) * self._smoothed_risk + alpha * raw_risk, 0.0, 100.0))

        # Recovery boost when all primary indicators are normal and eyes are clearly open
        if (
            not eye_info["eyes_closed"]
            and not yawn_info["yawning_now"]
            and not head_info["head_nodding_now"]
            and raw_risk < 15.0
        ):
            self._smoothed_risk = max(0.0, self._smoothed_risk - 1.5)

        prev_state = self._current_state
        new_state = self._update_state_with_hysteresis(self._smoothed_risk, timestamp)

        events: List[Tuple[str, str]] = []
        if eye_info["prolonged_closure_event"]:
            events.append(("PROLONGED_EYE_CLOSURE", new_state.value))
        if yawn_info["yawn_detected"]:
            events.append(("YAWN_DETECTED", new_state.value))
        if head_info["head_nod_event"]:
            events.append(("HEAD_NODDING", new_state.value))
        if new_state != prev_state and new_state in (DriverState.WARNING, DriverState.DROWSY, DriverState.CRITICAL):
            events.append((f"STATE_{new_state.value}", new_state.value))

        return DrowsinessMetrics(
            timestamp=timestamp,
            face_detected=True,
            state=new_state,
            risk_score=round(self._smoothed_risk, 1),
            raw_risk_score=round(raw_risk, 1),
            left_ear=round(features.left_ear, 4),
            right_ear=round(features.right_ear, 4),
            avg_ear=round(features.avg_ear, 4),
            mar=round(features.mar, 4),
            pitch=features.head_pose.pitch,
            yaw=features.head_pose.yaw,
            roll=features.head_pose.roll,
            eyes_closed=bool(eye_info["eyes_closed"]),
            eye_closure_duration_sec=round(float(eye_info["closure_duration_sec"]), 2),
            perclos_pct=round(float(eye_info["perclos_pct"]), 1),
            blink_count=int(eye_info["total_blinks"]),
            blink_rate_bpm=float(eye_info["blink_rate_bpm"]),
            yawning_now=bool(yawn_info["yawning_now"]),
            yawn_count=int(yawn_info["total_yawns"]),
            head_nodding_now=bool(head_info["head_nodding_now"]),
            head_nod_duration_sec=round(float(head_info["head_nod_duration_sec"]), 2),
            new_events=events,
        )

    def _compute_raw_risk(
        self,
        eye_info: dict[str, object],
        yawn_info: dict[str, object],
        head_info: dict[str, object],
    ) -> float:
        """Combine weighted indicators without double-counting correlated eye-closure signals."""
        closure_dur = float(eye_info["closure_duration_sec"])
        perclos_pct = float(eye_info["perclos_pct"])

        # Eye closure sub-scores (0..1 each)
        # Prolonged closure ramps to 1.0 around 2.5s; ignore brief normal blinks (<0.45s)
        if closure_dur <= self.thresholds.max_blink_sec:
            closure_norm = 0.0
        else:
            closure_norm = min(1.0, (closure_dur - self.thresholds.max_blink_sec) / max(0.5, self.thresholds.prolonged_closure_sec))

        perclos_norm = min(1.0, max(0.0, (perclos_pct - 8.0) / 32.0))

        # Avoid double-counting: take dominant eye signal plus a capped 25% contribution from the secondary signal
        dominant_eye = max(closure_norm, perclos_norm)
        secondary_eye = min(closure_norm, perclos_norm)
        eye_component = min(1.0, dominant_eye + 0.25 * secondary_eye) * 55.0  # Max 55 points

        # Yawning contribution (max 22 points)
        yawn_now_score = 1.0 if yawn_info["yawning_now"] else 0.0
        recent_yawns = int(yawn_info["recent_yawn_count"])
        yawn_freq_score = min(1.0, recent_yawns / 3.0)
        yawn_component = max(yawn_now_score * 0.75, yawn_freq_score) * 22.0

        # Head nodding contribution (max 18 points)
        nod_dur = float(head_info["head_nod_duration_sec"])
        if nod_dur < self.thresholds.head_nod_min_sec:
            head_norm = 0.0
        else:
            head_norm = min(1.0, nod_dur / (self.thresholds.head_nod_min_sec + 1.5))
        head_component = head_norm * 18.0

        # Unusual blink rate contribution (max 5 points): rapid fluttering (> 32 bpm)
        bpm = float(eye_info["blink_rate_bpm"])
        blink_norm = min(1.0, max(0.0, (bpm - 30.0) / 15.0))
        blink_component = blink_norm * 5.0

        return float(np.clip(eye_component + yawn_component + head_component + blink_component, 0.0, 100.0))

    @staticmethod
    def score_to_state(score: float) -> DriverState:
        """Map numeric risk score (0..100) to software risk category."""
        if score <= config.RISK_NORMAL_MAX:
            return DriverState.NORMAL
        if score <= config.RISK_WARNING_MAX:
            return DriverState.WARNING
        if score <= config.RISK_DROWSY_MAX:
            return DriverState.DROWSY
        return DriverState.CRITICAL

    def _update_state_with_hysteresis(self, score: float, timestamp: float) -> DriverState:
        """Prevent rapid state oscillation using a short dwell buffer and recovery hysteresis."""
        candidate = self.score_to_state(score)
        if candidate == self._current_state:
            self._pending_state = None
            return self._current_state

        # Hysteresis band (3 points) when recovering downward so boundary jitter doesn't flicker
        order = [DriverState.NORMAL, DriverState.WARNING, DriverState.DROWSY, DriverState.CRITICAL]
        if order.index(candidate) < order.index(self._current_state):
            upper_bounds = {
                DriverState.NORMAL: config.RISK_NORMAL_MAX - 3.0,
                DriverState.WARNING: config.RISK_WARNING_MAX - 3.0,
                DriverState.DROWSY: config.RISK_DROWSY_MAX - 3.0,
            }
            if score > upper_bounds.get(candidate, 100.0):
                self._pending_state = None
                return self._current_state

        if self._pending_state != candidate:
            self._pending_state = candidate
            self._pending_since_ts = timestamp
            return self._current_state

        # Allow immediate escalation to CRITICAL when score >= 82, otherwise wait state_hold_sec
        hold = 0.0 if (candidate == DriverState.CRITICAL and score >= 82.0) else self.state_hold_sec
        if (timestamp - self._pending_since_ts) >= hold:
            self._current_state = candidate
            self._pending_state = None
        return self._current_state
