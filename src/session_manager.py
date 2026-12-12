"""Persistent monitoring session orchestrator for Streamlit and headless execution."""

from __future__ import annotations

import logging
import threading
import time
from collections import deque
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Deque, Dict, List, Optional, Protocol, Union

import cv2
import numpy as np

import config
from src.alerts import AlertDecision, AlertManager, draw_alert_overlay
from src.calibration import CalibrationProfile, DriverCalibrator
from src.camera import VideoSourceError, VideoStream
from src.database import DatabaseError, DrowsinessDatabase
from src.drowsiness import DriverState, DrowsinessMetrics, DrowsinessRiskEngine, DrowsinessThresholds
from src.face_detection import FaceDetectionResult, FaceLandmarkerDetector, FaceModelError
from src.features import extract_features

logger = logging.getLogger(__name__)


class DistractionDetectorHook(Protocol):
    """Optional expansion interface (e.g., future YOLO mobile-phone/seatbelt detector)."""

    def analyze(self, frame_bgr: np.ndarray) -> Dict[str, Any]:
        ...


@dataclass
class TelemetryPoint:
    """Single timestamped telemetry sample stored for live Plotly analytics."""

    elapsed_sec: float
    iso_time: str
    risk_score: float
    avg_ear: float
    perclos_pct: float
    mar: float
    blink_rate_bpm: float
    yawn_count: int
    pitch: float
    yaw: float
    roll: float
    state: str


@dataclass
class MonitoringSnapshot:
    """Thread-safe snapshot consumed by the Streamlit UI on reruns."""

    running: bool
    source_label: str
    session_id: Optional[int]
    session_start_iso: Optional[str]
    elapsed_sec: float
    fps: float
    latency_ms: float
    brightness: float
    low_light_warning: bool
    calibrating: bool
    calibration_progress: float
    active_profile: Optional[CalibrationProfile]
    metrics: DrowsinessMetrics
    alert_decision: AlertDecision
    frame_rgb: Optional[np.ndarray]
    last_error: Optional[str]
    detection_errors: int
    warning_count: int
    history: List[Dict[str, Any]]
    last_completed_session: Optional[Dict[str, Any]]


def _default_metrics() -> DrowsinessMetrics:
    return DrowsinessMetrics(
        timestamp=0.0,
        face_detected=False,
        state=DriverState.NO_FACE,
        risk_score=0.0,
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
        blink_count=0,
        blink_rate_bpm=0.0,
        yawning_now=False,
        yawn_count=0,
        head_nodding_now=False,
        head_nod_duration_sec=0.0,
    )


class SessionManager:
    """Manages persistent background video processing, calibration, alerts, and DB logging."""

    def __init__(
        self,
        db: Optional[DrowsinessDatabase] = None,
        enable_audio: bool = True,
        distraction_hook: Optional[DistractionDetectorHook] = None,
    ) -> None:
        self._lock = threading.Lock()
        self.db = db or DrowsinessDatabase()
        self.thresholds = DrowsinessThresholds()
        self.risk_engine = DrowsinessRiskEngine(thresholds=self.thresholds)
        self.calibrator = DriverCalibrator()
        self.alert_manager = AlertManager(enable_audio=enable_audio)
        self.distraction_hook = distraction_hook

        self._worker: Optional[threading.Thread] = None
        self._stop_event = threading.Event()
        self._running: bool = False
        self._source: Union[int, str, Path] = config.DEFAULT_CAMERA_INDEX
        self._source_label: str = "Camera 0"
        self._loop_video: bool = False
        self._draw_landmarks: bool = True

        self._session_id: Optional[int] = None
        self._session_start_iso: Optional[str] = None
        self._session_start_mono: float = 0.0
        self._last_error: Optional[str] = None
        self._detection_errors: int = 0

        self._latest_frame_rgb: Optional[np.ndarray] = None
        self._latest_metrics: DrowsinessMetrics = _default_metrics()
        self._latest_alert: AlertDecision = AlertDecision(
            state=DriverState.NO_FACE,
            visual_level="info",
            message="Monitoring is stopped.",
            audio_triggered=False,
        )
        self._latest_fps: float = 0.0
        self._latest_latency_ms: float = 0.0
        self._latest_brightness: float = 0.0
        self._latest_low_light: bool = False

        self._risk_sum: float = 0.0
        self._risk_samples: int = 0
        self._max_risk: float = 0.0
        self._warning_count: int = 0
        self._history: Deque[TelemetryPoint] = deque(maxlen=600)
        self._last_completed_session: Optional[Dict[str, Any]] = None
        self._active_profile: Optional[CalibrationProfile] = self._load_initial_profile()

    def _load_initial_profile(self) -> Optional[CalibrationProfile]:
        try:
            saved = self.db.get_latest_calibration_profile()
            if saved is not None:
                self.thresholds.ear_threshold = float(saved["eye_threshold"])
                return CalibrationProfile(
                    profile_name=str(saved["profile_name"]),
                    baseline_ear=float(saved["baseline_ear"]),
                    eye_threshold=float(saved["eye_threshold"]),
                    calibration_date=str(saved["calibration_date"]),
                    sample_count=0,
                    is_calibrated=True,
                )
        except DatabaseError as exc:
            logger.warning("Could not load calibration profile from DB: %s", exc)
        return None

    @property
    def is_running(self) -> bool:
        with self._lock:
            return self._running

    def update_settings(
        self,
        ear_sensitivity_ratio: Optional[float] = None,
        perclos_window_sec: Optional[float] = None,
        mar_threshold: Optional[float] = None,
        head_pitch_down_deg: Optional[float] = None,
        alert_volume: Optional[float] = None,
        alert_cooldown_sec: Optional[float] = None,
        muted: Optional[bool] = None,
        draw_landmarks: Optional[bool] = None,
    ) -> None:
        """Apply live settings safely across the running worker."""
        with self._lock:
            if ear_sensitivity_ratio is not None:
                self.calibrator.threshold_ratio = float(ear_sensitivity_ratio)
                base = (
                    self._active_profile.baseline_ear
                    if self._active_profile is not None
                    else config.DEFAULT_BASELINE_EAR
                )
                self.risk_engine.update_thresholds(
                    ear_threshold=self.calibrator.compute_threshold(base, ear_sensitivity_ratio)
                )
            if perclos_window_sec is not None:
                self.risk_engine.update_thresholds(perclos_window_sec=perclos_window_sec)
            if mar_threshold is not None:
                self.risk_engine.update_thresholds(mar_threshold=mar_threshold)
            if head_pitch_down_deg is not None:
                self.risk_engine.update_thresholds(head_pitch_down_deg=head_pitch_down_deg)
            if draw_landmarks is not None:
                self._draw_landmarks = bool(draw_landmarks)

            self.alert_manager.configure(
                volume=alert_volume,
                cooldown_sec=alert_cooldown_sec,
                muted=muted,
            )

    def start_calibration(self, profile_name: str = "Default Driver") -> None:
        """Begin supervised driver-specific baseline EAR calibration."""
        with self._lock:
            self.calibrator.start(profile_name=profile_name, timestamp=time.perf_counter())

    def select_profile(self, profile_dict: Dict[str, Any]) -> None:
        """Activate a saved driver calibration profile."""
        with self._lock:
            self.risk_engine.update_thresholds(ear_threshold=float(profile_dict["eye_threshold"]))
            self._active_profile = CalibrationProfile(
                profile_name=str(profile_dict["profile_name"]),
                baseline_ear=float(profile_dict["baseline_ear"]),
                eye_threshold=float(profile_dict["eye_threshold"]),
                calibration_date=str(profile_dict["calibration_date"]),
                sample_count=0,
                is_calibrated=True,
            )

    def start(
        self,
        source: Union[int, str, Path] = config.DEFAULT_CAMERA_INDEX,
        source_label: Optional[str] = None,
        loop_video: bool = False,
    ) -> None:
        """Start background capture and drowsiness monitoring if not already running."""
        with self._lock:
            if self._running:
                return

            self._source = source
            self._source_label = source_label or (
                Path(source).name if isinstance(source, (str, Path)) else f"Camera {source}"
            )
            self._loop_video = bool(loop_video)
            self._last_error = None
            self._detection_errors = 0
            self._stop_event.clear()

            # Validate stream & model path synchronously so UI receives immediate actionable errors
            if not config.FACE_LANDMARKER_MODEL_PATH.exists() or not config.FACE_LANDMARKER_MODEL_PATH.is_file():
                err_msg = (
                    f"MediaPipe model file not found at '{config.FACE_LANDMARKER_MODEL_PATH}'. "
                    f"Download the official model from:\n  {config.FACE_LANDMARKER_MODEL_URL}\n"
                    f"and place it at '{config.FACE_LANDMARKER_MODEL_PATH}'."
                )
                self._last_error = err_msg
                raise FaceModelError(err_msg)

            stream = VideoStream(source=source, loop_video=loop_video)
            try:
                stream.open()
            except VideoSourceError as exc:
                stream.release()
                self._last_error = str(exc)
                raise

            self.risk_engine.reset()
            self.alert_manager.reset()
            self._history.clear()
            self._risk_sum = 0.0
            self._risk_samples = 0
            self._max_risk = 0.0
            self._warning_count = 0

            self._session_start_iso = datetime.now(timezone.utc).isoformat(timespec="seconds")
            self._session_start_mono = time.perf_counter()
            try:
                self._session_id = self.db.create_session(self._session_start_iso)
            except DatabaseError as exc:
                logger.error("Failed to create SQLite session: %s", exc)
                self._session_id = None

            self._running = True
            self._worker = threading.Thread(
                target=self._run_loop,
                args=(stream,),
                daemon=True,
                name="DrowsinessMonitorWorker",
            )
            self._worker.start()

    def stop(self) -> Optional[Dict[str, Any]]:
        """Stop monitoring, release camera/model resources, and finalize session summary."""
        worker: Optional[threading.Thread]
        with self._lock:
            if not self._running and self._worker is None:
                return self._last_completed_session
            self._stop_event.set()
            worker = self._worker

        if worker is not None and worker.is_alive():
            worker.join(timeout=4.0)

        with self._lock:
            self._worker = None
            self._running = False
            summary = self._finalize_session_locked()
            return summary

    def _finalize_session_locked(self) -> Optional[Dict[str, Any]]:
        if self._session_start_iso is None:
            return self._last_completed_session

        end_iso = datetime.now(timezone.utc).isoformat(timespec="seconds")
        duration = max(0.0, time.perf_counter() - self._session_start_mono)
        avg_risk = (self._risk_sum / self._risk_samples) if self._risk_samples > 0 else 0.0
        summary = {
            "session_id": self._session_id,
            "start_time": self._session_start_iso,
            "end_time": end_iso,
            "duration": round(duration, 2),
            "total_alerts": int(self._warning_count),
            "average_risk": round(avg_risk, 2),
            "maximum_risk": round(self._max_risk, 2),
            "total_blinks": int(self.risk_engine.eye_tracker.total_blinks),
            "total_yawns": int(self.risk_engine.yawn_tracker.total_yawns),
        }

        if self._session_id is not None:
            try:
                self.db.finalize_session(
                    session_id=self._session_id,
                    end_time=end_iso,
                    duration=duration,
                    total_alerts=self._warning_count,
                    average_risk=avg_risk,
                    maximum_risk=self._max_risk,
                    total_blinks=self.risk_engine.eye_tracker.total_blinks,
                    total_yawns=self.risk_engine.yawn_tracker.total_yawns,
                )
            except DatabaseError as exc:
                logger.error("Failed to finalize SQLite session %s: %s", self._session_id, exc)

        self._last_completed_session = summary
        self._session_start_iso = None
        return summary

    def _run_loop(self, stream: VideoStream) -> None:
        detector: Optional[FaceLandmarkerDetector] = None
        try:
            detector = FaceLandmarkerDetector()
            while not self._stop_event.is_set():
                try:
                    packet = stream.read_frame()
                except VideoSourceError as exc:
                    with self._lock:
                        self._last_error = str(exc)
                    break

                if packet is None:
                    if stream.is_file_source and not self._loop_video:
                        break
                    time.sleep(0.01)
                    continue

                try:
                    det: FaceDetectionResult = detector.detect(packet.frame)
                except Exception as exc:
                    with self._lock:
                        self._detection_errors += 1
                        self._last_error = f"Landmark detection error: {exc}"
                    continue

                features = (
                    extract_features(det.landmarks_px, packet.frame.shape)
                    if det.face_detected and det.landmarks_px is not None
                    else None
                )

                with self._lock:
                    if self.calibrator.is_active:
                        try:
                            completed_profile = self.calibrator.update(
                                avg_ear=features.avg_ear if features else 0.0,
                                face_detected=det.face_detected,
                                head_pitch=features.head_pose.pitch if features else 0.0,
                                head_yaw=features.head_pose.yaw if features else 0.0,
                                timestamp=packet.timestamp,
                            )
                            if completed_profile is not None:
                                self._active_profile = completed_profile
                                self.risk_engine.update_thresholds(
                                    ear_threshold=completed_profile.eye_threshold
                                )
                                try:
                                    self.db.save_calibration_profile(
                                        baseline_ear=completed_profile.baseline_ear,
                                        eye_threshold=completed_profile.eye_threshold,
                                        calibration_date=completed_profile.calibration_date,
                                        profile_name=completed_profile.profile_name,
                                    )
                                except DatabaseError as db_exc:
                                    logger.error("Failed saving calibration profile: %s", db_exc)
                        except ValueError as cal_exc:
                            self._last_error = str(cal_exc)

                    metrics = self.risk_engine.process_frame(
                        features=features,
                        face_detected=det.face_detected,
                        timestamp=packet.timestamp,
                    )
                    decision = self.alert_manager.evaluate(metrics.state, packet.timestamp)

                    if metrics.face_detected:
                        self._risk_sum += metrics.risk_score
                        self._risk_samples += 1
                        self._max_risk = max(self._max_risk, metrics.risk_score)

                    for event_type, severity in metrics.new_events:
                        self._warning_count += 1
                        if self._session_id is not None:
                            try:
                                self.db.insert_event(
                                    session_id=self._session_id,
                                    timestamp=datetime.now(timezone.utc).isoformat(timespec="seconds"),
                                    event_type=event_type,
                                    risk_score=metrics.risk_score,
                                    severity=severity,
                                )
                            except DatabaseError as db_exc:
                                logger.error("Failed logging event %s: %s", event_type, db_exc)

                    if self.distraction_hook is not None:
                        _ = self.distraction_hook.analyze(packet.frame)

                    annotated = (
                        detector.draw_landmarks(packet.frame, det)
                        if self._draw_landmarks
                        else packet.frame
                    )
                    hud_frame = draw_alert_overlay(
                        annotated,
                        decision=decision,
                        risk_score=metrics.risk_score,
                        fps=packet.measured_fps,
                        low_light_warning=det.low_light_warning,
                    )
                    self._latest_frame_rgb = cv2.cvtColor(hud_frame, cv2.COLOR_BGR2RGB)
                    self._latest_metrics = metrics
                    self._latest_alert = decision
                    self._latest_fps = packet.measured_fps
                    self._latest_latency_ms = det.latency_ms
                    self._latest_brightness = det.brightness
                    self._latest_low_light = det.low_light_warning

                    elapsed = max(0.0, packet.timestamp - self._session_start_mono)
                    self._history.append(
                        TelemetryPoint(
                            elapsed_sec=round(elapsed, 2),
                            iso_time=datetime.now(timezone.utc).strftime("%H:%M:%S"),
                            risk_score=metrics.risk_score,
                            avg_ear=metrics.avg_ear,
                            perclos_pct=metrics.perclos_pct,
                            mar=metrics.mar,
                            blink_rate_bpm=metrics.blink_rate_bpm,
                            yawn_count=metrics.yawn_count,
                            pitch=metrics.pitch,
                            yaw=metrics.yaw,
                            roll=metrics.roll,
                            state=metrics.state.value,
                        )
                    )

                # Pace recorded video playback roughly to source FPS so UI remains smooth
                if stream.is_file_source and packet.source_fps > 0:
                    time.sleep(min(0.04, 1.0 / max(15.0, packet.source_fps)))
                else:
                    time.sleep(0.002)
        except FaceModelError as exc:
            with self._lock:
                self._last_error = str(exc)
        finally:
            stream.release()
            if detector is not None:
                detector.close()
            with self._lock:
                self._running = False
                self._finalize_session_locked()

    def get_snapshot(self) -> MonitoringSnapshot:
        """Return a consistent snapshot of live monitoring telemetry and video frame."""
        with self._lock:
            elapsed = (
                max(0.0, time.perf_counter() - self._session_start_mono)
                if self._running and self._session_start_mono > 0
                else (self._last_completed_session["duration"] if self._last_completed_session else 0.0)
            )
            cal_prog = self.calibrator.progress(time.perf_counter()) if self.calibrator.is_active else 0.0
            return MonitoringSnapshot(
                running=self._running,
                source_label=self._source_label,
                session_id=self._session_id,
                session_start_iso=self._session_start_iso,
                elapsed_sec=round(elapsed, 1),
                fps=round(self._latest_fps, 1),
                latency_ms=round(self._latest_latency_ms, 1),
                brightness=round(self._latest_brightness, 1),
                low_light_warning=self._latest_low_light,
                calibrating=self.calibrator.is_active,
                calibration_progress=cal_prog,
                active_profile=self._active_profile,
                metrics=self._latest_metrics,
                alert_decision=self._latest_alert,
                frame_rgb=self._latest_frame_rgb.copy() if self._latest_frame_rgb is not None else None,
                last_error=self._last_error,
                detection_errors=self._detection_errors,
                warning_count=self._warning_count,
                history=[asdict(pt) for pt in self._history],
                last_completed_session=dict(self._last_completed_session) if self._last_completed_session else None,
            )

    def shutdown(self) -> None:
        """Cleanly terminate worker thread and audio mixer."""
        self.stop()
        self.alert_manager.close()
