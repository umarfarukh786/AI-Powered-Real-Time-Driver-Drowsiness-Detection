"""Video capture module supporting live webcams and recorded video files on Windows."""

from __future__ import annotations

import logging
import platform
import time
from collections import deque
from dataclasses import dataclass
from pathlib import Path
from typing import Deque, Optional, Union

import cv2
import numpy as np

import config

logger = logging.getLogger(__name__)


class VideoSourceError(RuntimeError):
    """Raised when a webcam or video file cannot be opened or read."""


@dataclass(frozen=True)
class CameraInfo:
    """Metadata for a probed local camera device."""

    index: int
    backend: str
    width: int
    height: int


@dataclass
class FramePacket:
    """Container for a single captured video frame and timing metadata."""

    frame: np.ndarray
    timestamp: float
    frame_index: int
    source_fps: float
    measured_fps: float


class FPSCounter:
    """Measures rolling frames-per-second using monotonic high-resolution timestamps."""

    def __init__(self, window_size: int = 30) -> None:
        if window_size < 2:
            raise ValueError("window_size must be at least 2.")
        self._timestamps: Deque[float] = deque(maxlen=window_size)

    def tick(self, timestamp: Optional[float] = None) -> float:
        """Record a frame timestamp and return the smoothed FPS."""
        now = time.perf_counter() if timestamp is None else timestamp
        self._timestamps.append(now)
        if len(self._timestamps) < 2:
            return 0.0
        elapsed = self._timestamps[-1] - self._timestamps[0]
        if elapsed <= 0.0:
            return 0.0
        return (len(self._timestamps) - 1) / elapsed

    def reset(self) -> None:
        """Clear recorded frame timestamps."""
        self._timestamps.clear()


def _open_webcam_capture(camera_index: int) -> tuple[cv2.VideoCapture, str]:
    """Open a webcam capture device, preferring DirectShow on Windows."""
    if platform.system() == "Windows":
        cap = cv2.VideoCapture(camera_index, cv2.CAP_DSHOW)
        if cap.isOpened():
            return cap, "CAP_DSHOW"
        cap.release()

    cap = cv2.VideoCapture(camera_index)
    if cap.isOpened():
        return cap, "DEFAULT"
    cap.release()
    raise VideoSourceError(
        f"Unable to open webcam at index {camera_index}. "
        "Verify that a camera is connected, not in use by another application, "
        "and Windows camera privacy permissions are enabled."
    )


def enumerate_cameras(max_index: int = config.CAMERA_PROBE_MAX_INDEX) -> list[CameraInfo]:
    """Probe camera indices 0..max_index and return available devices."""
    available: list[CameraInfo] = []
    logging_mod = getattr(getattr(cv2, "utils", None), "logging", None)
    prev_level = None
    if logging_mod is not None and hasattr(logging_mod, "getLogLevel") and hasattr(logging_mod, "setLogLevel"):
        prev_level = logging_mod.getLogLevel()
        logging_mod.setLogLevel(getattr(logging_mod, "LOG_LEVEL_SILENT", 0))

    try:
        for idx in range(max_index + 1):
            cap: Optional[cv2.VideoCapture] = None
            try:
                cap, backend = _open_webcam_capture(idx)
                ok, frame = cap.read()
                if ok and frame is not None and frame.size > 0:
                    height, width = frame.shape[:2]
                    available.append(
                        CameraInfo(index=idx, backend=backend, width=width, height=height)
                    )
            except VideoSourceError:
                continue
            finally:
                if cap is not None:
                    cap.release()
    finally:
        if logging_mod is not None and prev_level is not None:
            logging_mod.setLogLevel(prev_level)
    return available


class VideoStream:
    """Safe, reusable video capture wrapper for live webcams and video files."""

    def __init__(
        self,
        source: Union[int, str, Path] = config.DEFAULT_CAMERA_INDEX,
        width: int = config.CAMERA_WIDTH,
        height: int = config.CAMERA_HEIGHT,
        target_fps: int = config.CAMERA_FPS,
        loop_video: bool = False,
    ) -> None:
        self.source = source
        self.width = width
        self.height = height
        self.target_fps = target_fps
        self.loop_video = loop_video

        self._cap: Optional[cv2.VideoCapture] = None
        self._backend: str = ""
        self._is_file: bool = isinstance(source, (str, Path))
        self._frame_index: int = 0
        self._consecutive_failures: int = 0
        self._fps_counter = FPSCounter()
        self._source_fps: float = float(target_fps)

    @property
    def is_opened(self) -> bool:
        """Return True if the underlying OpenCV VideoCapture is open."""
        return self._cap is not None and self._cap.isOpened()

    @property
    def is_file_source(self) -> bool:
        """Return True if reading from a video file rather than a live webcam."""
        return self._is_file

    @property
    def backend_name(self) -> str:
        """Return the OpenCV backend used to open the capture."""
        return self._backend

    def open(self) -> None:
        """Open the configured webcam or video file."""
        if self.is_opened:
            return

        if self._is_file:
            video_path = Path(self.source)
            if not video_path.exists():
                raise VideoSourceError(f"Video file not found: {video_path}")
            if not video_path.is_file():
                raise VideoSourceError(f"Video source is not a file: {video_path}")

            cap = cv2.VideoCapture(str(video_path))
            if not cap.isOpened():
                cap.release()
                raise VideoSourceError(
                    f"OpenCV could not decode video file: {video_path}"
                )
            self._cap = cap
            self._backend = "FILE"
            reported_fps = cap.get(cv2.CAP_PROP_FPS)
            self._source_fps = reported_fps if reported_fps and reported_fps > 0 else float(self.target_fps)
        else:
            camera_index = int(self.source)
            if camera_index < 0:
                raise VideoSourceError(f"Camera index must be non-negative, got {camera_index}.")
            cap, backend = _open_webcam_capture(camera_index)
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.width)
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.height)
            cap.set(cv2.CAP_PROP_FPS, self.target_fps)
            cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
            self._cap = cap
            self._backend = backend
            reported_fps = cap.get(cv2.CAP_PROP_FPS)
            self._source_fps = reported_fps if reported_fps and reported_fps > 0 else float(self.target_fps)

        self._frame_index = 0
        self._consecutive_failures = 0
        self._fps_counter.reset()
        logger.info("Opened video source %r using backend %s", self.source, self._backend)

    def read_frame(self) -> Optional[FramePacket]:
        """Read the next frame. Returns None when a non-looping video file reaches EOF."""
        if not self.is_opened or self._cap is None:
            raise VideoSourceError("Cannot read frame because video stream is not open.")

        ok, frame = self._cap.read()
        if not ok or frame is None or frame.size == 0:
            if self._is_file:
                if self.loop_video:
                    self._cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                    ok, frame = self._cap.read()
                    if ok and frame is not None and frame.size > 0:
                        self._consecutive_failures = 0
                        return self._build_packet(frame)
                return None

            self._consecutive_failures += 1
            if self._consecutive_failures >= config.CAMERA_READ_TIMEOUT_RETRIES:
                raise VideoSourceError(
                    f"Webcam {self.source} failed to return frames after "
                    f"{self._consecutive_failures} consecutive attempts."
                )
            return None

        self._consecutive_failures = 0
        return self._build_packet(frame)

    def _build_packet(self, frame: np.ndarray) -> FramePacket:
        """Attach monotonic timestamp and FPS metadata to a captured frame."""
        now = time.perf_counter()
        self._frame_index += 1
        measured_fps = self._fps_counter.tick(now)
        return FramePacket(
            frame=frame,
            timestamp=now,
            frame_index=self._frame_index,
            source_fps=self._source_fps,
            measured_fps=measured_fps,
        )

    def release(self) -> None:
        """Release the underlying OpenCV VideoCapture resource."""
        if self._cap is not None:
            self._cap.release()
            self._cap = None
            logger.info("Released video source %r", self.source)

    def __enter__(self) -> "VideoStream":
        self.open()
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        self.release()


def run_webcam_diagnostic(
    camera_index: int = config.DEFAULT_CAMERA_INDEX,
    num_frames: int = 30,
    show_window: bool = False,
) -> dict[str, object]:
    """Run a quick webcam capture diagnostic and return measured metrics."""
    captured = 0
    last_packet: Optional[FramePacket] = None

    with VideoStream(source=camera_index) as stream:
        for _ in range(num_frames):
            packet = stream.read_frame()
            if packet is None:
                continue
            captured += 1
            last_packet = packet
            if show_window:
                annotated = packet.frame.copy()
                cv2.putText(
                    annotated,
                    f"FPS: {packet.measured_fps:.1f} | Frame: {packet.frame_index}",
                    (12, 28),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.7,
                    (0, 255, 255),
                    2,
                )
                cv2.imshow("Webcam Test (Press Q to quit)", annotated)
                if cv2.waitKey(1) & 0xFF in (ord("q"), ord("Q")):
                    break

    if show_window:
        cv2.destroyAllWindows()

    if last_packet is None:
        raise VideoSourceError(
            f"Webcam {camera_index} opened but produced 0 valid frames."
        )

    height, width = last_packet.frame.shape[:2]
    return {
        "camera_index": camera_index,
        "frames_captured": captured,
        "resolution": f"{width}x{height}",
        "measured_fps": round(last_packet.measured_fps, 2),
        "backend": stream.backend_name,
    }


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Test local webcam capture.")
    parser.add_argument("--camera", type=int, default=config.DEFAULT_CAMERA_INDEX)
    parser.add_argument("--frames", type=int, default=60)
    parser.add_argument("--show", action="store_true", help="Display preview window.")
    args = parser.parse_args()

    print("Probing available cameras...")
    cameras = enumerate_cameras()
    if cameras:
        for cam in cameras:
            print(f"  Found camera {cam.index}: {cam.width}x{cam.height} ({cam.backend})")
    else:
        print("  No working cameras detected during probe.")

    try:
        result = run_webcam_diagnostic(
            camera_index=args.camera,
            num_frames=args.frames,
            show_window=args.show,
        )
        print("Webcam diagnostic passed:", result)
    except VideoSourceError as exc:
        print(f"Webcam diagnostic failed: {exc}")
        raise SystemExit(1)
