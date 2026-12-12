"""Tests for the video capture module (`src/camera.py`)."""

from pathlib import Path

import cv2
import numpy as np
import pytest

from src.camera import FPSCounter, VideoSourceError, VideoStream


def _create_sample_video(path: Path, num_frames: int = 10, width: int = 160, height: int = 120) -> None:
    """Write a small synthetic video file using OpenCV for deterministic testing."""
    fourcc = cv2.VideoWriter_fourcc(*"MJPG")
    writer = cv2.VideoWriter(str(path), fourcc, 15.0, (width, height))
    assert writer.isOpened(), "Failed to initialize OpenCV VideoWriter for test video."
    try:
        for i in range(num_frames):
            frame = np.full((height, width, 3), fill_value=(i * 20) % 255, dtype=np.uint8)
            writer.write(frame)
    finally:
        writer.release()


def test_fps_counter_computes_positive_fps() -> None:
    counter = FPSCounter(window_size=5)
    assert counter.tick(1.0) == 0.0
    fps = counter.tick(1.05)
    assert fps == pytest.approx(20.0, rel=1e-3)
    fps = counter.tick(1.10)
    assert fps == pytest.approx(20.0, rel=1e-3)


def test_video_stream_reads_recorded_file_and_releases(tmp_path: Path) -> None:
    video_path = tmp_path / "sample.avi"
    _create_sample_video(video_path, num_frames=8)

    with VideoStream(source=video_path, loop_video=False) as stream:
        assert stream.is_opened
        assert stream.is_file_source
        frames = []
        while True:
            packet = stream.read_frame()
            if packet is None:
                break
            frames.append(packet)

    assert not stream.is_opened
    assert len(frames) == 8
    assert frames[0].frame.shape == (120, 160, 3)
    assert frames[-1].frame_index == 8


def test_video_stream_loops_video_file(tmp_path: Path) -> None:
    video_path = tmp_path / "loop.avi"
    _create_sample_video(video_path, num_frames=4)

    with VideoStream(source=video_path, loop_video=True) as stream:
        packets = [stream.read_frame() for _ in range(7)]

    assert all(p is not None for p in packets)


def test_video_stream_missing_file_raises_error(tmp_path: Path) -> None:
    missing = tmp_path / "does_not_exist.mp4"
    stream = VideoStream(source=missing)
    with pytest.raises(VideoSourceError, match="Video file not found"):
        stream.open()


def test_video_stream_negative_camera_index_raises_error() -> None:
    stream = VideoStream(source=-1)
    with pytest.raises(VideoSourceError, match="non-negative"):
        stream.open()


def test_read_before_open_raises_error() -> None:
    stream = VideoStream(source=0)
    with pytest.raises(VideoSourceError, match="not open"):
        stream.read_frame()
