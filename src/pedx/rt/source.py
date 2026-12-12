"""Frame sources: webcam, video file, image directory, RTSP stream.

The important distinction is between **live** and **offline** sources, because they demand
opposite behaviour when inference cannot keep up:

* A *live* source (camera, RTSP) must **drop** stale frames. Queueing them adds latency that
  grows without bound, and a surveillance display showing a ten-second-old crowd is worse
  than useless.
* An *offline* source (file, directory) must **process every** frame, or the measured metrics
  refer to a subset of the video nobody can identify.

:attr:`FrameSource.is_live` carries that distinction so the pipeline can honour it, rather
than applying one policy to both and being wrong half the time.
"""

from __future__ import annotations

import time
from abc import ABC, abstractmethod
from collections.abc import Iterator
from pathlib import Path

import cv2
import numpy as np

from ..core.logging import get_logger

logger = get_logger(__name__)

VIDEO_SUFFIXES = {".mp4", ".avi", ".mov", ".mkv", ".webm", ".m4v", ".mpg", ".mpeg"}
IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}


class FrameSource(ABC):
    """A source of BGR frames."""

    @abstractmethod
    def __iter__(self) -> Iterator[tuple[int, np.ndarray]]:
        """Yield ``(frame_index, bgr_frame)``."""

    @abstractmethod
    def release(self) -> None:
        """Free the underlying handle."""

    @property
    @abstractmethod
    def is_live(self) -> bool:
        """``True`` for real-time sources where dropping stale frames is correct."""

    @property
    def frame_rate(self) -> float:
        return 30.0

    @property
    def size(self) -> tuple[int, int]:
        """``(width, height)``, or ``(0, 0)`` if not yet known."""
        return (0, 0)

    @property
    def n_frames(self) -> int | None:
        """Total frames if known, else ``None`` (live streams have no length)."""
        return None

    def __enter__(self) -> FrameSource:
        return self

    def __exit__(self, *exc: object) -> None:
        self.release()


class VideoSource(FrameSource):
    """Webcam, video file or RTSP stream, via OpenCV."""

    def __init__(self, source: str | int, target_fps: float | None = None) -> None:
        """
        Args:
            source: camera index (``0``), file path, or a stream URL.
            target_fps: throttle iteration to this rate. Only meaningful for files —
                replaying a 25 FPS video as fast as the disk allows makes a live demo
                look wrong and makes tracking behave differently, since the Kalman filter
                assumes a real time step.
        """
        self.source = source
        self.target_fps = target_fps

        self._is_stream = isinstance(source, int) or (
            isinstance(source, str) and source.isdigit()
        )
        self._is_url = isinstance(source, str) and "://" in source

        handle: str | int = int(source) if self._is_stream else source
        self.cap = cv2.VideoCapture(handle)

        if not self.cap.isOpened():
            hint = (
                "For a webcam, check camera permissions (macOS: System Settings > Privacy "
                "& Security > Camera) and that no other app holds the device."
                if self._is_stream
                else f"Check the path exists and the codec is supported: {source}"
            )
            raise RuntimeError(f"Could not open video source {source!r}. {hint}")

        if self._is_stream:
            # Keep the driver buffer shallow so reads return the newest frame.
            self.cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)

        self._fps = float(self.cap.get(cv2.CAP_PROP_FPS)) or 30.0
        self._width = int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        self._height = int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        self._count = int(self.cap.get(cv2.CAP_PROP_FRAME_COUNT))

        logger.info(
            "Opened %s: %dx%d @ %.1f FPS%s",
            source,
            self._width,
            self._height,
            self._fps,
            f", {self._count} frames" if self._count > 0 else " (live)",
        )

    def __iter__(self) -> Iterator[tuple[int, np.ndarray]]:
        index = 0
        interval = 1.0 / self.target_fps if self.target_fps else 0.0
        next_deadline = time.perf_counter()

        while True:
            ok, frame = self.cap.read()
            if not ok or frame is None:
                break

            if interval > 0:
                now = time.perf_counter()
                if now < next_deadline:
                    time.sleep(next_deadline - now)
                next_deadline = max(next_deadline + interval, time.perf_counter())

            yield index, frame
            index += 1

    def release(self) -> None:
        if self.cap is not None:
            self.cap.release()

    @property
    def is_live(self) -> bool:
        return self._is_stream or self._is_url

    @property
    def frame_rate(self) -> float:
        return self._fps

    @property
    def size(self) -> tuple[int, int]:
        return (self._width, self._height)

    @property
    def n_frames(self) -> int | None:
        return self._count if self._count > 0 else None


class ImageDirectorySource(FrameSource):
    """A sorted directory of images, treated as a sequence.

    This is how MOT sequences are stored, so the same pipeline evaluates MOT data and plays
    back video without a separate code path.
    """

    def __init__(self, directory: str | Path, frame_rate: float = 30.0) -> None:
        self.directory = Path(directory)
        if not self.directory.is_dir():
            raise NotADirectoryError(f"{self.directory} is not a directory.")

        self.paths = sorted(
            p for p in self.directory.iterdir() if p.suffix.lower() in IMAGE_SUFFIXES
        )
        if not self.paths:
            raise FileNotFoundError(f"No images found in {self.directory}.")

        self._frame_rate = frame_rate
        first = cv2.imread(str(self.paths[0]))
        if first is None:
            raise RuntimeError(f"Could not decode {self.paths[0]}.")
        self._height, self._width = first.shape[:2]

        logger.info(
            "Opened image directory %s: %d frames at %dx%d",
            self.directory,
            len(self.paths),
            self._width,
            self._height,
        )

    def __iter__(self) -> Iterator[tuple[int, np.ndarray]]:
        for index, path in enumerate(self.paths):
            frame = cv2.imread(str(path))
            if frame is None:
                logger.warning("Skipping undecodable image %s", path)
                continue
            yield index, frame

    def release(self) -> None:
        return None

    @property
    def is_live(self) -> bool:
        return False

    @property
    def frame_rate(self) -> float:
        return self._frame_rate

    @property
    def size(self) -> tuple[int, int]:
        return (self._width, self._height)

    @property
    def n_frames(self) -> int | None:
        return len(self.paths)


def open_source(source: str | int, target_fps: float | None = None) -> FrameSource:
    """Open whatever *source* refers to, choosing the right implementation.

    Accepts a camera index (``0`` or ``"0"``), a video file, an image directory, or a
    stream URL.
    """
    if isinstance(source, int) or (isinstance(source, str) and source.isdigit()):
        return VideoSource(int(source))

    text = str(source)
    if "://" in text:
        return VideoSource(text)

    path = Path(text)
    if path.is_dir():
        return ImageDirectorySource(path, frame_rate=target_fps or 30.0)
    if not path.exists():
        raise FileNotFoundError(f"Source not found: {path}")
    if path.suffix.lower() in IMAGE_SUFFIXES:
        # A single still: wrap its parent-less self as a one-frame sequence.
        return SingleImageSource(path)
    if path.suffix.lower() not in VIDEO_SUFFIXES:
        logger.warning("Unrecognised extension %s; trying OpenCV anyway.", path.suffix)

    return VideoSource(str(path), target_fps=target_fps)


class SingleImageSource(FrameSource):
    """One still image, so ``pedx detect --source photo.jpg`` works."""

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        frame = cv2.imread(str(self.path))
        if frame is None:
            raise RuntimeError(f"Could not decode image {self.path}.")
        self.frame = frame
        self._height, self._width = frame.shape[:2]

    def __iter__(self) -> Iterator[tuple[int, np.ndarray]]:
        yield 0, self.frame

    def release(self) -> None:
        return None

    @property
    def is_live(self) -> bool:
        return False

    @property
    def size(self) -> tuple[int, int]:
        return (self._width, self._height)

    @property
    def n_frames(self) -> int | None:
        return 1
