"""The real-time pipeline: capture -> detect -> suppress -> track -> analyse -> render.

Concurrency model
-----------------
Capture runs on a background thread, inference on the main thread. This is worth doing
because ``cv2.VideoCapture.read()`` blocks on I/O — waiting for the next camera frame or a
disk read — and that wait is dead time the GPU could have spent on the previous frame.
Overlapping them is typically a 15-30% throughput gain for free.

For a **live** source the queue holds one frame and old frames are discarded, so latency
cannot accumulate: if inference takes 80 ms on a 30 FPS camera, we process the newest frame
and drop the two that arrived meanwhile. For an **offline** source nothing is dropped and the
reader blocks instead, because skipping frames would silently change the metrics.

The GIL is not a problem here: ``read()`` and the model forward pass both release it, so the
two threads genuinely overlap.
"""

from __future__ import annotations

import contextlib
import queue
import threading
import time
from collections.abc import Iterator
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from ..core.logging import get_logger
from ..core.types import Detections
from ..models.base import Detector
from ..nms import apply_nms
from ..track.bytetrack import ByteTracker, Track, TrackState
from ..track.counters import CrowdDensityMonitor, LineCounter, ZoneCounter, density_heatmap
from . import viz
from .source import FrameSource, open_source

logger = get_logger(__name__)


@dataclass
class PipelineConfig:
    """Everything that controls one real-time run."""

    conf: float = 0.35
    iou: float = 0.6
    imgsz: int = 640
    max_det: int = 300

    #: When set, the detector runs with its own NMS disabled and this variant is applied
    #: instead. This is what lets the deployed system use the crowd-aware suppression that
    #: RQ3 evaluates, rather than only measuring it offline.
    nms_variant: str | None = None
    nms_kwargs: dict[str, Any] = field(default_factory=dict)

    track: bool = True
    track_high_threshold: float = 0.5
    track_low_threshold: float = 0.1
    track_max_age: int = 30
    track_min_hits: int = 3

    show_trails: bool = True
    show_heatmap: bool = False
    show_hud: bool = True
    draw_boxes: bool = True

    crowd_alert_threshold: int = 50
    crowd_critical_threshold: int = 100

    lines: list[LineCounter] = field(default_factory=list)
    zones: list[ZoneCounter] = field(default_factory=list)

    #: Process every n-th frame. Detection is the expensive stage, and for a 30 FPS source a
    #: stride of 2 halves the load while tracking interpolates the gaps — a person does not
    #: move far in 33 ms. Above ~3 the Kalman prediction starts to drift visibly.
    frame_stride: int = 1


@dataclass
class FrameResult:
    """Everything produced for one processed frame."""

    frame_index: int
    frame: np.ndarray
    detections: Detections
    tracks: list[Track]
    stats: dict[str, Any]
    timings_ms: dict[str, float]
    events: list[tuple[int, str]] = field(default_factory=list)


class _ThreadedReader:
    """Reads frames on a background thread.

    Args:
        source: the frame source.
        drop_stale: ``True`` for live sources — keep only the newest frame. ``False`` for
            files, where the reader blocks rather than dropping.
    """

    _SENTINEL = object()

    def __init__(self, source: FrameSource, drop_stale: bool) -> None:
        self.source = source
        self.drop_stale = drop_stale
        # Depth 1 for live (newest only); a small buffer for files to smooth disk jitter.
        self.queue: queue.Queue = queue.Queue(maxsize=1 if drop_stale else 8)
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, daemon=True, name="pedx-reader")
        self.n_dropped = 0

    def start(self) -> _ThreadedReader:
        self._thread.start()
        return self

    def _run(self) -> None:
        try:
            for index, frame in self.source:
                if self._stop.is_set():
                    break

                if self.drop_stale:
                    # Evict the frame nobody consumed, then enqueue the fresh one.
                    try:
                        self.queue.get_nowait()
                        self.n_dropped += 1
                    except queue.Empty:
                        pass
                    self.queue.put((index, frame))
                else:
                    while not self._stop.is_set():
                        try:
                            self.queue.put((index, frame), timeout=0.1)
                            break
                        except queue.Full:
                            continue
        except Exception:
            logger.exception("Frame reader failed")
        finally:
            # Always signal end-of-stream, or the consumer waits forever.
            with contextlib.suppress(queue.Full):
                self.queue.put(self._SENTINEL, timeout=1.0)

    def __iter__(self) -> Iterator[tuple[int, np.ndarray]]:
        while True:
            try:
                item = self.queue.get(timeout=5.0)
            except queue.Empty:
                logger.warning("No frames for 5 s; assuming the source has stalled.")
                break
            if item is self._SENTINEL:
                break
            yield item  # type: ignore[misc]

    def stop(self) -> None:
        self._stop.set()
        # Unblock the producer if it is waiting on a full queue.
        with contextlib.suppress(queue.Empty):
            self.queue.get_nowait()
        self._thread.join(timeout=2.0)


class RealTimePipeline:
    """Runs a detector over a frame source with tracking, analytics and rendering."""

    def __init__(
        self,
        detector: Detector,
        config: PipelineConfig | None = None,
    ) -> None:
        self.detector = detector
        self.config = config or PipelineConfig()
        self.tracker: ByteTracker | None = None
        self.density = CrowdDensityMonitor(
            alert_threshold=self.config.crowd_alert_threshold,
            critical_threshold=self.config.crowd_critical_threshold,
        )
        self._latencies: list[float] = []

    def _detect(self, frame: np.ndarray) -> tuple[Detections, dict[str, float]]:
        """Run detection and (optionally) a custom NMS variant, timing each stage."""
        timings: dict[str, float] = {}
        cfg = self.config

        start = time.perf_counter()
        if cfg.nms_variant:
            # Disable the framework's NMS and apply ours to the raw candidates.
            detections = self.detector.predict_raw(
                frame, conf=cfg.conf, imgsz=cfg.imgsz, max_det=max(cfg.max_det * 4, 1000)
            )
            timings["inference"] = (time.perf_counter() - start) * 1000.0

            nms_start = time.perf_counter()
            detections, _ = apply_nms(
                detections,
                variant=cfg.nms_variant,
                iou_threshold=cfg.iou,
                max_det=cfg.max_det,
                score_threshold=cfg.conf,
                **cfg.nms_kwargs,
            )
            detections = detections.filter_by_score(cfg.conf)
            timings["nms"] = (time.perf_counter() - nms_start) * 1000.0
        else:
            detections = self.detector.predict(
                frame, conf=cfg.conf, iou=cfg.iou, imgsz=cfg.imgsz, max_det=cfg.max_det
            )
            timings["inference"] = (time.perf_counter() - start) * 1000.0
            timings["nms"] = 0.0

        return detections, timings

    def _render(
        self,
        frame: np.ndarray,
        detections: Detections,
        tracks: list[Track],
        stats: dict[str, Any],
    ) -> np.ndarray:
        cfg = self.config
        canvas = frame

        if cfg.show_heatmap and tracks:
            height, width = frame.shape[:2]
            canvas = viz.overlay_heatmap(canvas, density_heatmap(tracks, width, height))

        for zone in cfg.zones:
            canvas = viz.draw_zone(
                canvas, zone.polygon, zone.occupancy, zone.capacity, zone.name
            )

        if cfg.show_trails and tracks:
            canvas = viz.draw_trails(canvas, tracks)

        if cfg.draw_boxes:
            canvas = viz.draw_detections(canvas, detections)

        for line in cfg.lines:
            canvas = viz.draw_line_counter(
                canvas, line.start, line.end, line.count_in, line.count_out, line.name
            )

        if cfg.show_hud:
            rows: list[tuple[str, str]] = [
                ("People", str(stats.get("n_detections", 0))),
                ("Latency", f"{stats.get('latency_ms', 0.0):.0f} ms"),
            ]
            if cfg.track:
                rows.append(("Tracked", str(stats.get("n_tracks", 0))))
                rows.append(("Total seen", str(stats.get("total_identities", 0))))
            if stats.get("rate_per_second"):
                rows.append(("Flow", f"{stats['rate_per_second']:+.1f}/s"))
            if cfg.nms_variant:
                rows.append(("NMS", cfg.nms_variant))

            canvas = viz.draw_hud(
                canvas,
                rows,
                fps=stats.get("fps"),
                alert_level=str(stats.get("level", "normal")),
            )

        level = str(stats.get("level", "normal"))
        if level in {"alert", "critical"}:
            message = f"CROWD {level.upper()}: {stats.get('smoothed', 0)} people detected"
            if stats.get("surging"):
                message += f"  |  RISING {stats.get('rate_per_second', 0):+.1f}/s"
            canvas = viz.draw_alert_banner(canvas, message, level)
        elif any(z.is_over_capacity for z in cfg.zones):
            over = next(z for z in cfg.zones if z.is_over_capacity)
            canvas = viz.draw_alert_banner(
                canvas, f"ZONE '{over.name}' OVER CAPACITY: {over.occupancy}/{over.capacity}", "alert"
            )

        return canvas

    def run(
        self,
        source: str | int | FrameSource,
        max_frames: int | None = None,
        threaded: bool = True,
    ) -> Iterator[FrameResult]:
        """Process a source, yielding one :class:`FrameResult` per processed frame.

        A generator rather than a function that returns a list: the dashboard consumes
        frames as they are produced, and a 10-minute video's annotated frames would not fit
        in memory anyway.

        Args:
            source: camera index, path, URL, or an already-open :class:`FrameSource`.
            max_frames: stop after this many *processed* frames.
            threaded: overlap capture with inference. Disable to debug ordering issues.
        """
        cfg = self.config
        owns_source = not isinstance(source, FrameSource)
        frame_source = open_source(source) if owns_source else source  # type: ignore[arg-type]

        if cfg.track:
            self.tracker = ByteTracker(
                high_threshold=cfg.track_high_threshold,
                low_threshold=cfg.track_low_threshold,
                max_age=cfg.track_max_age,
                min_hits=cfg.track_min_hits,
                frame_rate=frame_source.frame_rate,
            )
        self.density.frame_rate = frame_source.frame_rate
        self.density.reset()
        self._latencies.clear()

        reader: _ThreadedReader | None = None
        iterator: Iterator[tuple[int, np.ndarray]]
        if threaded:
            reader = _ThreadedReader(frame_source, drop_stale=frame_source.is_live).start()
            iterator = iter(reader)
        else:
            iterator = iter(frame_source)

        n_processed = 0
        try:
            for frame_index, frame in iterator:
                if cfg.frame_stride > 1 and frame_index % cfg.frame_stride != 0:
                    continue
                if max_frames is not None and n_processed >= max_frames:
                    break

                loop_start = time.perf_counter()
                detections, timings = self._detect(frame)

                tracks: list[Track] = []
                if cfg.track and self.tracker is not None:
                    track_start = time.perf_counter()
                    detections = self.tracker.update(detections)
                    tracks = [
                        t
                        for t in self.tracker.tracks
                        if t.state is TrackState.CONFIRMED and t.time_since_update == 0
                    ]
                    timings["tracking"] = (time.perf_counter() - track_start) * 1000.0

                events: list[tuple[int, str]] = []
                for line in cfg.lines:
                    events.extend(line.update(tracks))
                for zone in cfg.zones:
                    zone.update(tracks, frame_index)

                crowd = self.density.update(len(detections))

                latency_ms = (time.perf_counter() - loop_start) * 1000.0
                self._latencies.append(latency_ms)
                # Rolling FPS over the last second's worth of frames, not a cumulative
                # average — the latter hides a slowdown behind a fast start.
                recent = self._latencies[-30:]
                fps = 1000.0 / float(np.mean(recent)) if recent else 0.0

                stats: dict[str, Any] = {
                    "n_detections": len(detections),
                    "n_tracks": len(tracks),
                    "total_identities": self.tracker.total_identities if self.tracker else 0,
                    "latency_ms": latency_ms,
                    "fps": fps,
                    **crowd,
                }

                render_start = time.perf_counter()
                annotated = self._render(frame, detections, tracks, stats)
                timings["render"] = (time.perf_counter() - render_start) * 1000.0
                timings["total"] = latency_ms

                n_processed += 1
                yield FrameResult(
                    frame_index=frame_index,
                    frame=annotated,
                    detections=detections,
                    tracks=tracks,
                    stats=stats,
                    timings_ms=timings,
                    events=events,
                )
        finally:
            if reader is not None:
                if reader.n_dropped:
                    logger.info(
                        "Dropped %d stale frames to hold latency (live source).",
                        reader.n_dropped,
                    )
                reader.stop()
            if owns_source:
                frame_source.release()

    #: Frames discarded from the timing summary. The first pass pays for lazy weight
    #: transfer, kernel autotuning and (on MPS) shader compilation, so it can be 40x the
    #: steady-state cost. Including it makes a short run report a p95 that describes
    #: start-up rather than throughput.
    WARMUP_FRAMES = 5

    def summary(self, exclude_warmup: bool = True) -> dict[str, float]:
        """Aggregate timing over the last run, for reporting.

        Args:
            exclude_warmup: drop the first :attr:`WARMUP_FRAMES` frames. On by default,
                because those measure start-up cost, not throughput. The raw count is still
                reported as ``n_frames_total`` so nothing is hidden.
        """
        if not self._latencies:
            return {}

        raw = np.asarray(self._latencies, dtype=np.float64)
        arr = raw
        n_skipped = 0
        # Only trim when enough frames remain for the percentiles to mean anything.
        if exclude_warmup and len(raw) > self.WARMUP_FRAMES * 2:
            arr = raw[self.WARMUP_FRAMES :]
            n_skipped = self.WARMUP_FRAMES

        return {
            "n_frames": float(len(arr)),
            "n_frames_total": float(len(raw)),
            "warmup_frames_excluded": float(n_skipped),
            "mean_latency_ms": float(arr.mean()),
            "p50_latency_ms": float(np.percentile(arr, 50)),
            "p95_latency_ms": float(np.percentile(arr, 95)),
            "mean_fps": float(1000.0 / arr.mean()),
            "p95_fps": float(1000.0 / np.percentile(arr, 95)),
        }
