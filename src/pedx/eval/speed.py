"""Latency and throughput measurement.

"Real-time" is a claim that has to survive scrutiny in a viva, so this module is deliberately
strict about the four things that make most reported FPS figures meaningless:

1. **Asynchronous dispatch.** CUDA and MPS queue work and return immediately. Timing a
   forward pass without a device synchronise measures the enqueue cost and yields
   impossible numbers. Every measurement here brackets with
   :func:`pedx.core.device.synchronize`.
2. **Warm-up.** The first few passes pay for kernel autotuning, lazy weight transfer and
   (on MPS) shader compilation. Those iterations are run and discarded.
3. **Mean-only reporting.** A pedestrian-safety system is judged by its worst frames, not its
   average. We report p50, p90, p95, p99 and max as well as the mean.
4. **Stage attribution.** End-to-end latency includes pre-processing, the network, and NMS.
   In crowded scenes NMS is *not* negligible — it is quadratic in candidate count — so it is
   timed separately. This directly supports RQ3: a crowd-aware NMS that improves MR^-2 is
   only useful if its extra cost is affordable.
"""

from __future__ import annotations

import platform
import statistics
import time
from collections.abc import Callable
from dataclasses import asdict, dataclass, field
from typing import Any

import numpy as np
import torch

from ..core.device import DeviceInfo, empty_cache, synchronize
from ..core.logging import get_logger

logger = get_logger(__name__)


@dataclass
class LatencyStats:
    """Latency distribution in milliseconds, plus derived throughput."""

    n: int
    mean_ms: float
    std_ms: float
    p50_ms: float
    p90_ms: float
    p95_ms: float
    p99_ms: float
    min_ms: float
    max_ms: float

    @property
    def fps(self) -> float:
        """Throughput implied by the *median*, not the mean.

        The median is the honest single-number summary of a latency distribution with a
        long right tail, which is what an inference loop always has.
        """
        return 1000.0 / self.p50_ms if self.p50_ms > 0 else float("inf")

    @property
    def worst_case_fps(self) -> float:
        """Throughput at p95 — the figure a safety argument should quote."""
        return 1000.0 / self.p95_ms if self.p95_ms > 0 else float("inf")

    @classmethod
    def from_samples(cls, samples_ms: list[float]) -> LatencyStats:
        if not samples_ms:
            raise ValueError("Cannot compute latency statistics from zero samples.")
        arr = np.asarray(samples_ms, dtype=np.float64)
        return cls(
            n=len(arr),
            mean_ms=float(arr.mean()),
            std_ms=float(arr.std(ddof=1)) if len(arr) > 1 else 0.0,
            p50_ms=float(np.percentile(arr, 50)),
            p90_ms=float(np.percentile(arr, 90)),
            p95_ms=float(np.percentile(arr, 95)),
            p99_ms=float(np.percentile(arr, 99)),
            min_ms=float(arr.min()),
            max_ms=float(arr.max()),
        )

    def to_dict(self) -> dict[str, float]:
        return {**asdict(self), "fps": self.fps, "worst_case_fps": self.worst_case_fps}


@dataclass
class SpeedReport:
    """Complete timing result for one model configuration."""

    model_name: str
    device: str
    imgsz: int
    batch_size: int
    end_to_end: LatencyStats
    stages: dict[str, LatencyStats] = field(default_factory=dict)
    hardware: dict[str, Any] = field(default_factory=dict)
    n_params_m: float | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "model_name": self.model_name,
            "device": self.device,
            "imgsz": self.imgsz,
            "batch_size": self.batch_size,
            "n_params_m": self.n_params_m,
            "end_to_end": self.end_to_end.to_dict(),
            "stages": {k: v.to_dict() for k, v in self.stages.items()},
            "hardware": self.hardware,
        }


def hardware_fingerprint(device_info: DeviceInfo) -> dict[str, Any]:
    """Record what the benchmark ran on.

    Latency numbers are meaningless without this, and it is the first thing an examiner
    will ask about a claimed frame rate.
    """
    return {
        "device": str(device_info),
        "backend": device_info.backend,
        "device_name": device_info.name,
        "platform": platform.platform(),
        "processor": platform.processor() or platform.machine(),
        "python": platform.python_version(),
        "torch": torch.__version__,
        "total_memory_gb": device_info.total_memory_gb,
    }


def time_callable(
    fn: Callable[[], Any],
    device_info: DeviceInfo,
    n_warmup: int = 10,
    n_runs: int = 100,
    label: str = "op",
) -> LatencyStats:
    """Time *fn* properly: warm up, synchronise, then measure each call individually.

    Args:
        fn: zero-argument callable to time.
        device_info: used to pick the right synchronisation primitive.
        n_warmup: discarded iterations.
        n_runs: measured iterations.
        label: name for log output.
    """
    if n_runs < 1:
        raise ValueError("n_runs must be >= 1")

    torch_device = device_info.torch_device

    logger.debug("Warming up %s for %d iterations...", label, n_warmup)
    for _ in range(n_warmup):
        fn()
    synchronize(torch_device)
    empty_cache(torch_device)

    samples: list[float] = []
    for _ in range(n_runs):
        start = time.perf_counter()
        fn()
        synchronize(torch_device)  # the critical line
        samples.append((time.perf_counter() - start) * 1000.0)

    stats = LatencyStats.from_samples(samples)
    logger.debug(
        "%s: %.2f ms median (%.1f FPS), p95 %.2f ms", label, stats.p50_ms, stats.fps, stats.p95_ms
    )
    return stats


def benchmark_nms_variants(
    candidate_sets: list[tuple[np.ndarray, np.ndarray]],
    variants: list[str],
    iou_threshold: float = 0.65,
    n_repeats: int = 5,
) -> dict[str, LatencyStats]:
    """Time each NMS variant on the same real candidate sets.

    NMS runs on CPU in NumPy here, so no device synchronisation is needed — but the *input*
    must be real. Timing NMS on synthetic non-overlapping boxes is meaningless, because cost
    is driven by cluster structure: dense, mutually-overlapping candidates are the expensive
    case and the only one that matters for this project.

    Args:
        candidate_sets: ``(boxes, scores)`` pairs captured from actual crowded images.
        variants: keys of :data:`pedx.nms.NMS_VARIANTS`.
        iou_threshold: threshold passed to every variant, for a fair comparison.
        n_repeats: passes over the whole candidate collection.

    Returns:
        Variant name -> per-image latency statistics.
    """
    from ..core.types import Detections
    from ..nms import apply_nms

    out: dict[str, LatencyStats] = {}

    for variant in variants:
        samples: list[float] = []
        for _ in range(n_repeats):
            for boxes, scores in candidate_sets:
                dets = Detections(
                    boxes=boxes, scores=scores, labels=np.zeros(len(boxes), np.int32)
                )
                start = time.perf_counter()
                apply_nms(dets, variant=variant, iou_threshold=iou_threshold)
                samples.append((time.perf_counter() - start) * 1000.0)

        if samples:
            out[variant] = LatencyStats.from_samples(samples)
            logger.info(
                "NMS %-20s %.3f ms/image (p95 %.3f)",
                variant,
                out[variant].p50_ms,
                out[variant].p95_ms,
            )

    return out


def count_parameters(model: torch.nn.Module) -> float:
    """Trainable parameter count in millions."""
    return sum(p.numel() for p in model.parameters() if p.requires_grad) / 1e6


def summarise_speed_table(reports: list[SpeedReport]) -> list[dict[str, Any]]:
    """Flatten speed reports into rows for a results table."""
    rows: list[dict[str, Any]] = []
    for report in reports:
        rows.append(
            {
                "Model": report.model_name,
                "Params (M)": f"{report.n_params_m:.1f}" if report.n_params_m else "-",
                "Image size": report.imgsz,
                "Latency p50 (ms)": f"{report.end_to_end.p50_ms:.1f}",
                "Latency p95 (ms)": f"{report.end_to_end.p95_ms:.1f}",
                "FPS (p50)": f"{report.end_to_end.fps:.1f}",
                "FPS (p95)": f"{report.end_to_end.worst_case_fps:.1f}",
                "Real-time (>25 FPS)": "yes" if report.end_to_end.worst_case_fps >= 25 else "no",
            }
        )
    return rows


def geometric_mean(values: list[float]) -> float:
    """Geometric mean, the correct average for ratios and speedups."""
    clean = [v for v in values if v > 0 and np.isfinite(v)]
    return float(statistics.geometric_mean(clean)) if clean else float("nan")
