"""Device resolution that behaves the same on Apple Silicon, NVIDIA and CPU-only machines.

The whole project is developed on a Mac (MPS) and trained on Colab/Windows (CUDA), so every
entry point resolves its device through :func:`resolve_device` instead of hard-coding a string.
"""

from __future__ import annotations

import os
import platform
from dataclasses import dataclass

import torch


@dataclass(frozen=True)
class DeviceInfo:
    """A resolved compute device plus the metadata we report in the dissertation."""

    torch_device: torch.device
    #: What Ultralytics expects: "0", "cpu" or "mps".
    ultralytics_arg: str
    name: str
    backend: str
    supports_amp: bool
    supports_half: bool
    total_memory_gb: float | None

    def __str__(self) -> str:  # pragma: no cover - cosmetic
        mem = f", {self.total_memory_gb:.1f} GB" if self.total_memory_gb else ""
        return f"{self.backend.upper()} :: {self.name}{mem}"


def _cuda_info(index: int) -> DeviceInfo:
    props = torch.cuda.get_device_properties(index)
    # bf16/fp16 autocast is reliable from Volta (SM 70) onwards.
    modern = props.major >= 7
    return DeviceInfo(
        torch_device=torch.device(f"cuda:{index}"),
        ultralytics_arg=str(index),
        name=props.name,
        backend="cuda",
        supports_amp=modern,
        supports_half=modern,
        total_memory_gb=props.total_memory / 1024**3,
    )


def _mps_info() -> DeviceInfo:
    return DeviceInfo(
        torch_device=torch.device("mps"),
        ultralytics_arg="mps",
        name=f"Apple {platform.machine()} (Metal)",
        backend="mps",
        # MPS autocast is still incomplete for detection heads; fp16 weights produce NaNs
        # in torchvision's Faster R-CNN, so we keep both off and document the choice.
        supports_amp=False,
        supports_half=False,
        total_memory_gb=None,
    )


def _cpu_info() -> DeviceInfo:
    return DeviceInfo(
        torch_device=torch.device("cpu"),
        ultralytics_arg="cpu",
        name=platform.processor() or platform.machine(),
        backend="cpu",
        supports_amp=False,
        supports_half=False,
        total_memory_gb=None,
    )


def resolve_device(prefer: str | None = None) -> DeviceInfo:
    """Return the best available device, or the one explicitly requested.

    Args:
        prefer: ``None``/``"auto"`` to pick automatically, otherwise ``"cuda"``, ``"cuda:1"``,
            ``"mps"`` or ``"cpu"``. The ``PEDX_DEVICE`` environment variable acts as the
            default when *prefer* is not given, which is how the Colab notebooks force CUDA.

    Raises:
        RuntimeError: if a specific backend was requested but is unavailable. Failing loudly
            matters here -- silently training on CPU would waste hours of dissertation time.
    """
    prefer = (prefer or os.environ.get("PEDX_DEVICE") or "auto").strip().lower()

    if prefer in {"auto", ""}:
        if torch.cuda.is_available():
            return _cuda_info(0)
        if torch.backends.mps.is_available():
            return _mps_info()
        return _cpu_info()

    if prefer.startswith("cuda"):
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA requested but torch.cuda.is_available() is False.")
        index = int(prefer.split(":", 1)[1]) if ":" in prefer else 0
        if index >= torch.cuda.device_count():
            raise RuntimeError(f"CUDA device {index} requested but only {torch.cuda.device_count()} present.")
        return _cuda_info(index)

    if prefer == "mps":
        if not torch.backends.mps.is_available():
            raise RuntimeError("MPS requested but unavailable (needs macOS 12.3+ on Apple Silicon).")
        return _mps_info()

    if prefer == "cpu":
        return _cpu_info()

    raise ValueError(f"Unrecognised device string: {prefer!r}")


def synchronize(device: torch.device) -> None:
    """Block until queued GPU work finishes.

    Latency measurement is meaningless without this: both CUDA and MPS dispatch
    asynchronously, so a naive ``time.perf_counter()`` around a forward pass measures
    only the enqueue cost and reports absurd FPS numbers.
    """
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    elif device.type == "mps":
        torch.mps.synchronize()


def empty_cache(device: torch.device) -> None:
    """Release cached blocks so consecutive benchmark runs do not OOM each other."""
    if device.type == "cuda":
        torch.cuda.empty_cache()
    elif device.type == "mps":
        torch.mps.empty_cache()
