"""Construct detectors from configuration."""

from __future__ import annotations

from ..core.config import ModelConfig
from ..core.device import DeviceInfo, resolve_device
from ..core.logging import get_logger
from .base import Detector
from .torchvision_adapter import TorchvisionDetector
from .ultralytics_adapter import UltralyticsDetector

logger = get_logger(__name__)

BACKENDS: dict[str, type[Detector]] = {
    "ultralytics": UltralyticsDetector,
    "torchvision": TorchvisionDetector,
}


def build_detector(
    config: ModelConfig,
    device_info: DeviceInfo | None = None,
    load: bool = True,
) -> Detector:
    """Instantiate the detector described by *config*.

    Args:
        config: model configuration.
        device_info: target device; resolved automatically when omitted.
        load: build the network immediately. Pass ``False`` to construct many wrappers
            cheaply and load them one at a time — necessary on a laptop GPU, where holding
            every model in the benchmark resident at once will not fit.

    Raises:
        ValueError: on an unknown backend.
    """
    if config.backend not in BACKENDS:
        raise ValueError(
            f"Unknown backend {config.backend!r} for model {config.name!r}. "
            f"Available: {sorted(BACKENDS)}"
        )

    device_info = device_info or resolve_device()
    detector = BACKENDS[config.backend](config, device_info)

    if load:
        detector.load()
        meta = detector.meta
        logger.info(
            "Built %s (%s, %s) with %s parameters",
            meta.name,
            meta.family,
            meta.backend,
            f"{meta.n_params_m:.1f}M" if meta.n_params_m else "unknown",
        )

    return detector


def build_from_name(
    name: str,
    device: str | None = None,
    imgsz: int = 640,
    conf: float = 0.25,
    iou: float = 0.65,
    max_det: int = 300,
) -> Detector:
    """Convenience builder for ad-hoc use, e.g. ``pedx detect --model yolo11s.pt``.

    Infers the backend from the name: anything in torchvision's supported list uses
    torchvision, everything else goes to Ultralytics (which can also download by name).
    """
    from .torchvision_adapter import SUPPORTED as TV_SUPPORTED

    backend = "torchvision" if name in TV_SUPPORTED else "ultralytics"
    config = ModelConfig(
        name=name,
        backend=backend,
        weights=name,
        imgsz=imgsz,
        conf=conf,
        iou=iou,
        max_det=max_det,
    )
    return build_detector(config, resolve_device(device))
