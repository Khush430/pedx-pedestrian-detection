"""The uniform detector interface.

Every model in the comparison — YOLO, RT-DETR, Faster R-CNN — is wrapped so that the
evaluators, the NMS ablation and the real-time pipeline all talk to one API. Without this,
a "fair comparison" quietly becomes a comparison of three frameworks' default post-processing.

The interface has two prediction paths, and the distinction is the whole reason it exists:

* :meth:`Detector.predict` — normal inference, framework NMS applied. Used for deployment
  and for the accuracy/latency benchmark.
* :meth:`Detector.predict_raw` — inference with suppression **disabled**, returning the full
  candidate set. This is what RQ3 needs: to compare NMS algorithms, every algorithm must be
  fed identical candidates.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from ..core.config import ModelConfig
from ..core.device import DeviceInfo
from ..core.types import Detections


@dataclass
class ModelMeta:
    """Descriptive facts about a detector, reported in the comparison table."""

    name: str
    family: str  # "one-stage" | "two-stage" | "transformer"
    backend: str
    weights: str
    n_params_m: float | None = None
    input_size: int = 640
    notes: str = ""


class Detector(ABC):
    """Base class for every detector in the benchmark."""

    def __init__(self, config: ModelConfig, device_info: DeviceInfo) -> None:
        self.config = config
        self.device_info = device_info
        self._meta: ModelMeta | None = None

    # ---- construction -------------------------------------------------------------

    @abstractmethod
    def load(self) -> None:
        """Build the network and move it to the target device.

        Called explicitly rather than in ``__init__`` so that a benchmark can construct all
        model wrappers cheaply, then load them one at a time and free each before the next.
        Loading five detectors simultaneously will exhaust memory on a laptop GPU.
        """

    @abstractmethod
    def unload(self) -> None:
        """Release weights and clear the device cache."""

    # ---- inference ----------------------------------------------------------------

    @abstractmethod
    def predict(self, image: np.ndarray, **overrides: Any) -> Detections:
        """Detect pedestrians in one BGR image, with the framework's own NMS applied.

        Args:
            image: ``(H, W, 3)`` uint8 array in **BGR** order (OpenCV's convention — the
                whole project standardises on it so video frames need no conversion).
            **overrides: per-call overrides for ``conf``, ``iou``, ``max_det``, ``imgsz``.

        Returns:
            Detections in absolute pixel coordinates of the *input* image, single class.
        """

    @abstractmethod
    def predict_raw(self, image: np.ndarray, **overrides: Any) -> Detections:
        """Detect with suppression effectively disabled, returning all candidates.

        The returned set will contain heavy duplication — that is the point. Feeding it to
        :func:`pedx.nms.apply_nms` isolates the effect of the suppression algorithm from
        every other difference between models.
        """

    def predict_batch(self, images: list[np.ndarray], **overrides: Any) -> list[Detections]:
        """Detect over a list of images.

        The default implementation loops. Subclasses override it where the framework offers
        genuine batching, which matters for throughput benchmarks on a GPU.
        """
        return [self.predict(image, **overrides) for image in images]

    # ---- metadata -----------------------------------------------------------------

    @property
    def meta(self) -> ModelMeta:
        if self._meta is None:
            self._meta = self._build_meta()
        return self._meta

    @abstractmethod
    def _build_meta(self) -> ModelMeta:
        """Populate :class:`ModelMeta`, including parameter count once weights are loaded."""

    @property
    def name(self) -> str:
        return self.config.name

    def __enter__(self) -> Detector:
        self.load()
        return self

    def __exit__(self, *exc: object) -> None:
        self.unload()

    def __repr__(self) -> str:  # pragma: no cover - cosmetic
        return f"{type(self).__name__}(name={self.config.name!r}, device={self.device_info.backend})"


def resolve_weights(weights: str, search_dirs: list[Path] | None = None) -> str:
    """Resolve a weights reference to something the backend can load.

    Accepts, in order of preference: an existing path; a filename found in one of
    *search_dirs*; or a bare identifier, which is passed through untouched so Ultralytics
    can download it or torchvision can look it up as an architecture name.
    """
    path = Path(weights)
    if path.exists():
        return str(path)

    for directory in search_dirs or []:
        candidate = directory / weights
        if candidate.exists():
            return str(candidate)

    return weights
