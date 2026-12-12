"""Adapter for Ultralytics detectors: YOLOv8 / YOLOv11 / YOLOv12 and RT-DETR.

Covers both the one-stage CNN family and the transformer family of the comparison. RT-DETR is
NMS-free by design, which makes it a genuinely interesting control in the RQ3 ablation: if a
crowd-aware NMS is worth having, an end-to-end detector that needs no NMS at all should be
competitive in exactly the crowded cases where greedy NMS fails.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

from ..core.config import ModelConfig
from ..core.device import DeviceInfo, empty_cache
from ..core.logging import get_logger
from ..core.types import Detections
from .base import Detector, ModelMeta, resolve_weights

logger = get_logger(__name__)

#: In COCO-pretrained Ultralytics models, "person" is class 0.
COCO_PERSON_CLASS = 0

#: Effectively disables NMS. Ultralytics suppresses when IoU > threshold, so 1.0 never fires.
NO_NMS_IOU = 1.0


class UltralyticsDetector(Detector):
    """Wraps an Ultralytics ``YOLO`` or ``RTDETR`` model behind :class:`Detector`."""

    def __init__(self, config: ModelConfig, device_info: DeviceInfo) -> None:
        super().__init__(config, device_info)
        self.model: Any = None
        self._is_rtdetr = "rtdetr" in config.weights.lower() or "rtdetr" in config.name.lower()
        # A model fine-tuned by us is single-class (person = 0). A COCO-pretrained checkpoint
        # has 80 classes and we must filter. Decided at load time from the actual head.
        self._person_class: int | None = None

    def load(self) -> None:
        from ultralytics import RTDETR, YOLO

        weights = resolve_weights(
            self.config.weights,
            search_dirs=[Path("runs"), Path("assets"), Path("weights")],
        )

        loader = RTDETR if self._is_rtdetr else YOLO
        logger.info("Loading %s from %s", self.config.name, weights)
        self.model = loader(weights)

        # Ultralytics moves the model per-call via the `device=` argument, but doing it once
        # here avoids a device transfer inside the timed loop.
        self.model.to(self.device_info.torch_device)

        names = self.model.names or {}
        if len(names) <= 2:
            # Our own fine-tuned single-class model: everything it predicts is a person.
            self._person_class = None
            logger.debug("%s is single-class; no class filtering.", self.config.name)
        else:
            person_ids = [i for i, n in names.items() if str(n).lower() == "person"]
            self._person_class = person_ids[0] if person_ids else COCO_PERSON_CLASS
            logger.debug(
                "%s has %d classes; filtering to class %d.",
                self.config.name,
                len(names),
                self._person_class,
            )

    def unload(self) -> None:
        self.model = None
        empty_cache(self.device_info.torch_device)

    def _run(self, image: np.ndarray, iou: float, **overrides: Any) -> Detections:
        """Shared inference path for :meth:`predict` and :meth:`predict_raw`."""
        if self.model is None:
            raise RuntimeError(f"{self.config.name} used before load(); call load() first.")

        kwargs: dict[str, Any] = {
            "conf": overrides.get("conf", self.config.conf),
            "iou": iou,
            "imgsz": overrides.get("imgsz", self.config.imgsz),
            "max_det": overrides.get("max_det", self.config.max_det),
            "device": self.device_info.ultralytics_arg,
            "verbose": False,
        }
        # Only pass `half` when actually requested: recent Ultralytics emits a deprecation
        # warning for the argument on every call, which floods the log during a benchmark.
        if self.config.half and self.device_info.supports_half:
            kwargs["half"] = True
        if self._person_class is not None:
            kwargs["classes"] = [self._person_class]

        results = self.model.predict(image, **kwargs)
        if not results:
            return Detections.empty()

        boxes = results[0].boxes
        if boxes is None or len(boxes) == 0:
            return Detections.empty()

        return Detections(
            boxes=boxes.xyxy.detach().cpu().numpy(),
            scores=boxes.conf.detach().cpu().numpy(),
            # Collapse to a single class: the whole project is person-vs-background.
            labels=np.zeros(len(boxes), dtype=np.int32),
        )

    def predict(self, image: np.ndarray, **overrides: Any) -> Detections:
        # `iou` is *popped*, not read: `_run` takes it as a positional-or-keyword parameter,
        # so leaving it in **overrides too raises "got multiple values for keyword argument".
        iou = overrides.pop("iou", self.config.iou)
        return self._run(image, iou=iou, **overrides)

    def predict_raw(self, image: np.ndarray, **overrides: Any) -> Detections:
        """Return candidates with suppression disabled.

        RT-DETR is a caveat worth stating in the write-up rather than hiding: it has no NMS
        stage, so "raw" output is simply its query set. Applying an external NMS to it is
        not comparable to applying one to YOLO's dense candidates, and the ablation reports
        RT-DETR separately for that reason.
        """
        overrides.setdefault("max_det", max(self.config.max_det, 1000))
        overrides.setdefault("conf", 0.001)
        # Any caller-supplied `iou` is meaningless here — the whole point is to disable
        # suppression — so discard it rather than let it collide with NO_NMS_IOU.
        overrides.pop("iou", None)
        return self._run(image, iou=NO_NMS_IOU, **overrides)

    def predict_batch(self, images: list[np.ndarray], **overrides: Any) -> list[Detections]:
        """Genuine batched inference, which is markedly faster on a GPU."""
        if self.model is None:
            raise RuntimeError(f"{self.config.name} used before load(); call load() first.")
        if not images:
            return []

        kwargs: dict[str, Any] = {
            "conf": overrides.get("conf", self.config.conf),
            "iou": overrides.get("iou", self.config.iou),
            "imgsz": overrides.get("imgsz", self.config.imgsz),
            "max_det": overrides.get("max_det", self.config.max_det),
            "device": self.device_info.ultralytics_arg,
            "verbose": False,
        }
        # Only pass `half` when actually requested: recent Ultralytics emits a deprecation
        # warning for the argument on every call, which floods the log during a benchmark.
        if self.config.half and self.device_info.supports_half:
            kwargs["half"] = True
        if self._person_class is not None:
            kwargs["classes"] = [self._person_class]

        out: list[Detections] = []
        for result in self.model.predict(images, **kwargs):
            boxes = result.boxes
            if boxes is None or len(boxes) == 0:
                out.append(Detections.empty())
                continue
            out.append(
                Detections(
                    boxes=boxes.xyxy.detach().cpu().numpy(),
                    scores=boxes.conf.detach().cpu().numpy(),
                    labels=np.zeros(len(boxes), dtype=np.int32),
                )
            )
        return out

    def _build_meta(self) -> ModelMeta:
        n_params = None
        if self.model is not None:
            try:
                n_params = sum(p.numel() for p in self.model.model.parameters()) / 1e6
            except AttributeError:  # pragma: no cover - defensive
                logger.debug("Could not count parameters for %s", self.config.name)

        return ModelMeta(
            name=self.config.name,
            family="transformer" if self._is_rtdetr else "one-stage",
            backend="ultralytics",
            weights=self.config.weights,
            n_params_m=n_params,
            input_size=self.config.imgsz,
            notes="NMS-free end-to-end detector" if self._is_rtdetr else "",
        )
