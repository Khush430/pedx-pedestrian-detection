"""Adapter for torchvision two-stage and SSD detectors.

Provides the **two-stage** arm of the comparison (Faster R-CNN, RetinaNet, FCOS, SSD). These
are slower than YOLO but historically more accurate on small objects, and the dissertation's
accuracy/latency Pareto argument is far weaker without a two-stage point on the plot.

Faster R-CNN also matters for RQ3 for a structural reason: it applies NMS *twice* — once in
the RPN to pick proposals, and once per class on the final boxes. In a crowd, the RPN stage
can discard a genuine person before the detection head ever sees them, so its failure is
harder to fix by changing only the final suppression. That asymmetry is a finding, not a
nuisance, and is worth reporting.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import torch

from ..core.config import ModelConfig
from ..core.device import DeviceInfo, empty_cache
from ..core.logging import get_logger
from ..core.types import Detections
from .base import Detector, ModelMeta

logger = get_logger(__name__)

#: In torchvision's COCO models the label indices are 1-based, so "person" is 1, not 0.
COCO_PERSON_LABEL = 1

#: Architecture name -> (builder attribute, default weights enum name).
SUPPORTED: dict[str, tuple[str, str]] = {
    "fasterrcnn_resnet50_fpn_v2": ("fasterrcnn_resnet50_fpn_v2", "DEFAULT"),
    "fasterrcnn_resnet50_fpn": ("fasterrcnn_resnet50_fpn", "DEFAULT"),
    "fasterrcnn_mobilenet_v3_large_fpn": ("fasterrcnn_mobilenet_v3_large_fpn", "DEFAULT"),
    "retinanet_resnet50_fpn_v2": ("retinanet_resnet50_fpn_v2", "DEFAULT"),
    "fcos_resnet50_fpn": ("fcos_resnet50_fpn", "DEFAULT"),
    "ssd300_vgg16": ("ssd300_vgg16", "DEFAULT"),
    "ssdlite320_mobilenet_v3_large": ("ssdlite320_mobilenet_v3_large", "DEFAULT"),
}

FAMILY: dict[str, str] = {
    "fasterrcnn": "two-stage",
    "retinanet": "one-stage",
    "fcos": "one-stage",
    "ssd": "one-stage",
    "ssdlite": "one-stage",
}


class TorchvisionDetector(Detector):
    """Wraps a torchvision detection model behind :class:`Detector`."""

    def __init__(self, config: ModelConfig, device_info: DeviceInfo) -> None:
        super().__init__(config, device_info)
        self.model: torch.nn.Module | None = None
        self._num_classes: int = 91  # COCO default in torchvision

    def load(self) -> None:
        import torchvision.models.detection as tvd

        arch = self.config.weights
        if arch not in SUPPORTED:
            raise ValueError(
                f"Unsupported torchvision architecture {arch!r}. "
                f"Choose one of: {sorted(SUPPORTED)}"
            )

        builder_name, weights_enum = SUPPORTED[arch]
        builder = getattr(tvd, builder_name)

        custom = self.config.extra.get("checkpoint")
        if custom:
            # Our own fine-tuned single-class model: 2 classes (background + person).
            logger.info("Loading %s with fine-tuned weights from %s", arch, custom)
            self._num_classes = int(self.config.extra.get("num_classes", 2))
            self.model = builder(weights=None, num_classes=self._num_classes)
            state = torch.load(custom, map_location="cpu", weights_only=True)
            self.model.load_state_dict(state.get("model", state))
        else:
            logger.info("Loading %s with COCO-pretrained weights", arch)
            self.model = builder(weights=weights_enum)
            self._num_classes = 91

        # Widen the detection budget: torchvision defaults to 100 boxes per image, which is
        # below the person count of a single crowded CrowdHuman frame.
        self._configure_postprocessing(
            score_thresh=self.config.conf,
            nms_thresh=self.config.iou,
            detections_per_img=self.config.max_det,
        )

        self.model.eval().to(self.device_info.torch_device)

    def _configure_postprocessing(
        self,
        score_thresh: float,
        nms_thresh: float,
        detections_per_img: int,
    ) -> None:
        """Set post-processing thresholds across the differing torchvision APIs.

        Faster R-CNN and RetinaNet expose these on ``roi_heads`` / ``head`` respectively, and
        SSD on the model itself. Setting attributes defensively keeps one adapter working
        across all of them.
        """
        model = self.model
        if model is None:
            return

        roi_heads = getattr(model, "roi_heads", None)
        if roi_heads is not None:  # Faster R-CNN
            roi_heads.score_thresh = score_thresh
            roi_heads.nms_thresh = nms_thresh
            roi_heads.detections_per_img = detections_per_img
            return

        for attr, value in (
            ("score_thresh", score_thresh),
            ("nms_thresh", nms_thresh),
            ("detections_per_img", detections_per_img),
            ("topk_candidates", max(detections_per_img * 4, 1000)),
        ):
            if hasattr(model, attr):
                setattr(model, attr, value)

    def unload(self) -> None:
        self.model = None
        empty_cache(self.device_info.torch_device)

    def _to_tensor(self, image: np.ndarray) -> torch.Tensor:
        """BGR uint8 HWC -> RGB float CHW in ``[0, 1]``.

        torchvision detectors normalise internally using their own ImageNet statistics and
        resize according to their own transform, so we must **not** pre-resize or
        pre-normalise here — doing so double-transforms the input and quietly costs accuracy.
        """
        rgb = np.ascontiguousarray(image[:, :, ::-1])
        tensor = torch.from_numpy(rgb).permute(2, 0, 1).float().div_(255.0)
        return tensor.to(self.device_info.torch_device)

    @torch.inference_mode()
    def _run(self, image: np.ndarray, nms_thresh: float, **overrides: Any) -> Detections:
        if self.model is None:
            raise RuntimeError(f"{self.config.name} used before load(); call load() first.")

        self._configure_postprocessing(
            score_thresh=overrides.get("conf", self.config.conf),
            nms_thresh=nms_thresh,
            detections_per_img=overrides.get("max_det", self.config.max_det),
        )

        output = self.model([self._to_tensor(image)])[0]

        boxes = output["boxes"].detach().cpu().numpy()
        scores = output["scores"].detach().cpu().numpy()
        labels = output["labels"].detach().cpu().numpy()

        if len(boxes) == 0:
            return Detections.empty()

        # Fine-tuned single-class models use label 1 for person too (0 is background).
        keep = labels == COCO_PERSON_LABEL
        if not np.any(keep):
            return Detections.empty()

        return Detections(
            boxes=boxes[keep],
            scores=scores[keep],
            labels=np.zeros(int(keep.sum()), dtype=np.int32),
        )

    def predict(self, image: np.ndarray, **overrides: Any) -> Detections:
        # Popped, not read: leaving `iou` in **overrides lets it be silently absorbed and
        # ignored by `_run`, which is how a mismatched threshold goes unnoticed.
        nms_thresh = overrides.pop("iou", self.config.iou)
        return self._run(image, nms_thresh=nms_thresh, **overrides)

    def predict_raw(self, image: np.ndarray, **overrides: Any) -> Detections:
        """Candidates with the *final* NMS disabled.

        Note the limitation described in the module docstring: for Faster R-CNN this cannot
        disable the RPN's own suppression, so its candidate set is already partly filtered.
        The comparison against YOLO's genuinely raw candidates must be read with that in mind.
        """
        overrides.setdefault("max_det", max(self.config.max_det, 1000))
        overrides.setdefault("conf", 0.001)
        # Suppression is disabled here, so a caller-supplied `iou` is meaningless. Popped
        # rather than left to be silently absorbed by **overrides and ignored.
        overrides.pop("iou", None)
        return self._run(image, nms_thresh=1.0, **overrides)

    def _build_meta(self) -> ModelMeta:
        n_params = None
        if self.model is not None:
            n_params = sum(p.numel() for p in self.model.parameters()) / 1e6

        prefix = self.config.weights.split("_")[0]
        return ModelMeta(
            name=self.config.name,
            family=FAMILY.get(prefix, "two-stage"),
            backend="torchvision",
            weights=self.config.weights,
            n_params_m=n_params,
            input_size=self.config.imgsz,
            notes="RPN applies its own NMS before the detection head"
            if prefix == "fasterrcnn"
            else "",
        )
