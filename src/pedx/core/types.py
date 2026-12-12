"""Shared data structures.

Every detector in this project returns a :class:`Detections`, and every dataset converter
produces :class:`GroundTruthBox` records. Keeping one representation means the evaluators,
NMS variants, trackers and renderers all compose without adapter code.

Box convention throughout the project: ``xyxy`` in absolute pixel coordinates, origin at the
top-left of the image. Any deviation from that is converted at the boundary.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np


@dataclass
class Detections:
    """Model output for a single image.

    Attributes:
        boxes: ``(N, 4)`` float array of ``xyxy`` pixel coordinates.
        scores: ``(N,)`` confidence in ``[0, 1]``.
        labels: ``(N,)`` integer class ids. This project is single-class (person), so these
            are all zero, but the field is kept so the COCO exporter stays generic.
        track_ids: ``(N,)`` persistent identity per box, or ``None`` before tracking.
    """

    boxes: np.ndarray
    scores: np.ndarray
    labels: np.ndarray
    track_ids: np.ndarray | None = None

    def __post_init__(self) -> None:
        self.boxes = np.asarray(self.boxes, dtype=np.float32).reshape(-1, 4)
        self.scores = np.asarray(self.scores, dtype=np.float32).reshape(-1)
        self.labels = np.asarray(self.labels, dtype=np.int32).reshape(-1)
        if len(self.scores) != len(self.boxes) or len(self.labels) != len(self.boxes):
            raise ValueError(
                f"Ragged Detections: {len(self.boxes)} boxes, {len(self.scores)} scores, "
                f"{len(self.labels)} labels."
            )
        if self.track_ids is not None:
            self.track_ids = np.asarray(self.track_ids, dtype=np.int64).reshape(-1)
            if len(self.track_ids) != len(self.boxes):
                raise ValueError("track_ids length must match boxes.")

    def __len__(self) -> int:
        return len(self.boxes)

    @classmethod
    def empty(cls) -> Detections:
        return cls(
            boxes=np.zeros((0, 4), np.float32),
            scores=np.zeros((0,), np.float32),
            labels=np.zeros((0,), np.int32),
        )

    def filter_by_score(self, threshold: float) -> Detections:
        keep = self.scores >= threshold
        return self[keep]

    def top_k(self, k: int) -> Detections:
        """Keep the *k* highest-scoring boxes.

        The MR^-2 metric integrates over false positives per image, so capping detections
        biases the curve. We only use this for rendering, never before evaluation.
        """
        if len(self) <= k:
            return self
        order = np.argsort(-self.scores)[:k]
        return self[order]

    def __getitem__(self, idx: Any) -> Detections:
        return Detections(
            boxes=self.boxes[idx],
            scores=self.scores[idx],
            labels=self.labels[idx],
            track_ids=None if self.track_ids is None else self.track_ids[idx],
        )

    @property
    def areas(self) -> np.ndarray:
        w = np.clip(self.boxes[:, 2] - self.boxes[:, 0], 0, None)
        h = np.clip(self.boxes[:, 3] - self.boxes[:, 1], 0, None)
        return w * h

    @property
    def heights(self) -> np.ndarray:
        """Pedestrian *height* is the standard scale proxy in this literature, not area."""
        return np.clip(self.boxes[:, 3] - self.boxes[:, 1], 0, None)

    def clip_to_image(self, width: int, height: int) -> Detections:
        boxes = self.boxes.copy()
        boxes[:, 0::2] = np.clip(boxes[:, 0::2], 0, width)
        boxes[:, 1::2] = np.clip(boxes[:, 1::2], 0, height)
        return Detections(boxes, self.scores, self.labels, self.track_ids)


@dataclass
class GroundTruthBox:
    """One annotated pedestrian.

    Dense-crowd benchmarks annotate more than a box, and the extra fields are exactly what
    make an occlusion-stratified evaluation possible:

    Attributes:
        box: full-body ``xyxy`` extent, including the occluded part.
        visible_box: the visible region only. CrowdHuman provides this directly; the ratio
            ``area(visible) / area(full)`` is our occlusion level.
        ignore: annotator marked this as a region to neither reward nor penalise (crowds
            behind barriers, reflections, people in posters). Detections matching an ignore
            region are discarded rather than counted as false positives.
        occlusion: visibility fraction in ``[0, 1]`` where 1.0 means fully visible.
    """

    box: tuple[float, float, float, float]
    visible_box: tuple[float, float, float, float] | None = None
    ignore: bool = False
    occlusion: float = 1.0
    label: int = 0
    extra: dict[str, Any] = field(default_factory=dict)

    @property
    def height(self) -> float:
        return self.box[3] - self.box[1]

    @property
    def width(self) -> float:
        return self.box[2] - self.box[0]


@dataclass
class ImageAnnotation:
    """All ground truth for one image, as produced by every dataset converter."""

    image_id: str
    file_name: str
    width: int
    height: int
    boxes: list[GroundTruthBox] = field(default_factory=list)
    source: str = ""

    @property
    def n_valid(self) -> int:
        return sum(1 for b in self.boxes if not b.ignore)

    @property
    def crowd_density(self) -> int:
        """Pedestrians per image -- the variable our whole study is organised around."""
        return self.n_valid
