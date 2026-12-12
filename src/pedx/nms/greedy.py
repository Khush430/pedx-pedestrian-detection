"""Greedy non-maximum suppression — the baseline every other variant is measured against.

This is what essentially every detector ships with, and it is the specific component this
project argues is wrong for crowds. Implemented explicitly (rather than calling
``torchvision.ops.nms``) so the ablation compares four algorithms written in the same style,
on the same inputs, with no framework differences confounding the result.
"""

from __future__ import annotations

import numpy as np

from .ops import pairwise_iou


def greedy_nms(
    boxes: np.ndarray,
    scores: np.ndarray,
    iou_threshold: float = 0.65,
    max_det: int = 300,
) -> np.ndarray:
    """Classic greedy NMS.

    Repeatedly take the highest-scoring surviving box and delete everything that overlaps it
    by more than *iou_threshold*.

    **The crowd failure mode.** The deletion step assumes high IoU implies duplication. Two
    people standing shoulder to shoulder in a station concourse can genuinely produce boxes
    at IoU 0.7; with ``iou_threshold=0.65`` one of them is unconditionally erased. Lowering
    the threshold only makes it worse; raising it floods the output with duplicates. That
    tension is precisely what the alternatives in this package are designed to escape, and
    what the RQ3 ablation quantifies.

    Args:
        boxes: ``(N, 4)`` xyxy.
        scores: ``(N,)`` confidences.
        iou_threshold: suppress a box if it overlaps a kept box by more than this.
        max_det: stop after keeping this many boxes.

    Returns:
        Indices of kept boxes, ordered by descending score.
    """
    boxes = np.asarray(boxes, dtype=np.float64).reshape(-1, 4)
    scores = np.asarray(scores, dtype=np.float64).reshape(-1)
    if len(boxes) == 0:
        return np.zeros((0,), dtype=np.int64)

    order = np.argsort(-scores)
    ious = pairwise_iou(boxes, boxes)

    keep: list[int] = []
    suppressed = np.zeros(len(boxes), dtype=bool)

    for idx in order:
        if suppressed[idx]:
            continue
        keep.append(int(idx))
        if len(keep) >= max_det:
            break
        # Suppress every not-yet-processed box overlapping this one.
        suppressed |= ious[idx] > iou_threshold

    return np.asarray(keep, dtype=np.int64)
