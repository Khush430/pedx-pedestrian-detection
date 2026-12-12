"""Box geometry primitives used by every NMS variant and evaluator.

All functions are vectorised NumPy and operate on ``xyxy`` arrays. They are deliberately
dependency-light (no torch) so the evaluation code can run on a machine with no GPU stack.
"""

from __future__ import annotations

import numpy as np


def box_areas(boxes: np.ndarray) -> np.ndarray:
    """Areas of ``(N, 4)`` xyxy boxes, clamped at zero for degenerate boxes."""
    boxes = np.asarray(boxes, dtype=np.float64)
    w = np.clip(boxes[:, 2] - boxes[:, 0], 0.0, None)
    h = np.clip(boxes[:, 3] - boxes[:, 1], 0.0, None)
    return w * h


def pairwise_iou(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Standard IoU between every box in *a* and every box in *b*.

    Returns:
        ``(len(a), len(b))`` matrix in ``[0, 1]``.
    """
    a = np.asarray(a, dtype=np.float64).reshape(-1, 4)
    b = np.asarray(b, dtype=np.float64).reshape(-1, 4)
    if len(a) == 0 or len(b) == 0:
        return np.zeros((len(a), len(b)), dtype=np.float64)

    lt = np.maximum(a[:, None, :2], b[None, :, :2])
    rb = np.minimum(a[:, None, 2:], b[None, :, 2:])
    wh = np.clip(rb - lt, 0.0, None)
    inter = wh[..., 0] * wh[..., 1]

    union = box_areas(a)[:, None] + box_areas(b)[None, :] - inter
    # Guard against 0/0 for degenerate boxes rather than emitting warnings.
    return np.where(union > 0, inter / np.maximum(union, 1e-12), 0.0)


def pairwise_ioa(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Intersection over the area of *a* — asymmetric.

    This is the right measure for **ignore regions**: a small detection fully inside a large
    "crowd" ignore polygon has low IoU but IoA of 1.0, and should be discarded. Using IoU
    here is a classic evaluation bug that inflates the false-positive count.
    """
    a = np.asarray(a, dtype=np.float64).reshape(-1, 4)
    b = np.asarray(b, dtype=np.float64).reshape(-1, 4)
    if len(a) == 0 or len(b) == 0:
        return np.zeros((len(a), len(b)), dtype=np.float64)

    lt = np.maximum(a[:, None, :2], b[None, :, :2])
    rb = np.minimum(a[:, None, 2:], b[None, :, 2:])
    wh = np.clip(rb - lt, 0.0, None)
    inter = wh[..., 0] * wh[..., 1]

    area_a = box_areas(a)[:, None]
    return np.where(area_a > 0, inter / np.maximum(area_a, 1e-12), 0.0)


def pairwise_diou_penalty(boxes: np.ndarray) -> np.ndarray:
    """The distance term of DIoU: squared centre distance over squared diagonal of the
    smallest enclosing box.

    Cluster-NMS variants subtract this from IoU so that two boxes which overlap but have
    well-separated centres — exactly the signature of two *different* people standing close
    together — are suppressed less aggressively.
    """
    boxes = np.asarray(boxes, dtype=np.float64).reshape(-1, 4)
    n = len(boxes)
    if n == 0:
        return np.zeros((0, 0), dtype=np.float64)

    cx = (boxes[:, 0] + boxes[:, 2]) / 2.0
    cy = (boxes[:, 1] + boxes[:, 3]) / 2.0
    centre_sq = (cx[:, None] - cx[None, :]) ** 2 + (cy[:, None] - cy[None, :]) ** 2

    enc_lt = np.minimum(boxes[:, None, :2], boxes[None, :, :2])
    enc_rb = np.maximum(boxes[:, None, 2:], boxes[None, :, 2:])
    enc_wh = np.clip(enc_rb - enc_lt, 0.0, None)
    diag_sq = enc_wh[..., 0] ** 2 + enc_wh[..., 1] ** 2

    return np.where(diag_sq > 0, centre_sq / np.maximum(diag_sq, 1e-12), 0.0)


def xywh_to_xyxy(boxes: np.ndarray) -> np.ndarray:
    """``(x, y, w, h)`` top-left+size (the COCO/MOT convention) to ``xyxy``."""
    boxes = np.asarray(boxes, dtype=np.float64).reshape(-1, 4)
    out = np.empty_like(boxes)
    out[:, 0] = boxes[:, 0]
    out[:, 1] = boxes[:, 1]
    out[:, 2] = boxes[:, 0] + boxes[:, 2]
    out[:, 3] = boxes[:, 1] + boxes[:, 3]
    return out


def xyxy_to_xywh(boxes: np.ndarray) -> np.ndarray:
    """``xyxy`` to ``(x, y, w, h)`` top-left+size, as COCO JSON requires."""
    boxes = np.asarray(boxes, dtype=np.float64).reshape(-1, 4)
    out = np.empty_like(boxes)
    out[:, 0] = boxes[:, 0]
    out[:, 1] = boxes[:, 1]
    out[:, 2] = boxes[:, 2] - boxes[:, 0]
    out[:, 3] = boxes[:, 3] - boxes[:, 1]
    return out


def xyxy_to_cxcywh_norm(boxes: np.ndarray, width: int, height: int) -> np.ndarray:
    """``xyxy`` pixels to YOLO's normalised centre format, clipped to the image.

    Clipping matters: CrowdHuman's amodal ("full body") boxes routinely extend past the
    image border for people at the frame edge, and Ultralytics rejects labels outside [0, 1].
    """
    boxes = np.asarray(boxes, dtype=np.float64).reshape(-1, 4)
    x1 = np.clip(boxes[:, 0], 0, width)
    y1 = np.clip(boxes[:, 1], 0, height)
    x2 = np.clip(boxes[:, 2], 0, width)
    y2 = np.clip(boxes[:, 3], 0, height)

    out = np.empty_like(boxes)
    out[:, 0] = ((x1 + x2) / 2.0) / width
    out[:, 1] = ((y1 + y2) / 2.0) / height
    out[:, 2] = (x2 - x1) / width
    out[:, 3] = (y2 - y1) / height
    return np.clip(out, 0.0, 1.0)


def occlusion_ratio(full: np.ndarray, visible: np.ndarray) -> np.ndarray:
    """Visibility fraction ``area(visible) / area(full)`` per row, in ``[0, 1]``.

    1.0 means fully visible. This is the quantity the occlusion-stratified subsets threshold.
    """
    full_area = box_areas(full)
    vis_area = box_areas(visible)
    ratio = np.where(full_area > 0, vis_area / np.maximum(full_area, 1e-12), 1.0)
    return np.clip(ratio, 0.0, 1.0)
