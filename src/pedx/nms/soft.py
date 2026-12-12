"""Soft-NMS (Bodla et al., ICCV 2017).

Instead of deleting overlapping boxes, *decay* their scores continuously with overlap. A
genuine second pedestrian that overlaps the winner keeps a reduced but non-zero score and can
still be reported, which is exactly the behaviour greedy NMS lacks.
"""

from __future__ import annotations

import numpy as np

from .ops import pairwise_iou


def soft_nms(
    boxes: np.ndarray,
    scores: np.ndarray,
    method: str = "gaussian",
    sigma: float = 0.5,
    iou_threshold: float = 0.3,
    score_threshold: float = 0.001,
    max_det: int = 300,
) -> tuple[np.ndarray, np.ndarray]:
    """Soft-NMS with linear or Gaussian score decay.

    Args:
        boxes: ``(N, 4)`` xyxy.
        scores: ``(N,)`` confidences.
        method: ``"gaussian"`` decays by ``exp(-iou^2 / sigma)`` for every overlap;
            ``"linear"`` decays by ``(1 - iou)`` only above *iou_threshold*.
            Gaussian is smoother and is what the paper recommends.
        sigma: Gaussian width. Smaller punishes overlap harder.
        iou_threshold: only used by the linear variant.
        score_threshold: prune boxes once decayed below this. Keep it low for evaluation —
            pruning early truncates the tail of the precision-recall curve and silently
            improves MR^-2 for the wrong reason.
        max_det: cap on kept boxes.

    Returns:
        ``(keep_indices, decayed_scores)`` where ``decayed_scores`` is aligned with
        ``keep_indices``. **The caller must use the returned scores**, not the originals —
        the whole point of the method is that scores change.
    """
    boxes = np.asarray(boxes, dtype=np.float64).reshape(-1, 4)
    scores = np.asarray(scores, dtype=np.float64).reshape(-1).copy()
    n = len(boxes)
    if n == 0:
        return np.zeros((0,), dtype=np.int64), np.zeros((0,), dtype=np.float64)

    if method not in {"gaussian", "linear"}:
        raise ValueError(f"method must be 'gaussian' or 'linear', got {method!r}")

    ious = pairwise_iou(boxes, boxes)
    # Track original positions through the selection so we can return real indices.
    remaining = np.arange(n)
    keep: list[int] = []
    kept_scores: list[float] = []

    while len(remaining) > 0 and len(keep) < max_det:
        # Pick the current maximum among the remaining candidates.
        local_best = int(np.argmax(scores[remaining]))
        best = int(remaining[local_best])

        if scores[best] < score_threshold:
            break

        keep.append(best)
        kept_scores.append(float(scores[best]))

        remaining = np.delete(remaining, local_best)
        if len(remaining) == 0:
            break

        overlap = ious[best, remaining]
        if method == "gaussian":
            decay = np.exp(-(overlap**2) / sigma)
        else:
            decay = np.where(overlap > iou_threshold, 1.0 - overlap, 1.0)

        scores[remaining] *= decay
        # Drop anything that has decayed into irrelevance to keep the loop O(kept * live).
        remaining = remaining[scores[remaining] >= score_threshold]

    return np.asarray(keep, dtype=np.int64), np.asarray(kept_scores, dtype=np.float64)
