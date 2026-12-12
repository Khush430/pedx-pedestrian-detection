"""Cluster-NMS (Zheng et al., 2020) — a matrix formulation of NMS.

Greedy NMS is inherently sequential. Cluster-NMS reaches the same fixed point by iterating a
matrix update a small, fixed number of times, which vectorises cleanly. Two optional terms
make it better than greedy rather than merely equivalent:

* **DIoU** — subtract a centre-distance penalty from IoU, so boxes that overlap but have
  well-separated centres (two different people) survive where concentric duplicates do not.
* **SPM** — weight suppression by score, so a weak box cannot suppress a strong one.
"""

from __future__ import annotations

import numpy as np

from .ops import pairwise_diou_penalty, pairwise_iou


def cluster_nms(
    boxes: np.ndarray,
    scores: np.ndarray,
    iou_threshold: float = 0.65,
    max_det: int = 300,
    n_iter: int = 10,
    use_diou: bool = True,
    diou_beta: float = 0.6,
    use_spm: bool = False,
) -> np.ndarray:
    """Cluster-NMS with optional DIoU and score-penalty terms.

    The iteration converges to greedy NMS's answer in at most (cluster size) steps; *n_iter*
    of 10 is empirically sufficient and is what the paper uses.

    Args:
        boxes: ``(N, 4)`` xyxy.
        scores: ``(N,)`` confidences.
        iou_threshold: suppression threshold.
        max_det: cap on kept boxes.
        n_iter: matrix update iterations.
        use_diou: subtract the DIoU centre-distance penalty from the overlap measure.
        diou_beta: strength of that penalty. 0 disables it, higher preserves more
            spatially-separated overlapping boxes.
        use_spm: scale each column of the suppression matrix by the suppressor's score.

    Returns:
        Indices of kept boxes, ordered by descending score.
    """
    boxes = np.asarray(boxes, dtype=np.float64).reshape(-1, 4)
    scores = np.asarray(scores, dtype=np.float64).reshape(-1)
    n = len(boxes)
    if n == 0:
        return np.zeros((0,), dtype=np.int64)

    order = np.argsort(-scores)
    boxes_s = boxes[order]
    scores_s = scores[order]

    overlap = pairwise_iou(boxes_s, boxes_s)
    if use_diou:
        # DIoU = IoU - penalty. Clamp at 0 so the matrix stays a valid overlap measure.
        overlap = np.clip(overlap - diou_beta * pairwise_diou_penalty(boxes_s), 0.0, 1.0)
    if use_spm:
        overlap = overlap * scores_s[:, None]

    # Strictly upper triangular: only a higher-scoring box may suppress a lower-scoring one.
    triu = np.triu(overlap, k=1)

    keep = np.ones(n, dtype=bool)
    for _ in range(n_iter):
        # A box survives only if no *surviving* higher-scoring box overlaps it too much.
        max_incoming = (triu * keep[:, None]).max(axis=0) if n > 1 else np.zeros(n)
        new_keep = max_incoming <= iou_threshold
        new_keep[0] = True  # the global best is never suppressed
        if np.array_equal(new_keep, keep):
            break
        keep = new_keep

    kept_sorted = np.flatnonzero(keep)[:max_det]
    return order[kept_sorted].astype(np.int64)
