"""Crowd-aware adaptive NMS — the methodological contribution of this project (RQ3).

Background
----------
Adaptive-NMS (Liu et al., *CVPR 2019*) observes that a single global IoU threshold cannot be
right everywhere in a crowded image, and replaces it with a per-object threshold driven by
local **object density**:

.. math:: N_i = \\max(N_t, d_i)

where :math:`d_i = \\max_{j \\neq i} \\mathrm{IoU}(b_i, b_j)` over *ground-truth* boxes. In a
sparse region :math:`d_i \\approx 0`, the threshold stays at its baseline and duplicates are
removed aggressively. In a dense region :math:`d_i` is large, the threshold rises, and two
genuinely overlapping pedestrians both survive.

The catch: :math:`d_i` is unknown at inference, so the paper bolts a *density-prediction
subnet* onto the detector and retrains it. That is invasive — it rules out using off-the-shelf
weights, and every backbone in our comparison would need its own retrained head, confounding
the very comparison we are trying to make.

What this module does instead
-----------------------------
It estimates density **geometrically, from the pre-NMS candidate set alone** — no subnet, no
retraining, applicable to any detector as a drop-in replacement for its NMS block.

The estimator rests on one observation: *duplicate* candidates for a single person are
near-concentric, whereas two *different* people who overlap have clearly separated centres.
So we measure density using only the overlaps that come from separated centres:

.. math::

    \\hat{d}_i = \\max_{j \\in \\mathcal{N}(i)} \\mathrm{IoU}(b_i, b_j),
    \\qquad
    \\mathcal{N}(i) = \\{ j : \\Delta_c(i,j) > \\tau_c,\\; s_j > s_{\\min} \\}

with :math:`\\Delta_c(i,j)` the centre displacement normalised **per axis** by box *i*'s width
and height (see :func:`estimate_density` for why an isotropic norm fails on tall, thin
pedestrian boxes). Overlap from a concentric duplicate is excluded from the density estimate
but still subject to suppression, which is what keeps precision intact.

This is a training-free approximation of Adaptive-NMS. Whether :math:`\\hat{d}` is a good
enough proxy for :math:`d` is an empirical question — `pedx ablate-nms` answers it, and
:func:`density_estimate_quality` measures the proxy against ground truth directly so the
dissertation can report the correlation rather than assert it.
"""

from __future__ import annotations

import numpy as np

from .ops import pairwise_iou


def estimate_density(
    boxes: np.ndarray,
    scores: np.ndarray,
    centre_sep_threshold: float = 0.12,
    min_neighbour_score: float = 0.05,
    reduce: str = "max",
) -> np.ndarray:
    """Estimate per-box local crowd density from the candidate set.

    Args:
        boxes: ``(N, 4)`` xyxy candidate boxes (pre-NMS).
        scores: ``(N,)`` candidate confidences.
        centre_sep_threshold: minimum centre displacement — normalised **per axis** by that
            axis's box extent — for *j* to count as a different object rather than a
            duplicate of *i*.

            This parameter sets the method's fundamental limit, and the write-up should state
            it plainly. For two equal boxes at IoU :math:`t`, the normalised horizontal gap
            is :math:`(1 - t) / (1 + t)`: 0.21 at IoU 0.65, but only 0.11 at IoU 0.80 and
            0.05 at IoU 0.90. Duplicate-detection jitter is itself around 0.02-0.05. So above
            roughly IoU 0.85 the two cases are **geometrically indistinguishable from boxes
            alone**, and no choice of threshold separates them. The default 0.12 keeps
            genuine neighbours up to about IoU 0.80 while still rejecting jitter; the
            sensitivity sweep is in `notebooks/03_results_analysis.ipynb`.
        min_neighbour_score: ignore very weak candidates when estimating density, so
            background noise cannot inflate it and disable suppression everywhere.
        reduce: ``"max"`` mirrors the Adaptive-NMS definition. ``"p90"`` takes the 90th
            percentile instead, which is more robust when the candidate cloud is noisy.

    Returns:
        ``(N,)`` density estimates in ``[0, 1]``.
    """
    boxes = np.asarray(boxes, dtype=np.float64).reshape(-1, 4)
    scores = np.asarray(scores, dtype=np.float64).reshape(-1)
    n = len(boxes)
    if n == 0:
        return np.zeros((0,), dtype=np.float64)
    if n == 1:
        return np.zeros((1,), dtype=np.float64)

    ious = pairwise_iou(boxes, boxes)
    np.fill_diagonal(ious, 0.0)

    cx = (boxes[:, 0] + boxes[:, 2]) / 2.0
    cy = (boxes[:, 1] + boxes[:, 3]) / 2.0

    # Normalise each axis by that axis's own extent, NOT by the box diagonal.
    #
    # This is essential rather than cosmetic. Pedestrian boxes are tall and thin (aspect
    # ratio around 0.4), and two people standing side by side are separated almost entirely
    # *horizontally*. Dividing that horizontal gap by a diagonal dominated by height makes a
    # genuine neighbour look concentric: for a 100x300 box, two people at IoU 0.65 sit 21 px
    # apart, which is 0.21 of the width but only 0.066 of the diagonal — below any sensible
    # threshold. An isotropic norm therefore reports zero density on the exact configuration
    # this method exists to detect.
    w = np.clip(boxes[:, 2] - boxes[:, 0], 1e-6, None)
    h = np.clip(boxes[:, 3] - boxes[:, 1], 1e-6, None)

    dx = (cx[:, None] - cx[None, :]) / w[:, None]
    dy = (cy[:, None] - cy[None, :]) / h[:, None]
    normalised_sep = np.sqrt(dx**2 + dy**2)

    # A neighbour must be spatially distinct AND not pure noise.
    is_distinct = normalised_sep > centre_sep_threshold
    is_credible = scores[None, :] > min_neighbour_score
    mask = is_distinct & is_credible

    masked_ious = np.where(mask, ious, 0.0)

    if reduce == "max":
        return masked_ious.max(axis=1)
    if reduce == "p90":
        # Percentile over the masked entries only; rows with no neighbours get density 0.
        out = np.zeros(n, dtype=np.float64)
        for i in range(n):
            vals = masked_ious[i][mask[i]]
            if len(vals):
                out[i] = np.percentile(vals, 90)
        return out
    raise ValueError(f"reduce must be 'max' or 'p90', got {reduce!r}")


def crowd_aware_nms(
    boxes: np.ndarray,
    scores: np.ndarray,
    iou_threshold: float = 0.55,
    max_iou_threshold: float = 0.90,
    max_det: int = 300,
    centre_sep_threshold: float = 0.12,
    min_neighbour_score: float = 0.05,
    soft_decay_in_crowds: bool = True,
    sigma: float = 0.5,
    score_threshold: float = 0.001,
    density_gate: float = 0.45,
    return_density: bool = False,
) -> tuple[np.ndarray, np.ndarray] | tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Greedy NMS with a per-suppressor threshold set by estimated local density.

    The threshold belongs to the *retained* box: when box ``M`` is kept, everything it
    suppresses is judged at ``N_M = clip(max(iou_threshold, d_M), iou_threshold,
    max_iou_threshold)``. That follows Adaptive-NMS — the question being asked is "is this
    region crowded enough that a high overlap is plausibly a second person?", and that is a
    property of where ``M`` sits, not of the candidate being tested.

    In regions the estimator calls crowded (``d_M > density_gate``), hard deletion is replaced
    by Gaussian score decay when *soft_decay_in_crowds* is set. Rationale: exactly where the
    decision is least certain, the algorithm stops making irreversible ones — a suppressed
    box is demoted, not destroyed, and can still be reported further down the ranking.

    Args:
        boxes: ``(N, 4)`` xyxy.
        scores: ``(N,)`` confidences.
        iou_threshold: baseline (sparse-region) threshold. Set *lower* than a comparable
            greedy threshold, since density can only raise it.
        max_iou_threshold: ceiling, so a pathological density estimate cannot switch
            suppression off entirely and flood the output with duplicates.
        max_det: cap on kept boxes.
        centre_sep_threshold: passed to :func:`estimate_density`.
        min_neighbour_score: passed to :func:`estimate_density`.
        soft_decay_in_crowds: use score decay instead of deletion in dense regions.
        sigma: Gaussian decay width for that soft path.
        score_threshold: prune boxes decayed below this.
        density_gate: density above which a region counts as crowded. Set high enough that
            the soft path is genuinely selective: at 0.30 it fires on nearly every candidate
            in a busy scene, which collapses the method into plain Soft-NMS.
        return_density: also return the per-box density estimates, for the figures in
            `notebooks/03_results_analysis.ipynb`.

    Returns:
        ``(keep_indices, final_scores)``, or ``(keep_indices, final_scores, density)`` if
        *return_density*. As with Soft-NMS, **the returned scores must be used** downstream.
    """
    boxes = np.asarray(boxes, dtype=np.float64).reshape(-1, 4)
    scores = np.asarray(scores, dtype=np.float64).reshape(-1).copy()
    n = len(boxes)

    if n == 0:
        empty_i = np.zeros((0,), dtype=np.int64)
        empty_f = np.zeros((0,), dtype=np.float64)
        return (empty_i, empty_f, empty_f) if return_density else (empty_i, empty_f)

    density = estimate_density(
        boxes,
        scores,
        centre_sep_threshold=centre_sep_threshold,
        min_neighbour_score=min_neighbour_score,
    )

    # Per-box adaptive threshold: density can only ever make suppression *more* permissive.
    thresholds = np.clip(
        np.maximum(iou_threshold, density), iou_threshold, max_iou_threshold
    )

    ious = pairwise_iou(boxes, boxes)

    alive = np.ones(n, dtype=bool)
    keep: list[int] = []
    kept_scores: list[float] = []

    while len(keep) < max_det:
        candidates = np.flatnonzero(alive & (scores >= score_threshold))
        if len(candidates) == 0:
            break

        best = int(candidates[np.argmax(scores[candidates])])
        keep.append(best)
        kept_scores.append(float(scores[best]))
        alive[best] = False

        others = np.flatnonzero(alive)
        if len(others) == 0:
            break

        overlap = ious[best, others]
        over = overlap > thresholds[best]
        if not np.any(over):
            continue

        if soft_decay_in_crowds and density[best] > density_gate:
            # Crowded and uncertain: demote rather than delete.
            targets = others[over]
            scores[targets] *= np.exp(-(overlap[over] ** 2) / sigma)
            alive[targets[scores[targets] < score_threshold]] = False
        else:
            alive[others[over]] = False

    keep_arr = np.asarray(keep, dtype=np.int64)
    score_arr = np.asarray(kept_scores, dtype=np.float64)
    if return_density:
        return keep_arr, score_arr, density[keep_arr] if len(keep_arr) else density
    return keep_arr, score_arr


def density_estimate_quality(
    pred_boxes: np.ndarray,
    pred_scores: np.ndarray,
    gt_boxes: np.ndarray,
    iou_match: float = 0.5,
    **density_kwargs: float,
) -> dict[str, float]:
    """Validate the geometric density proxy against ground-truth density.

    For every prediction matched to a ground-truth box, compare the estimated density
    :math:`\\hat{d}` against the true :math:`d = \\max_{j \\neq i} \\mathrm{IoU}` computed on
    ground truth. Reports Pearson and Spearman correlation plus mean absolute error.

    This is the evidence that the training-free substitution is defensible. If the
    correlation were near zero, the method would be unjustified regardless of how the
    downstream MR^-2 came out, and the dissertation should say so.

    Returns:
        Dict with ``pearson``, ``spearman``, ``mae``, ``n_matched``. Correlations are NaN
        when fewer than three matches exist or either series is constant.
    """
    pred_boxes = np.asarray(pred_boxes, dtype=np.float64).reshape(-1, 4)
    gt_boxes = np.asarray(gt_boxes, dtype=np.float64).reshape(-1, 4)

    nan_result = {"pearson": float("nan"), "spearman": float("nan"), "mae": float("nan"), "n_matched": 0}
    if len(pred_boxes) == 0 or len(gt_boxes) < 2:
        return nan_result

    estimated = estimate_density(pred_boxes, pred_scores, **density_kwargs)  # type: ignore[arg-type]

    gt_ious = pairwise_iou(gt_boxes, gt_boxes)
    np.fill_diagonal(gt_ious, 0.0)
    true_density = gt_ious.max(axis=1)

    # Match each prediction to its best-overlapping ground-truth box.
    pred_gt = pairwise_iou(pred_boxes, gt_boxes)
    best_gt = pred_gt.argmax(axis=1)
    best_iou = pred_gt.max(axis=1)
    matched = best_iou >= iou_match

    if matched.sum() < 3:
        return {**nan_result, "n_matched": int(matched.sum())}

    est = estimated[matched]
    true = true_density[best_gt[matched]]

    from scipy.stats import pearsonr, spearmanr

    if np.std(est) < 1e-12 or np.std(true) < 1e-12:
        return {
            "pearson": float("nan"),
            "spearman": float("nan"),
            "mae": float(np.mean(np.abs(est - true))),
            "n_matched": int(matched.sum()),
        }

    return {
        "pearson": float(pearsonr(est, true).statistic),
        "spearman": float(spearmanr(est, true).statistic),
        "mae": float(np.mean(np.abs(est - true))),
        "n_matched": int(matched.sum()),
    }
