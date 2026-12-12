"""Pedestrian-detection metrics: MR^-2, Jaccard Index, and the miss-rate/FPPI curve.

Why not just use COCO mAP
-------------------------
mAP averages precision over the whole recall range, including operating points no deployed
system would ever use. Pedestrian detection is a *safety* application: what matters is how
many people you miss while holding false alarms to a tolerable rate. The field therefore
reports **MR^-2** — the log-average miss rate over nine log-spaced false-positives-per-image
points in :math:`[10^{-2}, 10^0]` (Dollár et al., *PAMI 2012*). Lower is better.

This module implements that protocol faithfully, including the three details that are
routinely got wrong and that silently change results by several points:

1. **Ignore regions use IoA, not IoU.** A small detection inside a large "crowd" ignore
   region has negligible IoU but IoA near 1.0. Scoring it with IoU counts it as a false
   positive and inflates MR^-2.
2. **Out-of-subset ground truth is *ignored*, not deleted.** When evaluating the
   "Reasonable" subset, a 30 px pedestrian must not become a false positive just because it
   is too small to be required. Deleting it instead of ignoring it is the single most common
   bug in reimplementations.
3. **Matching is greedy over score-sorted detections, and prefers real ground truth over
   ignore regions.** A detection that could match either takes the real one.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from ..core.types import Detections, ImageAnnotation
from ..nms.ops import occlusion_ratio, pairwise_ioa, pairwise_iou

#: The standard occlusion-stratified subsets. Keys are subset names; values give
#: ``(min_height, max_height, min_visibility, max_visibility)``. These follow the
#: CityPersons/CrowdHuman convention so results sit alongside published numbers.
STANDARD_SUBSETS: dict[str, tuple[float, float, float, float]] = {
    "Reasonable": (50.0, float("inf"), 0.65, 1.0),
    "Small": (50.0, 75.0, 0.65, 1.0),
    "Heavy": (50.0, float("inf"), 0.20, 0.65),
    "All": (20.0, float("inf"), 0.20, 1.0),
}


@dataclass
class MatchResult:
    """Per-detection outcome, accumulated across the dataset.

    Attributes:
        scores: confidence of every detection that was *scored* (ignored ones excluded).
        is_tp: parallel boolean array; ``False`` means false positive.
        n_gt: number of ground-truth boxes that were required to be found.
        n_images: image count, the denominator of FPPI.
    """

    scores: list[float] = field(default_factory=list)
    is_tp: list[bool] = field(default_factory=list)
    n_gt: int = 0
    n_images: int = 0

    def extend(self, other: MatchResult) -> None:
        self.scores.extend(other.scores)
        self.is_tp.extend(other.is_tp)
        self.n_gt += other.n_gt
        self.n_images += other.n_images


def build_subset_masks(
    annotation: ImageAnnotation,
    min_height: float,
    max_height: float,
    min_visibility: float,
    max_visibility: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Split one image's ground truth into "must find" and "ignore".

    A box is *required* when it is not annotator-flagged as ignore and falls inside the
    subset's height and visibility bands. Everything else becomes an ignore region — see
    point 2 in the module docstring.

    Returns:
        ``(gt_boxes, ignore_flags)`` where ``gt_boxes`` is ``(M, 4)`` xyxy covering **all**
        annotations and ``ignore_flags`` is ``(M,)`` boolean.
    """
    if not annotation.boxes:
        return np.zeros((0, 4), np.float64), np.zeros((0,), bool)

    boxes = np.array([b.box for b in annotation.boxes], dtype=np.float64)
    heights = boxes[:, 3] - boxes[:, 1]

    visibility = np.array(
        [
            b.occlusion
            if b.visible_box is None
            else float(occlusion_ratio(np.array([b.box]), np.array([b.visible_box]))[0])
            for b in annotation.boxes
        ],
        dtype=np.float64,
    )
    annotator_ignore = np.array([b.ignore for b in annotation.boxes], dtype=bool)

    in_subset = (
        (heights >= min_height)
        & (heights <= max_height)
        & (visibility >= min_visibility)
        & (visibility <= max_visibility)
    )
    return boxes, annotator_ignore | ~in_subset


def match_detections(
    detections: Detections,
    gt_boxes: np.ndarray,
    gt_ignore: np.ndarray,
    iou_threshold: float = 0.5,
) -> tuple[np.ndarray, int]:
    """Greedily match one image's detections against its ground truth.

    Follows Dollár's ``bbGt('evalRes')`` reference implementation.

    Args:
        detections: this image's detections (any order; sorted internally).
        gt_boxes: ``(M, 4)`` xyxy, all annotations.
        gt_ignore: ``(M,)`` boolean from :func:`build_subset_masks`.
        iou_threshold: match threshold, 0.5 by convention.

    Returns:
        ``(outcomes, n_required)`` where *outcomes* is aligned with score-descending
        detections and holds ``1`` (true positive), ``0`` (false positive) or ``-1``
        (matched an ignore region, so excluded from scoring entirely).
    """
    n_required = int(np.sum(~gt_ignore))

    if len(detections) == 0:
        return np.zeros((0,), dtype=np.int8), n_required

    order = np.argsort(-detections.scores)
    dt_boxes = detections.boxes[order].astype(np.float64)

    if len(gt_boxes) == 0:
        return np.zeros((len(dt_boxes),), dtype=np.int8), n_required

    # Real ground truth first, ignore regions last: the loop below can then stop early once
    # it has a real match, which is what gives "prefer real GT over ignore" for free.
    gt_order = np.argsort(gt_ignore.astype(np.int8), kind="stable")
    gt_sorted = gt_boxes[gt_order]
    ignore_sorted = gt_ignore[gt_order]

    # IoU for real ground truth; IoA for ignore regions (point 1 in the module docstring).
    iou = pairwise_iou(dt_boxes, gt_sorted)
    ioa = pairwise_ioa(dt_boxes, gt_sorted)
    overlap = np.where(ignore_sorted[None, :], ioa, iou)

    gt_taken = np.zeros(len(gt_sorted), dtype=bool)
    outcomes = np.zeros(len(dt_boxes), dtype=np.int8)

    for d in range(len(dt_boxes)):
        best_overlap = iou_threshold
        best_gt = -1
        best_kind = 0  # 0 = no match, 1 = real, -1 = ignore

        for g in range(len(gt_sorted)):
            # A real GT box can only be claimed once. Ignore regions are reusable, since
            # many detections may legitimately land in one crowd region.
            if gt_taken[g] and not ignore_sorted[g]:
                continue
            # Already hold a real match and we have reached the ignore block: stop.
            if best_kind == 1 and ignore_sorted[g]:
                break
            if overlap[d, g] < best_overlap:
                continue
            best_overlap = overlap[d, g]
            best_gt = g
            best_kind = -1 if ignore_sorted[g] else 1

        if best_kind == 1:
            gt_taken[best_gt] = True
            outcomes[d] = 1
        elif best_kind == -1:
            outcomes[d] = -1  # neither rewarded nor penalised
        else:
            outcomes[d] = 0

    return outcomes, n_required


def accumulate(
    predictions: dict[str, Detections],
    annotations: dict[str, ImageAnnotation],
    subset: tuple[float, float, float, float],
    iou_threshold: float = 0.5,
) -> MatchResult:
    """Match every image and pool the outcomes into one :class:`MatchResult`.

    Args:
        predictions: image id -> detections. Missing ids are treated as no detections,
            which is correct: a model that skipped an image should be penalised with misses.
        annotations: image id -> ground truth. This dict defines the evaluation set.
        subset: ``(min_height, max_height, min_vis, max_vis)``.
        iou_threshold: match threshold.
    """
    result = MatchResult()

    for image_id, annotation in annotations.items():
        gt_boxes, gt_ignore = build_subset_masks(annotation, *subset)
        detections = predictions.get(image_id, Detections.empty())

        outcomes, n_required = match_detections(detections, gt_boxes, gt_ignore, iou_threshold)

        result.n_gt += n_required
        result.n_images += 1

        if len(outcomes) == 0:
            continue

        sorted_scores = np.sort(detections.scores)[::-1]
        scored = outcomes != -1  # drop ignore-matched detections
        result.scores.extend(sorted_scores[scored].tolist())
        result.is_tp.extend((outcomes[scored] == 1).tolist())

    return result


def miss_rate_fppi_curve(result: MatchResult) -> tuple[np.ndarray, np.ndarray]:
    """Build the miss-rate vs false-positives-per-image curve.

    Returns:
        ``(fppi, miss_rate)``, both monotone in the detection ranking. Miss rate is
        ``1 - recall``; FPPI is cumulative false positives divided by image count.
    """
    if result.n_gt == 0:
        return np.zeros((0,)), np.zeros((0,))
    if not result.scores:
        # No detections at all: everything is missed, at zero false alarms.
        return np.array([0.0]), np.array([1.0])

    scores = np.asarray(result.scores, dtype=np.float64)
    is_tp = np.asarray(result.is_tp, dtype=bool)

    order = np.argsort(-scores)
    is_tp = is_tp[order]

    tp_cum = np.cumsum(is_tp)
    fp_cum = np.cumsum(~is_tp)

    recall = tp_cum / result.n_gt
    miss_rate = 1.0 - recall
    fppi = fp_cum / max(result.n_images, 1)

    return fppi, miss_rate


def log_average_miss_rate(
    result: MatchResult,
    fppi_range: tuple[float, float] = (1e-2, 1.0),
    n_points: int = 9,
) -> float:
    """Compute MR^-2: the log-average miss rate. **Lower is better.**

    Samples the miss-rate curve at *n_points* log-spaced FPPI values and takes the geometric
    mean of the miss rates.

    Two edge cases follow the reference implementation:

    * If the curve never reaches a requested FPPI (the model is too conservative to produce
      that many false positives), the miss rate at that point is the *lowest achieved* miss
      rate — not 1.0. Using 1.0 would unfairly punish a high-precision model.
    * Miss rates are floored at a small epsilon before the log, since a perfect 0.0 would
      send the geometric mean to zero regardless of the other eight points.

    Returns:
        MR^-2 in ``[0, 1]``, or ``nan`` if there is no ground truth to miss.
    """
    fppi, miss_rate = miss_rate_fppi_curve(result)
    if len(fppi) == 0:
        return float("nan")

    reference = np.logspace(np.log10(fppi_range[0]), np.log10(fppi_range[1]), n_points)
    sampled = np.empty(n_points, dtype=np.float64)

    for i, target in enumerate(reference):
        below = np.flatnonzero(fppi <= target)
        # Right-continuous step interpolation: take the last point at or below the target.
        sampled[i] = miss_rate[below[-1]] if len(below) else 1.0

    sampled = np.clip(sampled, 1e-10, 1.0)
    return float(np.exp(np.mean(np.log(sampled))))


def recall_at_fppi(result: MatchResult, target_fppi: float = 0.1) -> float:
    """Recall at a fixed false-alarm budget — the number a deployment actually cares about.

    "At one false alarm every ten frames, what fraction of people do we find?"
    """
    fppi, miss_rate = miss_rate_fppi_curve(result)
    if len(fppi) == 0:
        return float("nan")
    below = np.flatnonzero(fppi <= target_fppi)
    return float(1.0 - miss_rate[below[-1]]) if len(below) else 0.0


def jaccard_index(
    predictions: dict[str, Detections],
    annotations: dict[str, ImageAnnotation],
    subset: tuple[float, float, float, float] = STANDARD_SUBSETS["Reasonable"],
    iou_threshold: float = 0.5,
    score_thresholds: np.ndarray | None = None,
) -> tuple[float, float]:
    """Jaccard Index, the CrowdHuman crowd-counting metric.

    .. math:: JI = \\frac{|M|}{|G| + |D| - |M|}

    where :math:`M` is an optimal **one-to-one** matching between detections :math:`D` and
    ground truth :math:`G`. Unlike mAP, JI punishes both misses and duplicates at a single
    operating point, which makes it the right metric for crowd *counting* — the actual task
    in a station-safety deployment.

    The matching is solved exactly with the Hungarian algorithm on the IoU matrix, so a
    greedy tie-breaking artefact cannot inflate the score.

    Args:
        score_thresholds: operating points to sweep. Defaults to 0.05 to 0.95 in steps of
            0.05. JI depends strongly on this threshold, so we report the best achievable
            value along with the threshold that achieves it.

    Returns:
        ``(best_ji, best_threshold)``.
    """
    from scipy.optimize import linear_sum_assignment

    if score_thresholds is None:
        score_thresholds = np.arange(0.05, 1.0, 0.05)

    best_ji, best_thr = 0.0, 0.0

    for threshold in score_thresholds:
        n_match = n_gt_total = n_dt_total = 0

        for image_id, annotation in annotations.items():
            gt_boxes, gt_ignore = build_subset_masks(annotation, *subset)
            required = gt_boxes[~gt_ignore] if len(gt_boxes) else np.zeros((0, 4))
            ignore_regions = gt_boxes[gt_ignore] if len(gt_boxes) else np.zeros((0, 4))

            dets = predictions.get(image_id, Detections.empty()).filter_by_score(threshold)

            # Detections landing in an ignore region are removed from both sides of the ratio.
            if len(dets) and len(ignore_regions):
                in_ignore = pairwise_ioa(dets.boxes, ignore_regions).max(axis=1) > 0.5
                dets = dets[~in_ignore]

            n_gt_total += len(required)
            n_dt_total += len(dets)

            if len(dets) == 0 or len(required) == 0:
                continue

            iou = pairwise_iou(dets.boxes, required)
            # Maximise total IoU, then keep only pairs that clear the threshold.
            rows, cols = linear_sum_assignment(-iou)
            n_match += int(np.sum(iou[rows, cols] >= iou_threshold))

        denominator = n_gt_total + n_dt_total - n_match
        ji = n_match / denominator if denominator > 0 else 0.0
        if ji > best_ji:
            best_ji, best_thr = ji, float(threshold)

    return best_ji, best_thr


def evaluate_all_subsets(
    predictions: dict[str, Detections],
    annotations: dict[str, ImageAnnotation],
    subsets: dict[str, tuple[float, float, float, float]] | None = None,
    iou_threshold: float = 0.5,
    fppi_range: tuple[float, float] = (1e-2, 1.0),
    n_fppi_points: int = 9,
) -> dict[str, dict[str, float]]:
    """Evaluate every occlusion-stratified subset in one pass.

    This produces the main results table of the dissertation: MR^-2 broken down by
    occlusion and scale, which is what turns "our model gets X mAP" into an argument about
    *where* and *why* detectors fail in crowds.

    Returns:
        ``{subset_name: {"mr2", "recall@0.1fppi", "recall@1.0fppi", "n_gt", "n_images"}}``.
    """
    subsets = subsets or STANDARD_SUBSETS
    out: dict[str, dict[str, float]] = {}

    for name, bounds in subsets.items():
        result = accumulate(predictions, annotations, bounds, iou_threshold)
        out[name] = {
            "mr2": log_average_miss_rate(result, fppi_range, n_fppi_points),
            "recall@0.1fppi": recall_at_fppi(result, 0.1),
            "recall@1.0fppi": recall_at_fppi(result, 1.0),
            "n_gt": float(result.n_gt),
            "n_images": float(result.n_images),
        }

    return out
