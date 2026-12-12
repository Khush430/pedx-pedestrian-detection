"""Non-maximum suppression variants, behind one dispatcher.

The RQ3 ablation swaps algorithms by name, so every variant is reachable through
:func:`apply_nms` with a uniform signature that always returns *(Detections, extras)*.
Variants that rescore (Soft-NMS, crowd-aware) return their decayed scores; variants that
only select keep the originals. Callers never need to know which is which.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from ..core.types import Detections
from .adaptive import crowd_aware_nms, density_estimate_quality, estimate_density
from .cluster import cluster_nms
from .greedy import greedy_nms
from .ops import (
    box_areas,
    occlusion_ratio,
    pairwise_ioa,
    pairwise_iou,
    xywh_to_xyxy,
    xyxy_to_cxcywh_norm,
    xyxy_to_xywh,
)
from .soft import soft_nms

#: Human-readable names for tables and figures in the write-up.
NMS_VARIANTS: dict[str, str] = {
    "greedy": "Greedy NMS (baseline)",
    "soft-gaussian": "Soft-NMS (Gaussian)",
    "soft-linear": "Soft-NMS (linear)",
    "cluster": "Cluster-NMS",
    "cluster-diou": "Cluster-NMS + DIoU",
    "crowd-aware": "Crowd-aware adaptive NMS (ours)",
    "crowd-aware-hard": "Crowd-aware adaptive NMS (no soft decay)",
    "none": "No NMS (upper-bound recall)",
}


def apply_nms(
    detections: Detections,
    variant: str = "greedy",
    iou_threshold: float = 0.65,
    max_det: int = 300,
    score_threshold: float = 0.001,
    **kwargs: Any,
) -> tuple[Detections, dict[str, Any]]:
    """Run one NMS variant over a set of detections.

    Args:
        detections: candidate boxes, typically straight from a detector with NMS disabled.
        variant: a key of :data:`NMS_VARIANTS`.
        iou_threshold: suppression threshold (the *baseline* one for ``crowd-aware``).
        max_det: cap on kept boxes.
        score_threshold: prune below this after rescoring.
        **kwargs: variant-specific overrides, e.g. ``sigma``, ``diou_beta``,
            ``centre_sep_threshold``, ``density_gate``.

    Returns:
        ``(kept_detections, extras)``. *extras* carries diagnostics for the ablation —
        ``n_in``, ``n_out``, and for the crowd-aware variant ``mean_density`` and
        ``crowded_fraction``.

    Raises:
        ValueError: on an unknown variant, rather than silently falling back to greedy.
    """
    if variant not in NMS_VARIANTS:
        raise ValueError(f"Unknown NMS variant {variant!r}. Options: {sorted(NMS_VARIANTS)}")

    extras: dict[str, Any] = {"variant": variant, "n_in": len(detections)}

    if len(detections) == 0:
        extras["n_out"] = 0
        return Detections.empty(), extras

    boxes, scores = detections.boxes, detections.scores

    if variant == "none":
        out = detections.top_k(max_det)

    elif variant == "greedy":
        keep = greedy_nms(boxes, scores, iou_threshold=iou_threshold, max_det=max_det)
        out = detections[keep]

    elif variant in {"soft-gaussian", "soft-linear"}:
        keep, new_scores = soft_nms(
            boxes,
            scores,
            method="gaussian" if variant == "soft-gaussian" else "linear",
            sigma=float(kwargs.get("sigma", 0.5)),
            iou_threshold=iou_threshold,
            score_threshold=score_threshold,
            max_det=max_det,
        )
        out = detections[keep]
        out.scores = new_scores.astype(np.float32)

    elif variant in {"cluster", "cluster-diou"}:
        keep = cluster_nms(
            boxes,
            scores,
            iou_threshold=iou_threshold,
            max_det=max_det,
            use_diou=(variant == "cluster-diou"),
            diou_beta=float(kwargs.get("diou_beta", 0.6)),
            use_spm=bool(kwargs.get("use_spm", False)),
        )
        out = detections[keep]

    else:  # crowd-aware variants
        keep, new_scores, density = crowd_aware_nms(
            boxes,
            scores,
            iou_threshold=iou_threshold,
            max_iou_threshold=float(kwargs.get("max_iou_threshold", 0.90)),
            max_det=max_det,
            centre_sep_threshold=float(kwargs.get("centre_sep_threshold", 0.12)),
            min_neighbour_score=float(kwargs.get("min_neighbour_score", 0.05)),
            soft_decay_in_crowds=(variant == "crowd-aware"),
            sigma=float(kwargs.get("sigma", 0.5)),
            score_threshold=score_threshold,
            density_gate=float(kwargs.get("density_gate", 0.45)),
            return_density=True,
        )
        out = detections[keep]
        out.scores = new_scores.astype(np.float32)
        if len(density):
            extras["mean_density"] = float(np.mean(density))
            extras["crowded_fraction"] = float(
                np.mean(density > float(kwargs.get("density_gate", 0.45)))
            )

    extras["n_out"] = len(out)
    return out, extras


__all__ = [
    "NMS_VARIANTS",
    "apply_nms",
    "box_areas",
    "cluster_nms",
    "crowd_aware_nms",
    "density_estimate_quality",
    "estimate_density",
    "greedy_nms",
    "occlusion_ratio",
    "pairwise_ioa",
    "pairwise_iou",
    "soft_nms",
    "xywh_to_xyxy",
    "xyxy_to_cxcywh_norm",
    "xyxy_to_xywh",
]
