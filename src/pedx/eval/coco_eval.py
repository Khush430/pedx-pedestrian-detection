"""COCO average precision, via the official ``pycocotools`` implementation.

MR^-2 is the primary metric (see :mod:`pedx.eval.miss_rate`), but AP is reported alongside it
for two reasons: it is what every non-pedestrian detection paper uses, so readers can situate
the numbers; and its size breakdown (AP_small / AP_medium / AP_large) is an independent check
on the scale story that the "Small" MR^-2 subset tells.

We wrap pycocotools rather than reimplementing it — using the reference implementation for the
reference metric is the point.
"""

from __future__ import annotations

import contextlib
import io
import json
from pathlib import Path
from typing import Any

import numpy as np

from ..core.logging import get_logger
from ..core.types import Detections, ImageAnnotation
from ..nms.ops import xyxy_to_xywh

logger = get_logger(__name__)

PERSON_CATEGORY_ID = 1


def annotations_to_coco(
    annotations: dict[str, ImageAnnotation],
    include_ignore: bool = True,
) -> dict[str, Any]:
    """Convert our unified annotations into a COCO ``dict``.

    Args:
        annotations: image id -> ground truth.
        include_ignore: emit ignore regions as ``iscrowd=1`` annotations. COCOeval already
            treats ``iscrowd`` boxes as non-penalising and matches them by IoA, which is
            exactly the ignore-region semantics we want — so this reuses correct upstream
            behaviour instead of duplicating it.

    Returns:
        A COCO-format dict ready for ``pycocotools.coco.COCO``.
    """
    images: list[dict[str, Any]] = []
    coco_annotations: list[dict[str, Any]] = []
    # COCO requires integer ids, but our image ids are strings (filenames). Keep a stable
    # mapping so detections and ground truth agree.
    id_map: dict[str, int] = {}

    ann_id = 1
    for numeric_id, (image_id, annotation) in enumerate(sorted(annotations.items()), start=1):
        id_map[image_id] = numeric_id
        images.append(
            {
                "id": numeric_id,
                "file_name": annotation.file_name,
                "width": annotation.width,
                "height": annotation.height,
            }
        )

        for box in annotation.boxes:
            if box.ignore and not include_ignore:
                continue
            x, y, w, h = xyxy_to_xywh(np.array([box.box]))[0]
            if w <= 0 or h <= 0:
                continue
            coco_annotations.append(
                {
                    "id": ann_id,
                    "image_id": numeric_id,
                    "category_id": PERSON_CATEGORY_ID,
                    "bbox": [float(x), float(y), float(w), float(h)],
                    "area": float(w * h),
                    "iscrowd": 1 if box.ignore else 0,
                }
            )
            ann_id += 1

    return {
        "info": {"description": "PedX unified pedestrian annotations"},
        "licenses": [],
        "images": images,
        "annotations": coco_annotations,
        "categories": [{"id": PERSON_CATEGORY_ID, "name": "person", "supercategory": "person"}],
        # Not part of the COCO spec; carried so detections can be mapped consistently.
        "_pedx_id_map": id_map,
    }


def detections_to_coco_results(
    predictions: dict[str, Detections],
    id_map: dict[str, int],
) -> list[dict[str, Any]]:
    """Convert detections into the COCO *results* list format."""
    results: list[dict[str, Any]] = []

    for image_id, detections in predictions.items():
        numeric_id = id_map.get(image_id)
        if numeric_id is None:
            logger.warning("Detections for unknown image id %r; skipping.", image_id)
            continue
        if len(detections) == 0:
            continue

        xywh = xyxy_to_xywh(detections.boxes)
        for box, score in zip(xywh, detections.scores, strict=True):
            results.append(
                {
                    "image_id": numeric_id,
                    "category_id": PERSON_CATEGORY_ID,
                    "bbox": [float(v) for v in box],
                    "score": float(score),
                }
            )

    return results


def coco_evaluate(
    predictions: dict[str, Detections],
    annotations: dict[str, ImageAnnotation],
    max_dets: tuple[int, int, int] = (1, 10, 300),
    verbose: bool = False,
) -> dict[str, float]:
    """Run COCOeval and return the standard AP metrics.

    Args:
        max_dets: the three detection caps COCOeval reports at. The default upper cap is
            **300**, not COCO's usual 100: CrowdHuman images contain up to 300+ people, and
            a cap of 100 would make a perfect detector look bad for structural reasons.
        verbose: print the pycocotools summary table.

    Returns:
        Dict with ``AP``, ``AP50``, ``AP75``, ``AP_small``, ``AP_medium``, ``AP_large``,
        ``AR_max`` — all NaN if there are no detections or no ground truth.
    """
    from pycocotools.coco import COCO
    from pycocotools.cocoeval import COCOeval

    nan = {
        k: float("nan")
        for k in ("AP", "AP50", "AP75", "AP_small", "AP_medium", "AP_large", "AR_max")
    }

    coco_gt_dict = annotations_to_coco(annotations)
    id_map = coco_gt_dict.pop("_pedx_id_map")

    if not coco_gt_dict["annotations"]:
        logger.warning("No ground-truth boxes; skipping COCO evaluation.")
        return nan

    results = detections_to_coco_results(predictions, id_map)
    if not results:
        logger.warning("No detections; COCO metrics are undefined.")
        return nan

    # pycocotools loads from disk or from an in-memory dict via a private path; going through
    # a StringIO-free temporary structure keeps it simple and avoids touching the filesystem.
    with contextlib.redirect_stdout(io.StringIO()):
        coco_gt = COCO()
        coco_gt.dataset = coco_gt_dict
        coco_gt.createIndex()
        coco_dt = coco_gt.loadRes(results)

        evaluator = COCOeval(coco_gt, coco_dt, iouType="bbox")
        evaluator.params.maxDets = list(max_dets)
        evaluator.evaluate()
        evaluator.accumulate()

    if verbose:
        evaluator.summarize()
    else:
        with contextlib.redirect_stdout(io.StringIO()):
            evaluator.summarize()

    stats = evaluator.stats
    return {
        "AP": float(stats[0]),
        "AP50": float(stats[1]),
        "AP75": float(stats[2]),
        "AP_small": float(stats[3]),
        "AP_medium": float(stats[4]),
        "AP_large": float(stats[5]),
        "AR_max": float(stats[8]),
    }


def save_coco_results(
    predictions: dict[str, Detections],
    annotations: dict[str, ImageAnnotation],
    path: str | Path,
) -> Path:
    """Write detections as a COCO results JSON, for offline re-scoring.

    Worth doing for every benchmark run: inference is the expensive part, and having the raw
    predictions on disk means a metric can be recomputed or a reviewer's question answered
    without re-running the model.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    id_map = annotations_to_coco(annotations)["_pedx_id_map"]
    results = detections_to_coco_results(predictions, id_map)

    with path.open("w", encoding="utf-8") as fh:
        json.dump(results, fh)

    logger.info("Wrote %d detections to %s", len(results), path)
    return path
