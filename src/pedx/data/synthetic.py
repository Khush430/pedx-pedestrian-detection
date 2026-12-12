"""A synthetic crowd benchmark with *controllable* density.

Two distinct purposes, both worth having:

**1. The pipeline works before any dataset arrives.** CrowdHuman and WiderPerson both require
manual licence acceptance. Without this module you cannot run a single end-to-end test until
those downloads complete, and every test in ``tests/`` would be blocked on a manual step.

**2. A controlled experiment, which the real datasets cannot provide.** On CrowdHuman,
density and every other nuisance variable (lighting, scale, pose, background clutter) move
together, so an observed correlation between crowding and miss rate is confounded. Here,
occlusion is a **dial**: generate matched image sets that are identical except for the
overlap between figures, and any difference in MR^-2 is attributable to overlap alone.

That makes this the cleanest available test of the RQ3 hypothesis. If crowd-aware NMS does not
beat greedy NMS *here* — where the mechanism is isolated by construction — then it will not
help on real data either, and the analysis should say so rather than hunt for a dataset where
the effect appears.

The figures are deliberately crude (torso, head, legs, drawn on a gradient). They are not
meant to be realistic; a COCO-pretrained detector fires on them reliably enough to measure
suppression behaviour, which is the only thing being measured.
"""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING

import cv2
import numpy as np

from ..core.logging import get_logger
from ..core.types import GroundTruthBox, ImageAnnotation

if TYPE_CHECKING:
    from ..core.types import Detections

logger = get_logger(__name__)


def _draw_figure(
    canvas: np.ndarray,
    x: float,
    y: float,
    height: float,
    colour: tuple[int, int, int],
) -> tuple[float, float, float, float]:
    """Draw one crude standing figure and return its tight ``xyxy`` bounding box."""
    width = height * 0.38
    cx = x + width / 2.0

    head_r = max(2, int(height * 0.11))
    head_cy = int(y + head_r)
    cv2.circle(canvas, (int(cx), head_cy), head_r, colour, -1, lineType=cv2.LINE_AA)

    torso_top = int(y + head_r * 2)
    torso_bottom = int(y + height * 0.62)
    cv2.rectangle(
        canvas,
        (int(cx - width * 0.34), torso_top),
        (int(cx + width * 0.34), torso_bottom),
        colour,
        -1,
    )

    leg_w = max(1, int(width * 0.16))
    for offset in (-width * 0.20, width * 0.20):
        cv2.rectangle(
            canvas,
            (int(cx + offset - leg_w / 2), torso_bottom),
            (int(cx + offset + leg_w / 2), int(y + height)),
            colour,
            -1,
        )

    return (cx - width / 2.0, y, cx + width / 2.0, y + height)


def generate_crowd_image(
    width: int = 960,
    height: int = 540,
    n_people: int = 12,
    target_overlap: float = 0.0,
    person_height_range: tuple[float, float] = (110.0, 240.0),
    rng: np.random.Generator | None = None,
) -> tuple[np.ndarray, list[GroundTruthBox]]:
    """Render one synthetic crowd scene.

    Args:
        width, height: image size.
        n_people: number of figures.
        target_overlap: the experimental dial, in ``[0, 0.9]``. 0.0 places figures with no
            forced overlap; higher values place each new figure so its horizontal extent
            overlaps its predecessor's by roughly this IoU. At 0.7 the scene is the exact
            case greedy NMS cannot resolve.
        person_height_range: figure heights in pixels.
        rng: seeded generator, for reproducibility.

    Returns:
        ``(bgr_image, ground_truth_boxes)``.
    """
    rng = rng or np.random.default_rng(0)

    # A vertical gradient background: uniform grey makes detectors behave oddly, and a
    # textured background is closer to a real scene without needing real imagery.
    canvas = np.zeros((height, width, 3), dtype=np.uint8)
    top, bottom = rng.integers(40, 90), rng.integers(120, 190)
    for row in range(height):
        value = int(top + (bottom - top) * row / max(height - 1, 1))
        canvas[row, :, :] = value
    canvas = cv2.GaussianBlur(canvas, (0, 0), 3)

    boxes: list[GroundTruthBox] = []
    previous: tuple[float, float, float, float] | None = None

    for _ in range(n_people):
        figure_height = float(rng.uniform(*person_height_range))
        figure_width = figure_height * 0.38
        y = float(rng.uniform(0, max(height - figure_height, 1)))

        if previous is not None and target_overlap > 0.01:
            # Place this figure so its horizontal overlap with the previous one produces
            # roughly the requested IoU. For equal-width boxes at the same vertical extent,
            # IoU = overlap_w / (2 * w - overlap_w), so overlap_w = 2 * w * IoU / (1 + IoU).
            overlap_w = 2.0 * figure_width * target_overlap / (1.0 + target_overlap)
            x = previous[0] + (figure_width - overlap_w)
            y = previous[1] + float(rng.uniform(-8, 8))
            x = float(np.clip(x, 0, max(width - figure_width, 1)))
            y = float(np.clip(y, 0, max(height - figure_height, 1)))
        else:
            x = float(rng.uniform(0, max(width - figure_width, 1)))

        colour = tuple(int(c) for c in rng.integers(30, 230, size=3))
        box = _draw_figure(canvas, x, y, figure_height, colour)  # type: ignore[arg-type]
        boxes.append(GroundTruthBox(box=box, ignore=False, occlusion=1.0, label=0))
        previous = box

    # Occlusion is emergent, not assigned: a figure drawn earlier is painted over by later
    # ones, so its true visibility is the fraction of its box not covered by any later box.
    _assign_visibility(boxes)
    return canvas, boxes


def _assign_visibility(boxes: list[GroundTruthBox]) -> None:
    """Set each box's ``occlusion`` from how much later figures painted over it.

    Computed by rasterising the occluders, which handles three-way overlaps correctly —
    summing pairwise IoUs would double-count the region where two occluders themselves
    overlap and can exceed 1.0.
    """
    for i, box in enumerate(boxes):
        x1, y1, x2, y2 = box.box
        w, h = int(round(x2 - x1)), int(round(y2 - y1))
        if w <= 0 or h <= 0:
            continue

        mask = np.zeros((h, w), dtype=bool)
        for later in boxes[i + 1 :]:
            lx1, ly1, lx2, ly2 = later.box
            ix1, iy1 = max(x1, lx1), max(y1, ly1)
            ix2, iy2 = min(x2, lx2), min(y2, ly2)
            if ix2 <= ix1 or iy2 <= iy1:
                continue
            mask[
                int(iy1 - y1) : int(iy2 - y1),
                int(ix1 - x1) : int(ix2 - x1),
            ] = True

        visible = 1.0 - float(mask.mean())
        box.occlusion = float(np.clip(visible, 0.0, 1.0))
        # `visible_box` is deliberately left as None.
        #
        # The evaluator prefers a visible_box when present and derives visibility from
        # area(visible) / area(full). Setting it to the full box therefore reports every
        # figure as 100% visible, which silently empties the Heavy-occlusion subset and
        # disables the entire occlusion-stratified analysis. The occlusion fraction computed
        # above is the ground truth here, and a single axis-aligned box cannot represent the
        # visible region of a partially-overlapped figure anyway.


def generate_dataset(
    output_root: str | Path,
    n_images: int = 60,
    overlap_levels: tuple[float, ...] = (0.0, 0.3, 0.5, 0.7),
    people_range: tuple[int, int] = (6, 20),
    width: int = 960,
    height: int = 540,
    seed: int = 42,
) -> dict[str, ImageAnnotation]:
    """Generate a matched-set synthetic benchmark and write it to disk.

    Images are distributed evenly across *overlap_levels* and tagged with their level, so
    the analysis can group by it. Because everything else is drawn from the same
    distribution, comparing MR^-2 across levels isolates the effect of overlap.

    Args:
        output_root: directory to write ``images/`` into.
        n_images: total images, split across overlap levels.
        overlap_levels: the values of the density dial.
        people_range: inclusive range for figure count per image.
        width, height: image size.
        seed: master seed.

    Returns:
        Image id -> :class:`ImageAnnotation`, with ``extra["overlap_level"]`` set on
        every box.
    """
    output_root = Path(output_root)
    image_dir = output_root / "images"
    image_dir.mkdir(parents=True, exist_ok=True)

    rng = np.random.default_rng(seed)
    annotations: dict[str, ImageAnnotation] = {}
    per_level = max(1, n_images // len(overlap_levels))

    for level in overlap_levels:
        for i in range(per_level):
            n_people = int(rng.integers(people_range[0], people_range[1] + 1))
            image, boxes = generate_crowd_image(
                width=width,
                height=height,
                n_people=n_people,
                target_overlap=level,
                rng=rng,
            )

            image_id = f"synth_ov{int(level * 100):03d}_{i:04d}"
            cv2.imwrite(str(image_dir / f"{image_id}.jpg"), image)

            for box in boxes:
                box.extra["overlap_level"] = level

            annotations[image_id] = ImageAnnotation(
                image_id=image_id,
                file_name=f"images/{image_id}.jpg",
                width=width,
                height=height,
                boxes=boxes,
                source=f"synthetic:ov{level}",
            )

    logger.info(
        "Generated %d synthetic images at overlap levels %s -> %s",
        len(annotations),
        list(overlap_levels),
        output_root,
    )
    return annotations


def simulate_detections(
    annotation: ImageAnnotation,
    n_candidates: int = 4,
    localisation_sigma: float = 0.02,
    cloud_spread_growth: float = 0.4,
    peak_score: float = 0.92,
    occlusion_penalty: float = 1.1,
    miss_probability: float = 0.03,
    n_false_positives: int = 2,
    rng: np.random.Generator | None = None,
) -> Detections:
    """Simulate a detector's **pre-NMS candidate cloud** for one annotated image.

    Why simulate instead of running a real detector
    -----------------------------------------------
    RQ3 asks a question about *post-processing*: given a candidate set, does the suppression
    algorithm resolve overlapping people correctly? Answering it does not require a network
    at all — and involving one actively hurts, for two reasons:

    * **Confounding.** A real detector's candidate set varies with texture, lighting, pose and
      training data. Any difference in the final metric could come from those rather than
      from the suppression rule, which defeats the purpose of a controlled experiment.
    * **The rendered figures are not detectable.** The crude figures this module draws do not
      resemble people closely enough for a COCO-pretrained detector to fire on them
      reliably, so measuring a real detector on them yields a near-100% miss rate that
      reflects the renderer, not the algorithm under test.

    So this function models the candidate cloud directly, from the properties that actually
    matter to NMS: how many candidates cluster on each object, how tightly they localise,
    and how confidence relates to visibility.

    The model
    ---------
    For each non-ignored ground-truth box, with probability ``1 - miss_probability``, emit
    *n_candidates* boxes jittered by Gaussian noise proportional to the box's own size. The
    strongest candidate gets ``peak_score`` scaled by visibility:

    .. math:: s = s_{peak} \\cdot v^{\\gamma}

    Confidence falling with visibility is the single most important behaviour to reproduce:
    it is what real detectors do, and it is *why* occluded people end up ranked below the
    NMS threshold. A simulation with visibility-independent scores would make crowded scenes
    look artificially easy and the whole experiment would be vacuous.

    Args:
        annotation: the ground truth to simulate detections for.
        n_candidates: candidates clustered on each detected object.
        localisation_sigma: jitter standard deviation, as a fraction of box width/height.
        peak_score: confidence of the best candidate on a fully-visible person.
        occlusion_penalty: exponent :math:`\\gamma` above. Higher punishes occlusion harder.
        miss_probability: chance the detector produces nothing at all for an object.
        n_false_positives: background candidates per image.
        rng: seeded generator.

    Returns:
        A :class:`~pedx.core.types.Detections` candidate set, unsuppressed.
    """
    from ..core.types import Detections

    rng = rng or np.random.default_rng(0)

    boxes: list[list[float]] = []
    scores: list[float] = []

    for gt in annotation.boxes:
        if gt.ignore:
            continue
        if rng.random() < miss_probability:
            continue

        x1, y1, x2, y2 = gt.box
        w = max(x2 - x1, 1.0)
        h = max(y2 - y1, 1.0)

        visibility = float(np.clip(gt.occlusion, 0.02, 1.0))
        base = peak_score * visibility**occlusion_penalty

        for k in range(n_candidates):
            # The best candidate is near-exact; later ones are progressively looser and
            # weaker, which is what a real dense-prediction head produces around a peak.
            #
            # The growth rate is capped deliberately. Several anchors regressing to the same
            # target land within a few percent of box size of each other; a cloud loose
            # enough that a candidate's own siblings sit further away than a neighbouring
            # *person* is not a detector, and it would make the density estimator look
            # broken for reasons that are an artefact of the simulation. With the defaults,
            # the loosest sibling's normalised centre offset is about 0.05 — comfortably
            # inside the 0.12 separation threshold the estimator uses.
            spread = localisation_sigma * (1.0 + cloud_spread_growth * k)
            jitter = rng.normal(0.0, spread, size=4) * np.array([w, h, w, h])
            boxes.append([x1 + jitter[0], y1 + jitter[1], x2 + jitter[2], y2 + jitter[3]])
            # Decay across the cluster, plus a little noise so ranking is not degenerate.
            scores.append(
                float(np.clip(base * (0.97**k) * rng.uniform(0.92, 1.0), 0.001, 1.0))
            )

    # Background false positives: without them FPPI is always zero, the miss-rate curve has
    # a single point, and MR^-2 is undefined.
    for _ in range(n_false_positives):
        fw = float(rng.uniform(30, 120))
        fh = fw * float(rng.uniform(2.0, 3.0))
        fx = float(rng.uniform(0, max(annotation.width - fw, 1)))
        fy = float(rng.uniform(0, max(annotation.height - fh, 1)))
        boxes.append([fx, fy, fx + fw, fy + fh])
        scores.append(float(rng.uniform(0.05, 0.45)))

    if not boxes:
        return Detections.empty()

    return Detections(
        boxes=np.asarray(boxes, dtype=np.float32),
        scores=np.asarray(scores, dtype=np.float32),
        labels=np.zeros(len(boxes), dtype=np.int32),
    )


def simulate_dataset_detections(
    annotations: dict[str, ImageAnnotation],
    seed: int = 42,
    **kwargs: float,
) -> dict[str, Detections]:
    """Simulate candidates for a whole dataset, with one seeded generator.

    A single generator threaded through every image (rather than one per image) makes the
    whole set reproducible from one seed while keeping images statistically independent.
    """
    from ..core.types import Detections  # noqa: F401 - for the return annotation

    rng = np.random.default_rng(seed)
    return {
        image_id: simulate_detections(annotation, rng=rng, **kwargs)  # type: ignore[arg-type]
        for image_id, annotation in annotations.items()
    }


def group_by_overlap_level(
    annotations: dict[str, ImageAnnotation],
) -> dict[float, dict[str, ImageAnnotation]]:
    """Partition a synthetic dataset by its overlap dial, for per-level evaluation."""
    grouped: dict[float, dict[str, ImageAnnotation]] = {}
    for image_id, annotation in annotations.items():
        level = next(
            (b.extra.get("overlap_level") for b in annotation.boxes if "overlap_level" in b.extra),
            None,
        )
        if level is None:
            continue
        grouped.setdefault(float(level), {})[image_id] = annotation
    return dict(sorted(grouped.items()))
