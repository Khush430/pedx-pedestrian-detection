"""Export unified annotations to the formats training frameworks demand.

Ultralytics needs a directory layout plus one ``.txt`` per image in normalised centre format;
torchvision needs COCO JSON. Both are generated from the same in-memory representation, so a
model comparison can never be confounded by two different conversions of the same data.
"""

from __future__ import annotations

import json
import os
import random
import shutil
from pathlib import Path

import numpy as np
import yaml

from ..core.logging import get_logger
from ..core.types import ImageAnnotation
from ..nms.ops import xyxy_to_cxcywh_norm

logger = get_logger(__name__)


def _link_or_copy(source: Path, destination: Path) -> None:
    """Hard-link an image into place, copying only if linking is impossible.

    CrowdHuman's images are ~3 GB per split. Copying them into a YOLO layout doubles that
    for no benefit, and doing it for several dataset variants fills a laptop disk. Hard links
    cost nothing and are read-identical; they fail across filesystems, hence the fallback.
    """
    if destination.exists():
        return
    destination.parent.mkdir(parents=True, exist_ok=True)
    try:
        os.link(source, destination)
    except OSError:
        shutil.copy2(source, destination)


def export_yolo(
    annotations: dict[str, ImageAnnotation],
    source_root: str | Path,
    output_root: str | Path,
    split: str = "train",
    include_ignore_as_background: bool = True,
    class_id: int = 0,
) -> Path:
    """Write a YOLO-format split.

    Produces::

        output_root/
          images/<split>/*.jpg
          labels/<split>/*.txt

    Args:
        annotations: unified annotations for this split.
        source_root: where the original images live.
        output_root: dataset root to create.
        split: ``"train"``, ``"val"`` or ``"test"``.
        include_ignore_as_background: if ``True`` (the default), ignore regions are simply
            omitted from the label file, so the model learns them as background.

            This is a real, unavoidable compromise worth stating in the write-up: the YOLO
            label format has no way to express "ignore", so a crowd region the annotators
            declined to label becomes a negative training signal, teaching the model *not*
            to fire on dense crowds — the exact opposite of what we want. Setting this to
            ``False`` instead labels ignore regions as persons, which is also wrong but in
            the opposite direction. There is no clean option; we keep the default and
            measure with the ignore-aware evaluator, which does handle it correctly.
        class_id: YOLO class index for "person". Single-class, so 0.

    Returns:
        The ``output_root`` path.
    """
    source_root = Path(source_root)
    output_root = Path(output_root)

    image_dir = output_root / "images" / split
    label_dir = output_root / "labels" / split
    image_dir.mkdir(parents=True, exist_ok=True)
    label_dir.mkdir(parents=True, exist_ok=True)

    n_written = n_boxes = n_skipped = n_empty = 0

    for annotation in annotations.values():
        source_image = source_root / annotation.file_name
        if not source_image.exists():
            n_skipped += 1
            continue

        # Flatten nested paths (MOT's "MOT20-01/img1/000001.jpg") into a unique flat name.
        flat_name = annotation.image_id.replace("/", "__").replace(",", "_")
        _link_or_copy(source_image, image_dir / f"{flat_name}{source_image.suffix}")

        keep = [
            b
            for b in annotation.boxes
            if not (b.ignore and include_ignore_as_background)
            and (b.box[2] - b.box[0]) > 1
            and (b.box[3] - b.box[1]) > 1
        ]

        lines: list[str] = []
        if keep:
            boxes = np.array([b.box for b in keep], dtype=np.float64)
            normalised = xyxy_to_cxcywh_norm(boxes, annotation.width, annotation.height)
            for cx, cy, w, h in normalised:
                # Degenerate after clipping (fully outside the frame): drop it, since
                # Ultralytics rejects zero-area labels.
                if w <= 1e-6 or h <= 1e-6:
                    continue
                lines.append(f"{class_id} {cx:.6f} {cy:.6f} {w:.6f} {h:.6f}")

        (label_dir / f"{flat_name}.txt").write_text("\n".join(lines) + ("\n" if lines else ""))
        n_boxes += len(lines)
        n_written += 1
        n_empty += int(not lines)

    logger.info(
        "YOLO export [%s]: %d images, %d boxes, %d empty labels, %d images missing",
        split,
        n_written,
        n_boxes,
        n_empty,
        n_skipped,
    )
    return output_root


def write_yolo_dataset_yaml(
    output_root: str | Path,
    splits: dict[str, str] | None = None,
    class_names: list[str] | None = None,
    name: str = "pedx",
) -> Path:
    """Write the ``data.yaml`` that Ultralytics reads.

    Uses an absolute ``path`` so the file works from any working directory — a relative path
    here is the most common cause of "dataset not found" on Colab.
    """
    output_root = Path(output_root).resolve()
    splits = splits or {"train": "images/train", "val": "images/val"}

    payload = {
        "path": str(output_root),
        **splits,
        "names": {i: n for i, n in enumerate(class_names or ["person"])},
        "nc": len(class_names or ["person"]),
    }

    yaml_path = output_root / "data.yaml"
    with yaml_path.open("w", encoding="utf-8") as fh:
        yaml.safe_dump(payload, fh, sort_keys=False)

    logger.info("Wrote %s (%s)", yaml_path, name)
    return yaml_path


def export_coco(
    annotations: dict[str, ImageAnnotation],
    output_path: str | Path,
    include_ignore: bool = True,
) -> Path:
    """Write annotations as COCO JSON, for torchvision training and offline scoring."""
    from ..eval.coco_eval import annotations_to_coco

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    payload = annotations_to_coco(annotations, include_ignore=include_ignore)
    payload.pop("_pedx_id_map", None)

    with output_path.open("w", encoding="utf-8") as fh:
        json.dump(payload, fh)

    logger.info(
        "COCO export: %d images, %d annotations -> %s",
        len(payload["images"]),
        len(payload["annotations"]),
        output_path,
    )
    return output_path


def split_annotations(
    annotations: dict[str, ImageAnnotation],
    val_fraction: float = 0.1,
    seed: int = 42,
) -> tuple[dict[str, ImageAnnotation], dict[str, ImageAnnotation]]:
    """Split annotations into train and validation subsets.

    Only needed when a dataset provides no official validation split. Sorting the keys before
    shuffling makes the split reproducible regardless of dict insertion order — without that,
    "seed=42" would not actually pin the split.

    Note the limitation for video data: a random frame split leaks near-duplicate frames
    across the boundary and inflates validation scores. For MOT, split by *sequence* instead
    (pass whole sequences to ``convert_mot``).
    """
    if not 0.0 < val_fraction < 1.0:
        raise ValueError(f"val_fraction must be in (0, 1), got {val_fraction}")

    keys = sorted(annotations)
    rng = random.Random(seed)
    rng.shuffle(keys)

    n_val = max(1, int(len(keys) * val_fraction))
    val_keys = set(keys[:n_val])

    train = {k: v for k, v in annotations.items() if k not in val_keys}
    val = {k: v for k, v in annotations.items() if k in val_keys}

    logger.info("Split: %d train / %d val (seed %d)", len(train), len(val), seed)
    return train, val


def dataset_statistics(annotations: dict[str, ImageAnnotation]) -> dict[str, float]:
    """Compute the descriptive statistics that motivate the study.

    The pairwise-overlap figures are the important ones: ``mean_overlapping_pairs`` is the
    direct measure of how often greedy NMS is forced into a wrong decision, and it is the
    number that justifies choosing this dataset at all.
    """
    from ..nms.ops import pairwise_iou

    if not annotations:
        return {}

    counts: list[int] = []
    heights: list[float] = []
    visibilities: list[float] = []
    overlap_pairs: list[int] = []
    max_pair_iou: list[float] = []

    for annotation in annotations.values():
        valid = [b for b in annotation.boxes if not b.ignore]
        counts.append(len(valid))
        heights.extend(b.height for b in valid)
        visibilities.extend(b.occlusion for b in valid)

        if len(valid) < 2:
            overlap_pairs.append(0)
            continue

        boxes = np.array([b.box for b in valid], dtype=np.float64)
        iou = pairwise_iou(boxes, boxes)
        np.fill_diagonal(iou, 0.0)
        # Count each unordered pair once.
        overlap_pairs.append(int(np.sum(np.triu(iou, k=1) > 0.5)))
        max_pair_iou.append(float(iou.max()))

    return {
        "n_images": float(len(annotations)),
        "n_boxes": float(sum(counts)),
        "mean_persons_per_image": float(np.mean(counts)),
        "median_persons_per_image": float(np.median(counts)),
        "max_persons_per_image": float(np.max(counts)),
        "mean_height_px": float(np.mean(heights)) if heights else 0.0,
        "median_height_px": float(np.median(heights)) if heights else 0.0,
        "frac_height_under_50px": float(np.mean(np.array(heights) < 50)) if heights else 0.0,
        "mean_visibility": float(np.mean(visibilities)) if visibilities else 0.0,
        "frac_heavily_occluded": float(np.mean(np.array(visibilities) < 0.65))
        if visibilities
        else 0.0,
        "mean_overlapping_pairs": float(np.mean(overlap_pairs)),
        "mean_max_pair_iou": float(np.mean(max_pair_iou)) if max_pair_iou else 0.0,
    }
