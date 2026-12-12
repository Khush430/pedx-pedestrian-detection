"""CrowdHuman converter — the project's primary benchmark.

Why CrowdHuman is the right primary dataset for this study
----------------------------------------------------------
=================  =========  ==============  ====================
Dataset            Persons/img  Pairwise IoU>0.5/img  Scene type
=================  =========  ==============  ====================
COCO (person)          ~7            0.02       general
CityPersons           ~7            0.32       street, from a car
**CrowdHuman**       **22.6**      **2.40**     dense public space
=================  =========  ==============  ====================

CrowdHuman averages 2.4 pairs of *genuinely overlapping* people per image — two orders of
magnitude more than COCO. That is the regime in which greedy NMS provably destroys recall,
so it is the only sensible place to test RQ3.

Annotation format
-----------------
One JSON object per line (``.odgt``)::

    {"ID": "273271,c9db000d5146c15",
     "gtboxes": [{"tag": "person",
                  "fbox": [x, y, w, h],   # full body, amodal (may exit the image)
                  "vbox": [x, y, w, h],   # visible region only
                  "hbox": [x, y, w, h],   # head
                  "extra": {"ignore": 0}}]}

Three format details that must be handled correctly:

* ``fbox`` is **amodal** — it covers the whole body including the occluded part, so it
  routinely extends beyond the image border. Clipping it changes the target definition;
  we keep it intact and clip only at YOLO-export time, where the format demands it.
* ``tag == "mask"`` marks an unannotated crowd region. These are ignore regions, not people.
* Occlusion is not given directly; it is ``area(vbox) / area(fbox)``, which is what makes
  the occlusion-stratified subsets possible.
"""

from __future__ import annotations

import json
from pathlib import Path

from ...core.logging import get_logger
from ...core.types import GroundTruthBox, ImageAnnotation

logger = get_logger(__name__)

#: CrowdHuman ships images in these subdirectories after extraction.
IMAGE_SUBDIRS = ("Images", "images")


def _xywh_to_xyxy(box: list[float]) -> tuple[float, float, float, float]:
    x, y, w, h = (float(v) for v in box)
    return (x, y, x + w, y + h)


def _image_size(path: Path) -> tuple[int, int]:
    """Read image dimensions without decoding pixel data.

    CrowdHuman has 15,000 training images; fully decoding each one to learn its size costs
    minutes, while PIL's lazy header read costs seconds.
    """
    from PIL import Image

    with Image.open(path) as img:
        return img.width, img.height


def find_image(root: Path, image_id: str) -> Path | None:
    """Locate the image file for a CrowdHuman ID, tolerating layout variation."""
    for subdir in IMAGE_SUBDIRS:
        candidate = root / subdir / f"{image_id}.jpg"
        if candidate.exists():
            return candidate
    candidate = root / f"{image_id}.jpg"
    return candidate if candidate.exists() else None


def convert_crowdhuman(
    root: str | Path,
    split: str = "train",
    box_source: str = "full",
    min_height: float = 20.0,
    max_images: int | None = None,
) -> dict[str, ImageAnnotation]:
    """Parse a CrowdHuman ``.odgt`` file into unified annotations.

    Args:
        root: dataset root containing ``annotation_train.odgt`` / ``annotation_val.odgt``
            and an ``Images/`` directory.
        split: ``"train"`` or ``"val"``. CrowdHuman's test annotations are not public, so
            ``val`` is the evaluation split throughout this project.
        box_source: ``"full"`` uses the amodal ``fbox`` (the benchmark standard, and what
            published MR^-2 numbers refer to); ``"visible"`` uses ``vbox``, which is an
            easier task whose numbers are **not** comparable to the literature.
        min_height: annotations shorter than this become ignore regions rather than being
            dropped — see the note in :mod:`pedx.eval.miss_rate` about why deleting them
            corrupts the metric.
        max_images: stop after this many images. Useful for a fast smoke test.

    Returns:
        Image id -> :class:`ImageAnnotation`.

    Raises:
        FileNotFoundError: if the annotation file is missing, with the manual download
            instructions, since CrowdHuman requires accepting a licence and cannot be
            fetched automatically.
    """
    root = Path(root)
    annotation_file = root / f"annotation_{split}.odgt"

    if not annotation_file.exists():
        raise FileNotFoundError(
            f"Missing {annotation_file}.\n"
            "CrowdHuman requires manual download (licence acceptance):\n"
            "  https://www.crowdhuman.org/download.html\n"
            f"Place annotation_{split}.odgt and Images/ under {root}\n"
            "See docs/DATASETS.md for the full walkthrough."
        )

    if box_source not in {"full", "visible"}:
        raise ValueError(f"box_source must be 'full' or 'visible', got {box_source!r}")

    annotations: dict[str, ImageAnnotation] = {}
    n_missing_images = 0
    n_boxes = n_ignore = 0

    with annotation_file.open("r", encoding="utf-8") as fh:
        for line_no, line in enumerate(fh, start=1):
            line = line.strip()
            if not line:
                continue
            if max_images is not None and len(annotations) >= max_images:
                break

            try:
                record = json.loads(line)
            except json.JSONDecodeError:
                logger.warning("Malformed JSON at %s:%d; skipping.", annotation_file.name, line_no)
                continue

            image_id = record["ID"]
            image_path = find_image(root, image_id)
            if image_path is None:
                n_missing_images += 1
                continue

            width, height = _image_size(image_path)
            boxes: list[GroundTruthBox] = []

            for raw in record.get("gtboxes", []):
                tag = raw.get("tag", "person")
                extra = raw.get("extra") or {}

                # "mask" tags and explicit ignore flags are unannotated crowd regions.
                is_ignore = tag != "person" or bool(extra.get("ignore", 0))

                fbox = raw.get("fbox")
                vbox = raw.get("vbox")
                if fbox is None and vbox is None:
                    continue

                full = _xywh_to_xyxy(fbox) if fbox else _xywh_to_xyxy(vbox)
                visible = _xywh_to_xyxy(vbox) if vbox else None
                primary = full if box_source == "full" else (visible or full)

                # Occlusion from the area ratio; falls back to fully-visible when vbox
                # is absent (which happens for a handful of mask regions).
                occlusion = 1.0
                if visible is not None and fbox is not None:
                    full_area = max((full[2] - full[0]) * (full[3] - full[1]), 1e-6)
                    vis_area = max((visible[2] - visible[0]) * (visible[3] - visible[1]), 0.0)
                    occlusion = min(max(vis_area / full_area, 0.0), 1.0)

                if (primary[3] - primary[1]) < min_height:
                    is_ignore = True

                boxes.append(
                    GroundTruthBox(
                        box=primary,
                        visible_box=visible,
                        ignore=is_ignore,
                        occlusion=occlusion,
                        label=0,
                        extra={"hbox": raw.get("hbox"), "tag": tag},
                    )
                )
                n_ignore += int(is_ignore)
                n_boxes += 1

            annotations[image_id] = ImageAnnotation(
                image_id=image_id,
                file_name=str(image_path.relative_to(root)),
                width=width,
                height=height,
                boxes=boxes,
                source="crowdhuman",
            )

    if n_missing_images:
        logger.warning(
            "%d annotated images not found on disk (extract all Images zip parts?).",
            n_missing_images,
        )

    if not annotations:
        raise FileNotFoundError(
            f"Parsed {annotation_file} but matched zero images under {root}. "
            "The Images/ directory is probably missing or incompletely extracted."
        )

    density = sum(a.n_valid for a in annotations.values()) / len(annotations)
    logger.info(
        "CrowdHuman %s: %d images, %d boxes (%d ignore), %.1f persons/image",
        split,
        len(annotations),
        n_boxes,
        n_ignore,
        density,
    )
    return annotations
