"""WiderPerson converter — the scene-diversity arm of the benchmark.

CrowdHuman is dense but its images come from web search, which skews towards photogenic
crowds. WiderPerson is drawn from surveillance-style and street imagery across malls, parks,
stations and plazas, which is much closer to the deployment setting this project targets.
Training on CrowdHuman and evaluating on WiderPerson is therefore a **cross-dataset
generalisation test** — evidence that results are not an artefact of one dataset's
idiosyncrasies, which is exactly the criticism a viva panel raises about single-dataset work.

Annotation format
-----------------
One text file per image, ``Annotations/<image>.jpg.txt``::

    <count>
    <class> x1 y1 x2 y2
    ...

Class codes:

===  ==========================  ====================================
1    pedestrian                  a person, required
2    rider                       cyclist/motorcyclist — see note below
3    partially-visible person     heavily occluded, required
4    ignore region                ignore
5    crowd                        ignore
===  ==========================  ====================================

The **rider** class is a genuine annotation-protocol conflict: CrowdHuman labels cyclists as
persons, WiderPerson gives them their own class. Left unhandled, a model trained on
CrowdHuman is penalised for correctly finding a cyclist. We map riders to ignore by default
so the cross-dataset comparison is not corrupted by a labelling disagreement, and expose the
choice as *rider_policy* because it is a decision the write-up should state explicitly.
"""

from __future__ import annotations

from pathlib import Path

from ...core.logging import get_logger
from ...core.types import GroundTruthBox, ImageAnnotation

logger = get_logger(__name__)

CLASS_PEDESTRIAN = 1
CLASS_RIDER = 2
CLASS_PARTIAL = 3
CLASS_IGNORE = 4
CLASS_CROWD = 5

CLASS_NAMES = {
    CLASS_PEDESTRIAN: "pedestrian",
    CLASS_RIDER: "rider",
    CLASS_PARTIAL: "partially-visible",
    CLASS_IGNORE: "ignore-region",
    CLASS_CROWD: "crowd",
}

#: Partially-visible boxes carry no visibility number, so we assign the midpoint of the
#: "Heavy" occlusion band [0.20, 0.65]. Stated here rather than buried as a magic number,
#: because it does affect which subset those boxes land in.
PARTIAL_VISIBILITY = 0.42


def convert_widerperson(
    root: str | Path,
    split: str = "train",
    min_height: float = 20.0,
    rider_policy: str = "ignore",
    max_images: int | None = None,
) -> dict[str, ImageAnnotation]:
    """Parse WiderPerson annotations into the unified format.

    Args:
        root: dataset root containing ``Images/``, ``Annotations/`` and ``train.txt`` /
            ``val.txt``.
        split: ``"train"`` or ``"val"``. WiderPerson's test labels are withheld.
        min_height: shorter boxes become ignore regions.
        rider_policy: ``"ignore"`` (default, protects the cross-dataset comparison),
            ``"person"`` (count riders as pedestrians, matching CrowdHuman's protocol), or
            ``"drop"`` (remove entirely — not recommended, it turns riders into false
            positives).
        max_images: cap for smoke tests.

    Returns:
        Image id -> :class:`ImageAnnotation`.
    """
    root = Path(root)
    split_file = root / f"{split}.txt"

    if not split_file.exists():
        raise FileNotFoundError(
            f"Missing {split_file}.\n"
            "WiderPerson requires manual download (Google Drive form):\n"
            "  http://www.cbsr.ia.ac.cn/users/sfzhang/WiderPerson/\n"
            "See docs/DATASETS.md."
        )

    if rider_policy not in {"ignore", "person", "drop"}:
        raise ValueError(f"rider_policy must be ignore|person|drop, got {rider_policy!r}")

    from PIL import Image

    image_ids = [line.strip() for line in split_file.read_text().splitlines() if line.strip()]
    if max_images is not None:
        image_ids = image_ids[:max_images]

    annotations: dict[str, ImageAnnotation] = {}
    class_counts: dict[int, int] = dict.fromkeys(CLASS_NAMES, 0)
    n_missing = 0

    for image_id in image_ids:
        image_path = root / "Images" / f"{image_id}.jpg"
        label_path = root / "Annotations" / f"{image_id}.jpg.txt"

        if not image_path.exists() or not label_path.exists():
            n_missing += 1
            continue

        with Image.open(image_path) as img:
            width, height = img.width, img.height

        lines = label_path.read_text().splitlines()
        if not lines:
            continue

        boxes: list[GroundTruthBox] = []
        # First line is the count; trust the actual number of rows over the header, which
        # is occasionally inconsistent in the released files.
        for row in lines[1:]:
            parts = row.split()
            if len(parts) < 5:
                continue

            try:
                class_id = int(parts[0])
                x1, y1, x2, y2 = (float(v) for v in parts[1:5])
            except ValueError:
                logger.debug("Unparseable row in %s: %r", label_path.name, row)
                continue

            class_counts[class_id] = class_counts.get(class_id, 0) + 1

            if class_id == CLASS_RIDER and rider_policy == "drop":
                continue

            is_ignore = class_id in {CLASS_IGNORE, CLASS_CROWD} or (
                class_id == CLASS_RIDER and rider_policy == "ignore"
            )

            if (y2 - y1) < min_height:
                is_ignore = True

            occlusion = PARTIAL_VISIBILITY if class_id == CLASS_PARTIAL else 1.0

            boxes.append(
                GroundTruthBox(
                    box=(x1, y1, x2, y2),
                    visible_box=None,
                    ignore=is_ignore,
                    occlusion=occlusion,
                    label=0,
                    extra={"widerperson_class": CLASS_NAMES.get(class_id, str(class_id))},
                )
            )

        annotations[image_id] = ImageAnnotation(
            image_id=image_id,
            file_name=str(image_path.relative_to(root)),
            width=width,
            height=height,
            boxes=boxes,
            source="widerperson",
        )

    if n_missing:
        logger.warning("%d WiderPerson images or label files missing.", n_missing)
    if not annotations:
        raise FileNotFoundError(f"No usable WiderPerson images found under {root}.")

    density = sum(a.n_valid for a in annotations.values()) / len(annotations)
    logger.info(
        "WiderPerson %s: %d images, %.1f persons/image; class counts %s (rider_policy=%s)",
        split,
        len(annotations),
        density,
        {CLASS_NAMES[k]: v for k, v in class_counts.items() if k in CLASS_NAMES},
        rider_policy,
    )
    return annotations
