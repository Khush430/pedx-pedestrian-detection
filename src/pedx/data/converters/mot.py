"""MOTChallenge converter (MOT17 / MOT20) — the video and tracking arm.

MOT20 is the closest public data to this project's stated use case: sequence MOT20-01 is a
**crowded indoor railway station concourse**, and MOT20-02/03 are dense pedestrian streams at
up to 246 people per frame. It contributes three things the still-image datasets cannot:

1. **Video.** Real-time performance is a property of a stream, not of independent images.
2. **Identity.** Tracking metrics (MOTA / IDF1) need continuous ground truth, and they
   measure something detection metrics cannot: whether the system can *count* people over
   time without double-counting.
3. **Extreme density.** MOT20 exceeds even CrowdHuman, so it is where the RQ3 effect should
   be largest — a useful directional prediction to state and then test.

Annotation format
-----------------
``gt/gt.txt``, one comma-separated row per box::

    frame, track_id, x, y, w, h, conf, class, visibility

* ``conf`` is 0/1 in ground truth and acts as a **consider** flag, not a confidence.
* ``class`` distinguishes pedestrians from distractors (see :data:`CLASS_MAP`).
* ``visibility`` in ``[0, 1]`` is given directly, so no area-ratio estimate is needed —
  MOT is the most reliable source for the occlusion-stratified analysis.
"""

from __future__ import annotations

import configparser
from pathlib import Path

from ...core.logging import get_logger
from ...core.types import GroundTruthBox, ImageAnnotation

logger = get_logger(__name__)

#: MOTChallenge class ids. Only class 1 is a target; the rest are distractors that must be
#: ignored rather than treated as background — a reflection or a mannequin genuinely looks
#: like a person, and penalising a detector for finding one is not a meaningful measurement.
CLASS_MAP: dict[int, tuple[str, bool]] = {
    1: ("pedestrian", False),
    2: ("person_on_vehicle", True),
    3: ("car", True),
    4: ("bicycle", True),
    5: ("motorbike", True),
    6: ("non_motorised_vehicle", True),
    7: ("static_person", True),
    8: ("distractor", True),
    9: ("occluder", True),
    10: ("occluder_on_ground", True),
    11: ("occluder_full", True),
    12: ("reflection", True),
    13: ("crowd", True),
}


def read_sequence_info(sequence_dir: Path) -> dict[str, str]:
    """Read ``seqinfo.ini``, which holds frame size, count and rate.

    Frame rate matters here: a claim of "real-time" must be relative to the *source* rate.
    Running at 30 FPS is real-time for a 25 FPS camera and is not for a 60 FPS one.
    """
    info_path = sequence_dir / "seqinfo.ini"
    if not info_path.exists():
        return {}
    parser = configparser.ConfigParser()
    parser.read(info_path)
    return dict(parser["Sequence"]) if "Sequence" in parser else {}


def convert_mot_sequence(
    sequence_dir: str | Path,
    min_height: float = 20.0,
    min_visibility: float = 0.0,
    frame_stride: int = 1,
) -> dict[str, ImageAnnotation]:
    """Convert one MOT sequence into per-frame annotations.

    Args:
        sequence_dir: e.g. ``data/raw/MOT20/train/MOT20-01``.
        min_height: shorter boxes become ignore regions.
        min_visibility: boxes below this visibility become ignore regions. Left at 0 so all
            occlusion strata are available for analysis.
        frame_stride: keep every *n*-th frame. MOT20 sequences are highly redundant at 25
            FPS; a stride of 5 cuts evaluation cost with almost no change in the metric.

    Returns:
        ``"<sequence>/<frame:06d>"`` -> :class:`ImageAnnotation`.
    """
    sequence_dir = Path(sequence_dir)
    gt_path = sequence_dir / "gt" / "gt.txt"
    image_dir = sequence_dir / "img1"

    if not gt_path.exists():
        raise FileNotFoundError(
            f"Missing {gt_path}. MOT20 is a free direct download:\n"
            "  https://motchallenge.net/data/MOT20.zip\n"
            "Note: only the 'train' split has public ground truth."
        )
    if not image_dir.exists():
        raise FileNotFoundError(f"Missing image directory {image_dir}.")

    info = read_sequence_info(sequence_dir)
    width = int(info.get("imwidth", 0)) or None
    height = int(info.get("imheight", 0)) or None

    if width is None or height is None:
        from PIL import Image

        first = sorted(image_dir.glob("*.jpg"))
        if not first:
            raise FileNotFoundError(f"No JPEG frames in {image_dir}.")
        with Image.open(first[0]) as img:
            width, height = img.width, img.height

    sequence_name = sequence_dir.name
    per_frame: dict[int, list[GroundTruthBox]] = {}
    n_rows = n_ignore = 0

    for line in gt_path.read_text().splitlines():
        parts = line.strip().split(",")
        if len(parts) < 6:
            continue

        try:
            frame = int(float(parts[0]))
            x, y, w, h = (float(v) for v in parts[2:6])
            consider = int(float(parts[6])) if len(parts) > 6 else 1
            class_id = int(float(parts[7])) if len(parts) > 7 else 1
            visibility = float(parts[8]) if len(parts) > 8 else 1.0
        except ValueError:
            continue

        n_rows += 1
        if frame_stride > 1 and (frame - 1) % frame_stride != 0:
            continue

        _, class_is_ignore = CLASS_MAP.get(class_id, ("unknown", True))
        is_ignore = class_is_ignore or consider == 0 or h < min_height or visibility < min_visibility

        # MOT boxes are (x, y, w, h) with the origin at the top-left.
        per_frame.setdefault(frame, []).append(
            GroundTruthBox(
                box=(x, y, x + w, y + h),
                visible_box=None,
                ignore=is_ignore,
                occlusion=max(0.0, min(1.0, visibility)),
                label=0,
                extra={"track_id": int(float(parts[1])), "mot_class": class_id},
            )
        )
        n_ignore += int(is_ignore)

    annotations: dict[str, ImageAnnotation] = {}
    for frame, boxes in sorted(per_frame.items()):
        file_name = f"img1/{frame:06d}.jpg"
        if not (sequence_dir / file_name).exists():
            continue
        annotations[f"{sequence_name}/{frame:06d}"] = ImageAnnotation(
            image_id=f"{sequence_name}/{frame:06d}",
            file_name=file_name,
            width=int(width),
            height=int(height),
            boxes=boxes,
            source=f"mot:{sequence_name}",
        )

    density = (
        sum(a.n_valid for a in annotations.values()) / len(annotations) if annotations else 0.0
    )
    logger.info(
        "%s: %d frames kept (stride %d), %d rows, %d ignore, %.1f persons/frame @ %s FPS",
        sequence_name,
        len(annotations),
        frame_stride,
        n_rows,
        n_ignore,
        density,
        info.get("framerate", "?"),
    )
    return annotations


def convert_mot(
    root: str | Path,
    split: str = "train",
    sequences: list[str] | None = None,
    min_height: float = 20.0,
    frame_stride: int = 1,
    max_images: int | None = None,
) -> dict[str, ImageAnnotation]:
    """Convert every sequence in a MOT split.

    Args:
        root: e.g. ``data/raw/MOT20``.
        split: ``"train"`` (the only split with public ground truth) or ``"test"``.
        sequences: restrict to these sequence names, e.g. ``["MOT20-01"]`` for the station
            concourse alone.
        min_height: shorter boxes become ignore regions.
        frame_stride: temporal subsampling.
        max_images: global cap across sequences.
    """
    root = Path(root)
    split_dir = root / split
    if not split_dir.exists():
        raise FileNotFoundError(f"Missing {split_dir}.")

    available = sorted(d for d in split_dir.iterdir() if d.is_dir())
    if sequences:
        wanted = set(sequences)
        available = [d for d in available if d.name in wanted]
        missing = wanted - {d.name for d in available}
        if missing:
            logger.warning("Requested sequences not found: %s", sorted(missing))

    merged: dict[str, ImageAnnotation] = {}
    for sequence_dir in available:
        if max_images is not None and len(merged) >= max_images:
            break
        try:
            merged.update(
                convert_mot_sequence(
                    sequence_dir, min_height=min_height, frame_stride=frame_stride
                )
            )
        except FileNotFoundError as exc:
            logger.warning("Skipping %s: %s", sequence_dir.name, exc)

    if max_images is not None:
        merged = dict(list(merged.items())[:max_images])

    logger.info("MOT %s: %d frames from %d sequences", split, len(merged), len(available))
    return merged
