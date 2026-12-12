"""Dataset registry: one entry point from a config name to loaded annotations."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from typing import Any

from ..core.config import DatasetConfig
from ..core.logging import get_logger
from ..core.types import ImageAnnotation
from .converters.crowdhuman import convert_crowdhuman
from .converters.mot import convert_mot
from .converters.widerperson import convert_widerperson

logger = get_logger(__name__)

def load_synthetic(
    root: str | Path,
    split: str = "val",
    max_images: int | None = None,
    **_: Any,
) -> dict[str, ImageAnnotation]:
    """Load the synthetic benchmark from the pickle written by ``pedx data synth``.

    Read back from disk rather than regenerated on demand, so evaluation sees exactly the
    images that were rendered. Regenerating would re-randomise: the boxes would no longer
    correspond to the JPEGs on disk, and every metric would be silently meaningless.

    Args:
        root: the directory ``pedx data synth`` wrote to.
        split: ignored — the synthetic set is not pre-split. Callers wanting a split should
            use :func:`pedx.data.export.split_annotations`.
        max_images: cap.
    """
    import pickle

    root = Path(root)
    path = root / "annotations.pkl"
    if not path.exists():
        raise FileNotFoundError(
            f"{path} not found. Generate the synthetic dataset first:\n  pedx data synth"
        )

    with path.open("rb") as fh:
        annotations: dict[str, ImageAnnotation] = pickle.load(fh)

    if max_images is not None:
        annotations = dict(list(annotations.items())[:max_images])

    logger.info("Synthetic dataset: %d images from %s", len(annotations), path)
    return annotations


CONVERTERS: dict[str, Callable[..., dict[str, ImageAnnotation]]] = {
    "crowdhuman": convert_crowdhuman,
    "widerperson": convert_widerperson,
    "mot": convert_mot,
    "synthetic": load_synthetic,
}

#: What each dataset contributes, and how to get it. Printed by ``pedx data list`` so the
#: download instructions live with the code rather than only in the write-up.
DATASET_INFO: dict[str, dict[str, Any]] = {
    "crowdhuman": {
        "role": "Primary benchmark — dense crowds, occlusion labels",
        "persons_per_image": 22.6,
        "download": "https://www.crowdhuman.org/download.html",
        "manual": True,
        "size_gb": 4.5,
        "note": "Requires licence acceptance. Provides full-body AND visible boxes.",
    },
    "widerperson": {
        "role": "Cross-dataset generalisation — malls, parks, streets",
        "persons_per_image": 29.9,
        "download": "http://www.cbsr.ia.ac.cn/users/sfzhang/WiderPerson/",
        "manual": True,
        "size_gb": 1.5,
        "note": "Requires a request form. Has a separate 'rider' class; see the converter.",
    },
    "mot": {
        "role": "Video + tracking metrics — MOT20-01 is a railway station concourse",
        "persons_per_image": 100.0,
        "download": "https://motchallenge.net/data/MOT20.zip",
        "manual": False,
        "size_gb": 5.0,
        "note": "Direct download, no registration. Only the train split has public labels.",
    },
    "synthetic": {
        "role": "Controlled experiment — occlusion as an independent variable",
        "persons_per_image": 13.0,
        "download": "generated locally",
        "manual": False,
        "size_gb": 0.05,
        "note": "No download needed. Run `pedx data synth` to generate.",
    },
}


def load_dataset(
    config: DatasetConfig,
    split: str = "train",
    max_images: int | None = None,
    **overrides: Any,
) -> dict[str, ImageAnnotation]:
    """Load a dataset described by *config*.

    Args:
        config: dataset configuration; ``config.converter`` selects the parser.
        split: dataset split.
        max_images: cap, for smoke tests.
        **overrides: forwarded to the converter (e.g. ``frame_stride``, ``rider_policy``).

    Raises:
        ValueError: on an unknown converter.
        FileNotFoundError: from the converter, with download instructions attached.
    """
    if config.converter not in CONVERTERS:
        raise ValueError(
            f"Unknown converter {config.converter!r}. Available: {sorted(CONVERTERS)}"
        )

    root = Path(config.root)
    if not root.exists():
        info = DATASET_INFO.get(config.converter, {})
        raise FileNotFoundError(
            f"Dataset root {root} does not exist.\n"
            f"Download: {info.get('download', 'see docs/DATASETS.md')}\n"
            f"Then set `root:` in the dataset config."
        )

    kwargs: dict[str, Any] = {
        "root": root,
        "split": split,
        "min_height": config.min_height,
        "max_images": max_images,
        **config.extra,
        **overrides,
    }

    # Only CrowdHuman distinguishes full-body from visible boxes.
    if config.converter == "crowdhuman":
        kwargs["box_source"] = config.box_source
    else:
        kwargs.pop("box_source", None)

    # Drop anything the chosen converter does not accept, so a shared config block does not
    # break a converter with a narrower signature.
    import inspect

    accepted = set(inspect.signature(CONVERTERS[config.converter]).parameters)
    filtered = {k: v for k, v in kwargs.items() if k in accepted}
    dropped = set(kwargs) - set(filtered)
    if dropped:
        logger.debug("%s ignores config keys: %s", config.converter, sorted(dropped))

    return CONVERTERS[config.converter](**filtered)


def describe_datasets() -> list[dict[str, Any]]:
    """Rows for ``pedx data list``."""
    return [
        {
            "Dataset": name,
            "Role": info["role"],
            "Persons/img": info["persons_per_image"],
            "Size (GB)": info["size_gb"],
            "Manual?": "yes" if info["manual"] else "no",
        }
        for name, info in DATASET_INFO.items()
    ]
