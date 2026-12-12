"""YAML-backed configuration.

Dissertation results have to be reproducible six months later, when you no longer remember
which flags you passed. So nothing is configured by ad-hoc CLI arguments alone: every run
resolves a config object, and the exact resolved config is written next to the results.
"""

from __future__ import annotations

import copy
from dataclasses import asdict, dataclass, field, fields, is_dataclass
from pathlib import Path
from typing import Any, TypeVar, get_type_hints

import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[3]
CONFIG_DIR = PROJECT_ROOT / "configs"
DATA_DIR = PROJECT_ROOT / "data"
RUNS_DIR = PROJECT_ROOT / "runs"

T = TypeVar("T")


def load_yaml(path: str | Path) -> dict[str, Any]:
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Config not found: {path}")
    with path.open("r", encoding="utf-8") as fh:
        data = yaml.safe_load(fh) or {}
    if not isinstance(data, dict):
        raise ValueError(f"{path} must contain a YAML mapping at the top level.")
    return data


def _deep_merge(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    """Recursively merge *override* into *base* without mutating either."""
    out = copy.deepcopy(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(out.get(key), dict):
            out[key] = _deep_merge(out[key], value)
        else:
            out[key] = copy.deepcopy(value)
    return out


def resolve_yaml(path: str | Path) -> dict[str, Any]:
    """Load a YAML file, honouring a top-level ``_base_`` inheritance key.

    ``_base_`` may be a single path or a list, resolved relative to the child file. This is
    what lets ``configs/models/yolo11m.yaml`` say "same as yolo11s but bigger" in three lines
    instead of duplicating every hyper-parameter.
    """
    path = Path(path)
    raw = load_yaml(path)
    bases = raw.pop("_base_", None)
    if bases is None:
        return raw
    if isinstance(bases, str):
        bases = [bases]

    merged: dict[str, Any] = {}
    for base in bases:
        merged = _deep_merge(merged, resolve_yaml((path.parent / base).resolve()))
    return _deep_merge(merged, raw)


def from_dict(cls: type[T], data: dict[str, Any]) -> T:
    """Build a (possibly nested) dataclass from a plain dict, ignoring unknown keys.

    Unknown keys are collected into ``extra`` rather than silently dropped, so a typo in a
    config surfaces instead of producing a mysteriously default-valued run.

    Field types are resolved with :func:`typing.get_type_hints` rather than read off
    ``Field.type``. This module uses ``from __future__ import annotations``, which makes
    every annotation a *string* at runtime — so an ``is_dataclass(field.type)`` check would
    be testing ``is_dataclass("DatasetConfig")``, always False, and nested configs would
    silently stay as plain dicts.
    """
    if not is_dataclass(cls):
        raise TypeError(f"{cls} is not a dataclass")

    try:
        hints = get_type_hints(cls)
    except Exception:  # noqa: BLE001 - fall back to raw annotations if resolution fails
        hints = {f.name: f.type for f in fields(cls)}

    known = {f.name for f in fields(cls)}
    kwargs: dict[str, Any] = {}
    unknown: dict[str, Any] = {}

    for key, value in data.items():
        if key not in known:
            unknown[key] = value
            continue
        ftype = hints.get(key)
        if is_dataclass(ftype) and isinstance(ftype, type) and isinstance(value, dict):
            kwargs[key] = from_dict(ftype, value)
        else:
            kwargs[key] = value

    obj = cls(**kwargs)
    if unknown and hasattr(obj, "extra"):
        obj.extra.update(unknown)  # type: ignore[attr-defined]
    return obj


@dataclass
class ModelConfig:
    """How to build and run one detector."""

    name: str
    #: Which adapter to use: "ultralytics" or "torchvision".
    backend: str = "ultralytics"
    #: Checkpoint or architecture id, e.g. "yolo11s.pt" or "fasterrcnn_resnet50_fpn_v2".
    weights: str = "yolo11n.pt"
    #: Square inference size. Pedestrian recall is very sensitive to this, so it is a
    #: first-class benchmark axis rather than a hidden default.
    imgsz: int = 640
    conf: float = 0.001  # Low for evaluation: mAP/MR need the full precision-recall curve.
    iou: float = 0.65  # NMS IoU threshold.
    max_det: int = 300  # Crowded scenes routinely exceed the usual default of 100.
    half: bool = False
    family: str = "one-stage"  # Reported in the comparison table.
    extra: dict[str, Any] = field(default_factory=dict)


@dataclass
class TrainConfig:
    """Fine-tuning hyper-parameters."""

    epochs: int = 50
    batch: int = 16
    imgsz: int = 640
    lr0: float = 0.01
    lrf: float = 0.01
    optimizer: str = "auto"
    patience: int = 15
    workers: int = 8
    cos_lr: bool = True
    warmup_epochs: float = 3.0
    #: Augmentation. Mosaic is disabled for the final epochs because it fabricates
    #: unrealistic crowd densities that hurt localisation precision.
    mosaic: float = 1.0
    close_mosaic: int = 10
    mixup: float = 0.0
    scale: float = 0.5
    fliplr: float = 0.5
    hsv_v: float = 0.4
    seed: int = 42
    deterministic: bool = True
    extra: dict[str, Any] = field(default_factory=dict)


@dataclass
class DatasetConfig:
    """Where a dataset lives and how to interpret its annotations."""

    name: str
    converter: str  # "crowdhuman" | "widerperson" | "mot" | "citypersons"
    root: str = ""
    #: Which box to train/evaluate against. CrowdHuman gives both; "full" (amodal) is the
    #: benchmark standard, "visible" is easier and not comparable to published numbers.
    box_source: str = "full"
    #: Ignore annotations below this pixel height entirely (too small to be learnable).
    min_height: float = 20.0
    url: str = ""
    notes: str = ""
    extra: dict[str, Any] = field(default_factory=dict)


@dataclass
class EvalConfig:
    """Evaluation protocol.

    The defaults encode the standard pedestrian-detection protocol so results are
    comparable with published tables rather than being bespoke to this project.
    """

    #: MR^-2 averages miss rate over 9 log-spaced FPPI points in [1e-2, 1e0] (Dollar et al.).
    fppi_range: tuple[float, float] = (1e-2, 1.0)
    n_fppi_points: int = 9
    iou_threshold: float = 0.5
    #: Occlusion-stratified subsets, as (name, min_height, max_height, min_vis, max_vis).
    #: "Reasonable" is the headline number every pedestrian paper reports.
    subsets: dict[str, Any] = field(default_factory=dict)
    extra: dict[str, Any] = field(default_factory=dict)


@dataclass
class ExperimentConfig:
    """One complete, reproducible experiment."""

    name: str
    dataset: DatasetConfig
    models: list[ModelConfig] = field(default_factory=list)
    train: TrainConfig = field(default_factory=TrainConfig)
    eval: EvalConfig = field(default_factory=EvalConfig)
    device: str = "auto"
    seed: int = 42
    extra: dict[str, Any] = field(default_factory=dict)

    @classmethod
    def from_yaml(cls, path: str | Path) -> ExperimentConfig:
        raw = resolve_yaml(path)

        dataset_raw = raw.pop("dataset", {})
        if isinstance(dataset_raw, str):  # allow "dataset: crowdhuman" shorthand
            dataset_raw = resolve_yaml(CONFIG_DIR / "datasets" / f"{dataset_raw}.yaml")

        models_raw = raw.pop("models", [])
        models: list[ModelConfig] = []
        for entry in models_raw:
            if isinstance(entry, str):  # allow a list of model config names
                entry = resolve_yaml(CONFIG_DIR / "models" / f"{entry}.yaml")
            models.append(from_dict(ModelConfig, entry))

        cfg = from_dict(
            cls,
            {
                **raw,
                "dataset": dataset_raw,
                "train": raw.get("train", {}),
                "eval": raw.get("eval", {}),
            },
        )
        cfg.models = models
        return cfg

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def save(self, path: str | Path) -> None:
        """Persist the *resolved* config beside the results it produced."""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("w", encoding="utf-8") as fh:
            yaml.safe_dump(self.to_dict(), fh, sort_keys=False, default_flow_style=False)
