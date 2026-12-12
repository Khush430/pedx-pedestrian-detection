"""Cross-cutting foundations: device resolution, configuration, types, logging."""

from .config import (
    CONFIG_DIR,
    DATA_DIR,
    PROJECT_ROOT,
    RUNS_DIR,
    DatasetConfig,
    EvalConfig,
    ExperimentConfig,
    ModelConfig,
    TrainConfig,
    resolve_yaml,
)
from .device import DeviceInfo, empty_cache, resolve_device, synchronize
from .logging import banner, console, get_logger, print_table, setup_logging
from .types import Detections, GroundTruthBox, ImageAnnotation

__all__ = [
    "CONFIG_DIR",
    "DATA_DIR",
    "PROJECT_ROOT",
    "RUNS_DIR",
    "DatasetConfig",
    "Detections",
    "DeviceInfo",
    "EvalConfig",
    "ExperimentConfig",
    "GroundTruthBox",
    "ImageAnnotation",
    "ModelConfig",
    "TrainConfig",
    "banner",
    "console",
    "empty_cache",
    "get_logger",
    "print_table",
    "resolve_device",
    "resolve_yaml",
    "setup_logging",
    "synchronize",
]
