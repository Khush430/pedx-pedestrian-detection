"""Detectors behind one uniform interface."""

from .base import Detector, ModelMeta, resolve_weights
from .factory import BACKENDS, build_detector, build_from_name
from .torchvision_adapter import TorchvisionDetector
from .ultralytics_adapter import UltralyticsDetector

__all__ = [
    "BACKENDS",
    "Detector",
    "ModelMeta",
    "TorchvisionDetector",
    "UltralyticsDetector",
    "build_detector",
    "build_from_name",
    "resolve_weights",
]
