"""Tests for the detector adapters.

These are contract tests over the :class:`~pedx.models.base.Detector` interface. They use a
tiny pretrained YOLO, so they need a one-off download; they are skipped when it is
unavailable rather than failing an offline run.

The `iou` override tests exist because of a real bug: ``predict()`` passed ``iou=`` explicitly
*and* forwarded ``**overrides`` containing the same key, raising "got multiple values for
keyword argument 'iou'". Nothing in the unit tests caught it because it only fires when a
caller passes ``iou`` — which is exactly what the real-time pipeline does on every frame. The
entire live detection path was broken.
"""

from __future__ import annotations

import numpy as np
import pytest

from pedx.core.config import ModelConfig
from pedx.core.device import resolve_device
from pedx.core.types import Detections


@pytest.fixture(scope="module")
def detector():
    """A loaded nano detector, or a skip if the weights cannot be fetched."""
    from pedx.models.factory import build_detector

    config = ModelConfig(
        name="yolo11n-test", backend="ultralytics", weights="yolo11n.pt",
        imgsz=320, conf=0.25, iou=0.6, max_det=100,
    )
    try:
        model = build_detector(config, resolve_device(), load=True)
    except Exception as exc:  # noqa: BLE001 - offline or download blocked
        pytest.skip(f"Could not load yolo11n.pt: {exc}")
    yield model
    model.unload()


@pytest.fixture(scope="module")
def frame() -> np.ndarray:
    """A synthetic crowd frame. Content does not matter for interface contracts."""
    from pedx.data.synthetic import generate_crowd_image

    image, _ = generate_crowd_image(
        width=640, height=384, n_people=6, target_overlap=0.4,
        rng=np.random.default_rng(0),
    )
    return image


class TestDetectorContract:
    def test_predict_returns_wellformed_detections(self, detector, frame):
        result = detector.predict(frame)
        assert isinstance(result, Detections)
        assert result.boxes.shape[1] == 4
        assert len(result.boxes) == len(result.scores) == len(result.labels)
        assert np.all(result.scores >= 0) and np.all(result.scores <= 1)

    def test_boxes_are_xyxy_and_ordered(self, detector, frame):
        result = detector.predict(frame, conf=0.01)
        if len(result) == 0:
            pytest.skip("no detections on the synthetic frame")
        assert np.all(result.boxes[:, 2] >= result.boxes[:, 0])
        assert np.all(result.boxes[:, 3] >= result.boxes[:, 1])

    def test_boxes_lie_within_the_frame(self, detector, frame):
        height, width = frame.shape[:2]
        result = detector.predict(frame, conf=0.01)
        if len(result) == 0:
            pytest.skip("no detections on the synthetic frame")
        # A small tolerance: some heads regress marginally outside the image.
        assert result.boxes[:, 0].min() >= -2 and result.boxes[:, 1].min() >= -2
        assert result.boxes[:, 2].max() <= width + 2
        assert result.boxes[:, 3].max() <= height + 2


class TestOverrides:
    """Regression tests for the duplicate-keyword bug described in the module docstring."""

    def test_predict_accepts_an_iou_override(self, detector, frame):
        # The exact call the real-time pipeline makes every frame.
        result = detector.predict(frame, conf=0.3, iou=0.5, imgsz=320, max_det=50)
        assert isinstance(result, Detections)

    def test_predict_raw_accepts_an_iou_override(self, detector, frame):
        result = detector.predict_raw(frame, conf=0.01, iou=0.5, max_det=500)
        assert isinstance(result, Detections)

    def test_predict_accepts_each_override_individually(self, detector, frame):
        for kwargs in ({"conf": 0.4}, {"iou": 0.7}, {"imgsz": 320}, {"max_det": 10}):
            assert isinstance(detector.predict(frame, **kwargs), Detections)

    def test_max_det_override_is_respected(self, detector, frame):
        assert len(detector.predict(frame, conf=0.01, max_det=3)) <= 3

    def test_higher_confidence_never_yields_more_detections(self, detector, frame):
        low = len(detector.predict(frame, conf=0.05))
        high = len(detector.predict(frame, conf=0.9))
        assert high <= low


class TestRawCandidates:
    def test_raw_yields_at_least_as_many_as_suppressed(self, detector, frame):
        """`predict_raw` must disable suppression, or the NMS ablation is meaningless.

        If this ever fails, every RQ3 number is being computed on already-suppressed
        candidates and the ablation compares nothing.
        """
        raw = detector.predict_raw(frame, conf=0.01, max_det=1000)
        suppressed = detector.predict(frame, conf=0.01, iou=0.6, max_det=1000)
        assert len(raw) >= len(suppressed)


class TestMetadata:
    def test_meta_is_populated(self, detector):
        meta = detector.meta
        assert meta.name and meta.backend == "ultralytics"
        assert meta.family in {"one-stage", "two-stage", "transformer"}
        assert meta.n_params_m and meta.n_params_m > 0

    def test_unload_then_use_raises_clearly(self, frame):
        from pedx.models.factory import build_detector

        config = ModelConfig(name="tmp", weights="yolo11n.pt", imgsz=320)
        try:
            model = build_detector(config, resolve_device(), load=True)
        except Exception as exc:  # noqa: BLE001
            pytest.skip(f"Could not load yolo11n.pt: {exc}")

        model.unload()
        with pytest.raises(RuntimeError, match="before load"):
            model.predict(frame)


class TestFactory:
    def test_unknown_backend_raises(self):
        from pedx.models.factory import build_detector

        with pytest.raises(ValueError, match="Unknown backend"):
            build_detector(ModelConfig(name="x", backend="nonsense"), resolve_device(), load=False)

    def test_torchvision_names_route_to_torchvision(self):
        # load=False is not exposed by build_from_name, so just check the routing logic.
        from pedx.models.torchvision_adapter import SUPPORTED, TorchvisionDetector

        assert "fasterrcnn_resnet50_fpn_v2" in SUPPORTED
        assert issubclass(TorchvisionDetector, __import__("pedx.models.base", fromlist=["Detector"]).Detector)
