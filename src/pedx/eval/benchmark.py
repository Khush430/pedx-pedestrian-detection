"""Benchmark orchestration: run models over a dataset and compute every metric.

Two efficiency decisions here are also *fairness* decisions:

1. **Inference runs once per model; every NMS variant reuses the cached candidates.** Running
   the network again per variant would be slower and would let non-determinism (augmentation
   state, non-deterministic kernels) leak into a comparison that is supposed to isolate
   post-processing alone.
2. **Accuracy and speed are measured in separate passes.** The accuracy pass loads images
   from disk and pushes ``max_det`` to 300+ with a near-zero confidence threshold, both of
   which are irrelevant to deployment throughput. Timing that pass would understate real FPS
   substantially. The speed pass instead times the model on pre-loaded frames at deployment
   settings.
"""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from tqdm import tqdm

from ..core.config import EvalConfig, ModelConfig
from ..core.device import DeviceInfo, resolve_device
from ..core.logging import banner, get_logger
from ..core.types import Detections, ImageAnnotation
from ..models.base import Detector
from ..models.factory import build_detector
from ..nms import NMS_VARIANTS, apply_nms
from .coco_eval import coco_evaluate
from .miss_rate import (
    STANDARD_SUBSETS,
    accumulate,
    evaluate_all_subsets,
    jaccard_index,
    miss_rate_fppi_curve,
)
from .speed import LatencyStats, SpeedReport, hardware_fingerprint, time_callable

logger = get_logger(__name__)


def _load_image(root: Path, annotation: ImageAnnotation) -> np.ndarray | None:
    path = root / annotation.file_name
    image = cv2.imread(str(path))
    if image is None:
        logger.warning("Could not read %s", path)
    return image


def run_inference(
    detector: Detector,
    annotations: dict[str, ImageAnnotation],
    dataset_root: str | Path,
    raw: bool = False,
    progress: bool = True,
    conf: float = 0.001,
    max_det: int = 300,
) -> dict[str, Detections]:
    """Run a detector over every annotated image.

    Args:
        detector: a loaded detector.
        annotations: the evaluation set.
        dataset_root: prefix for ``annotation.file_name``.
        raw: use :meth:`Detector.predict_raw` (suppression disabled) to capture candidates
            for the NMS ablation.
        progress: show a progress bar.
        conf: confidence floor. Keep this very low for evaluation — MR^-2 and AP both need
            the full precision-recall curve, and a threshold of 0.25 truncates it, which
            *improves* the apparent metric for the wrong reason.
        max_det: detection cap per image.

    Returns:
        Image id -> detections.
    """
    dataset_root = Path(dataset_root)
    predictions: dict[str, Detections] = {}

    items = list(annotations.items())
    iterator = tqdm(items, desc=f"{detector.name} inference", disable=not progress, unit="img")

    for image_id, annotation in iterator:
        image = _load_image(dataset_root, annotation)
        if image is None:
            continue
        fn = detector.predict_raw if raw else detector.predict
        predictions[image_id] = fn(image, conf=conf, max_det=max_det)

    return predictions


def measure_speed(
    detector: Detector,
    annotations: dict[str, ImageAnnotation],
    dataset_root: str | Path,
    device_info: DeviceInfo,
    n_images: int = 20,
    n_warmup: int = 10,
    n_runs: int = 50,
    deployment_conf: float = 0.35,
    deployment_max_det: int = 100,
) -> SpeedReport:
    """Time a detector at *deployment* settings on real images.

    Real images matter: latency depends on how many candidates survive to NMS, and a blank
    or synthetic frame produces almost none, flattering the model. Frames are pre-loaded so
    disk I/O is excluded — that is a property of the storage, not the detector.

    Args:
        n_images: distinct frames to cycle through, so the measurement is not dominated by
            one atypically easy or crowded image.
        n_warmup: discarded iterations.
        n_runs: measured iterations.
        deployment_conf: realistic confidence threshold, unlike the evaluation floor.
        deployment_max_det: realistic detection cap.
    """
    dataset_root = Path(dataset_root)

    frames: list[np.ndarray] = []
    for _, annotation in list(annotations.items())[:n_images]:
        image = _load_image(dataset_root, annotation)
        if image is not None:
            frames.append(image)

    if not frames:
        raise RuntimeError("Could not load any images for the speed benchmark.")

    counter = {"i": 0}

    def one_forward() -> None:
        frame = frames[counter["i"] % len(frames)]
        counter["i"] += 1
        detector.predict(frame, conf=deployment_conf, max_det=deployment_max_det)

    stats = time_callable(
        one_forward, device_info, n_warmup=n_warmup, n_runs=n_runs, label=detector.name
    )

    return SpeedReport(
        model_name=detector.name,
        device=str(device_info),
        imgsz=detector.config.imgsz,
        batch_size=1,
        end_to_end=stats,
        hardware=hardware_fingerprint(device_info),
        n_params_m=detector.meta.n_params_m,
    )


def benchmark_model(
    model_config: ModelConfig,
    annotations: dict[str, ImageAnnotation],
    dataset_root: str | Path,
    eval_config: EvalConfig | None = None,
    device_info: DeviceInfo | None = None,
    measure_latency: bool = True,
    compute_coco: bool = True,
    compute_ji: bool = True,
    progress: bool = True,
) -> dict[str, Any]:
    """Evaluate one model completely: accuracy, subsets, AP, JI and latency.

    Returns:
        A flat result dict ready for :func:`pedx.eval.report.write_report`.
    """
    device_info = device_info or resolve_device()
    eval_config = eval_config or EvalConfig()
    subsets = eval_config.subsets or STANDARD_SUBSETS

    banner(f"Benchmarking {model_config.name}", f"{device_info}")

    detector = build_detector(model_config, device_info, load=True)
    result: dict[str, Any] = {
        "name": model_config.name,
        "family": detector.meta.family,
        "backend": model_config.backend,
        "weights": model_config.weights,
        "imgsz": model_config.imgsz,
        "n_params_m": detector.meta.n_params_m,
    }

    try:
        # --- accuracy ---
        started = time.perf_counter()
        predictions = run_inference(
            detector,
            annotations,
            dataset_root,
            raw=False,
            progress=progress,
            conf=model_config.conf,
            max_det=model_config.max_det,
        )
        result["inference_seconds"] = round(time.perf_counter() - started, 1)
        result["n_images_evaluated"] = len(predictions)

        subset_metrics = evaluate_all_subsets(
            predictions,
            annotations,
            subsets=subsets,
            iou_threshold=eval_config.iou_threshold,
            fppi_range=tuple(eval_config.fppi_range),
            n_fppi_points=eval_config.n_fppi_points,
        )
        result["subsets"] = subset_metrics
        # Promoted to the top level because it is the headline number every table leads with.
        result["mr2_reasonable"] = subset_metrics.get("Reasonable", {}).get("mr2")

        if compute_coco:
            result.update(coco_evaluate(predictions, annotations))

        if compute_ji:
            ji, ji_threshold = jaccard_index(
                predictions, annotations, subset=subsets.get("Reasonable", STANDARD_SUBSETS["Reasonable"])
            )
            result["ji"] = ji
            result["ji_threshold"] = ji_threshold

        # Keep the curve so the figure can be regenerated without re-running inference.
        match = accumulate(
            predictions, annotations, subsets.get("Reasonable", STANDARD_SUBSETS["Reasonable"])
        )
        fppi, miss_rate = miss_rate_fppi_curve(match)
        result["_curve"] = (fppi.tolist(), miss_rate.tolist())

        # --- speed ---
        if measure_latency:
            speed = measure_speed(detector, annotations, dataset_root, device_info)
            result["fps_p50"] = speed.end_to_end.fps
            result["fps_p95"] = speed.end_to_end.worst_case_fps
            result["latency_p50_ms"] = speed.end_to_end.p50_ms
            result["latency_p95_ms"] = speed.end_to_end.p95_ms
            result["hardware"] = speed.hardware

        logger.info(
            "%s: MR^-2 (Reasonable) %.1f%% | AP %.3f | %.1f FPS",
            model_config.name,
            (result.get("mr2_reasonable") or float("nan")) * 100,
            result.get("AP", float("nan")),
            result.get("fps_p50", float("nan")),
        )
    finally:
        # Always free the model, so a failure part-way through a multi-model suite does not
        # leave the GPU full and break every subsequent model.
        detector.unload()

    return result


def run_nms_ablation(
    model_config: ModelConfig,
    annotations: dict[str, ImageAnnotation],
    dataset_root: str | Path,
    variants: list[str] | None = None,
    eval_config: EvalConfig | None = None,
    device_info: DeviceInfo | None = None,
    iou_threshold: float = 0.6,
    crowd_aware_iou: float = 0.5,
    progress: bool = True,
) -> list[dict[str, Any]]:
    """The RQ3 experiment: hold the model fixed, vary only the suppression algorithm.

    Inference runs **once**; the candidate set is cached and every variant is applied to the
    identical input. This is what makes the comparison an ablation rather than a
    re-benchmark, and it is also what makes it affordable.

    Note on thresholds: the crowd-aware variant takes a *lower baseline* threshold
    (*crowd_aware_iou*), because its density term can only ever raise it. Giving it the same
    baseline as greedy would make it strictly more permissive by construction and the
    comparison would be meaningless. Both are reported so the choice is visible.

    Returns:
        One dict per variant, with MR^-2 per subset, recall, JI, mean detection count and
        the suppression cost in milliseconds.
    """
    device_info = device_info or resolve_device()
    eval_config = eval_config or EvalConfig()
    subsets = eval_config.subsets or STANDARD_SUBSETS
    variants = variants or [
        "greedy",
        "soft-gaussian",
        "cluster-diou",
        "crowd-aware-hard",
        "crowd-aware",
    ]

    unknown = [v for v in variants if v not in NMS_VARIANTS]
    if unknown:
        raise ValueError(f"Unknown NMS variants: {unknown}. Options: {sorted(NMS_VARIANTS)}")

    banner("NMS ablation (RQ3)", f"{model_config.name} | {len(variants)} variants")

    detector = build_detector(model_config, device_info, load=True)
    try:
        logger.info("Caching raw candidates (inference runs once for all variants)...")
        candidates = run_inference(
            detector,
            annotations,
            dataset_root,
            raw=True,
            progress=progress,
            conf=0.001,
            max_det=max(model_config.max_det * 4, 1000),
        )
    finally:
        detector.unload()

    mean_candidates = float(np.mean([len(d) for d in candidates.values()])) if candidates else 0.0
    logger.info("Cached %d images, %.0f candidates/image", len(candidates), mean_candidates)

    # Comparing suppression algorithms requires something to suppress. Below a handful of
    # candidates per image every variant returns nearly the same (empty) set and the whole
    # table is noise, so say so loudly rather than emitting 99.9% for every row and letting
    # it be mistaken for a finding.
    expected = float(np.mean([a.n_valid for a in annotations.values()])) if annotations else 0.0
    if mean_candidates < max(3.0, 0.5 * expected):
        logger.warning(
            "Only %.1f candidates/image for %.1f annotated people/image — the detector is "
            "barely firing, so this ablation is meaningless. Most likely cause: the images "
            "are the SYNTHETIC renders, which a COCO-pretrained model does not recognise as "
            "people. Use `pedx simulate-nms` for the controlled experiment, or run this on "
            "CrowdHuman/MOT20. See docs/DATASETS.md.",
            mean_candidates,
            expected,
        )

    rows: list[dict[str, Any]] = []

    for variant in variants:
        threshold = crowd_aware_iou if variant.startswith("crowd-aware") else iou_threshold

        suppressed: dict[str, Detections] = {}
        durations: list[float] = []

        for image_id, dets in tqdm(
            candidates.items(), desc=f"NMS {variant}", disable=not progress, unit="img"
        ):
            start = time.perf_counter()
            kept, _ = apply_nms(
                dets,
                variant=variant,
                iou_threshold=threshold,
                max_det=model_config.max_det,
                score_threshold=0.001,
            )
            durations.append((time.perf_counter() - start) * 1000.0)
            suppressed[image_id] = kept

        subset_metrics = evaluate_all_subsets(
            suppressed,
            annotations,
            subsets=subsets,
            iou_threshold=eval_config.iou_threshold,
            fppi_range=tuple(eval_config.fppi_range),
            n_fppi_points=eval_config.n_fppi_points,
        )
        ji, _ = jaccard_index(
            suppressed, annotations, subset=subsets.get("Reasonable", STANDARD_SUBSETS["Reasonable"])
        )
        latency = LatencyStats.from_samples(durations) if durations else None

        row: dict[str, Any] = {
            "variant": variant,
            "label": NMS_VARIANTS[variant],
            "iou_threshold": threshold,
            "mr2": subset_metrics.get("Reasonable", {}).get("mr2"),
            "mr2_heavy": subset_metrics.get("Heavy", {}).get("mr2"),
            "mr2_small": subset_metrics.get("Small", {}).get("mr2"),
            "mr2_all": subset_metrics.get("All", {}).get("mr2"),
            "recall@0.1fppi": subset_metrics.get("Reasonable", {}).get("recall@0.1fppi"),
            "ji": ji,
            "mean_detections": float(np.mean([len(d) for d in suppressed.values()])),
            "nms_ms_p50": latency.p50_ms if latency else None,
            "nms_ms_p95": latency.p95_ms if latency else None,
        }
        rows.append(row)

        logger.info(
            "%-18s MR^-2 %.1f%% | Heavy %.1f%% | JI %.3f | %.2f ms",
            variant,
            (row["mr2"] or float("nan")) * 100,
            (row["mr2_heavy"] or float("nan")) * 100,
            ji,
            row["nms_ms_p50"] or float("nan"),
        )

    return rows


def validate_density_proxy(
    model_config: ModelConfig,
    annotations: dict[str, ImageAnnotation],
    dataset_root: str | Path,
    device_info: DeviceInfo | None = None,
    max_images: int = 200,
) -> dict[str, float]:
    """Measure how well the geometric density proxy tracks true ground-truth density.

    This is the honesty check on the RQ3 method. The crowd-aware NMS replaces Adaptive-NMS's
    *learned* density with a geometric estimate; if that estimate does not correlate with the
    real thing, any improvement it produces is incidental and the dissertation should report
    that rather than claim a mechanism it has not demonstrated.

    Returns:
        Pooled ``pearson``, ``spearman``, ``mae`` and ``n_matched`` across images.
    """
    from ..nms.adaptive import density_estimate_quality

    device_info = device_info or resolve_device()
    dataset_root = Path(dataset_root)

    detector = build_detector(model_config, device_info, load=True)
    per_image: list[dict[str, float]] = []

    try:
        items = list(annotations.items())[:max_images]
        for _, annotation in tqdm(items, desc="density proxy", unit="img"):
            image = _load_image(dataset_root, annotation)
            if image is None:
                continue

            candidates = detector.predict_raw(image, conf=0.05, max_det=1000)
            if len(candidates) < 3:
                continue

            gt = np.array(
                [b.box for b in annotation.boxes if not b.ignore], dtype=np.float64
            )
            if len(gt) < 2:
                continue

            quality = density_estimate_quality(
                candidates.boxes, candidates.scores, gt, iou_match=0.5
            )
            if quality["n_matched"] >= 3 and np.isfinite(quality["pearson"]):
                per_image.append(quality)
    finally:
        detector.unload()

    if not per_image:
        logger.warning("Could not validate the density proxy on any image.")
        return {"pearson": float("nan"), "spearman": float("nan"), "mae": float("nan"), "n_images": 0}

    # Weight each image's correlation by how many matches it contributed, so a crowded image
    # with 40 matches counts more than a sparse one with 3.
    weights = np.array([q["n_matched"] for q in per_image], dtype=np.float64)
    summary = {
        "pearson": float(np.average([q["pearson"] for q in per_image], weights=weights)),
        "spearman": float(np.average([q["spearman"] for q in per_image], weights=weights)),
        "mae": float(np.average([q["mae"] for q in per_image], weights=weights)),
        "n_images": len(per_image),
        "n_matched_total": float(weights.sum()),
    }
    logger.info(
        "Density proxy vs ground truth: Pearson r=%.3f, Spearman rho=%.3f, MAE=%.3f (%d images)",
        summary["pearson"],
        summary["spearman"],
        summary["mae"],
        summary["n_images"],
    )
    return summary
