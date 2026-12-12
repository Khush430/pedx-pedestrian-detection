"""Evaluation: pedestrian metrics, COCO AP, and the latency harness."""

from .coco_eval import annotations_to_coco, coco_evaluate, save_coco_results
from .miss_rate import (
    STANDARD_SUBSETS,
    MatchResult,
    accumulate,
    build_subset_masks,
    evaluate_all_subsets,
    jaccard_index,
    log_average_miss_rate,
    match_detections,
    miss_rate_fppi_curve,
    recall_at_fppi,
)
from .speed import (
    LatencyStats,
    SpeedReport,
    benchmark_nms_variants,
    count_parameters,
    hardware_fingerprint,
    summarise_speed_table,
    time_callable,
)

__all__ = [
    "STANDARD_SUBSETS",
    "LatencyStats",
    "MatchResult",
    "SpeedReport",
    "accumulate",
    "annotations_to_coco",
    "benchmark_nms_variants",
    "build_subset_masks",
    "coco_evaluate",
    "count_parameters",
    "evaluate_all_subsets",
    "hardware_fingerprint",
    "jaccard_index",
    "log_average_miss_rate",
    "match_detections",
    "miss_rate_fppi_curve",
    "recall_at_fppi",
    "save_coco_results",
    "summarise_speed_table",
    "time_callable",
]
