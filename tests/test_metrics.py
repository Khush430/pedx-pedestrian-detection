"""Tests for the evaluation metrics.

MR^-2 is the number the whole dissertation reports, so it is verified against hand-computed
cases rather than against itself. The three protocol details that reimplementations usually
get wrong each have a dedicated test:

* ignore regions matched by IoA, not IoU
* out-of-subset ground truth *ignored*, not deleted
* greedy matching that prefers real ground truth over ignore regions
"""

from __future__ import annotations

import numpy as np
import pytest

from pedx.core.types import Detections, GroundTruthBox, ImageAnnotation
from pedx.eval.miss_rate import (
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


def person(x1, y1, x2, y2, *, ignore=False, visibility=1.0) -> GroundTruthBox:
    return GroundTruthBox(box=(x1, y1, x2, y2), ignore=ignore, occlusion=visibility)


def annotation(*boxes: GroundTruthBox, width=1000, height=800) -> ImageAnnotation:
    return ImageAnnotation("img", "img.jpg", width, height, list(boxes), "test")


def detections(*rows: tuple[float, float, float, float, float]) -> Detections:
    """Build detections from ``(x1, y1, x2, y2, score)`` tuples."""
    if not rows:
        return Detections.empty()
    arr = np.array(rows, dtype=np.float32)
    return Detections(arr[:, :4], arr[:, 4], np.zeros(len(arr), np.int32))


class TestSubsetMasks:
    def test_short_boxes_become_ignore_not_deleted(self):
        """Out-of-subset ground truth must be ignored, never removed.

        Deleting it would turn a correct detection of a 30 px pedestrian into a false
        positive when evaluating the Reasonable subset. This is the most common
        reimplementation bug in this metric.
        """
        ann = annotation(
            person(0, 0, 40, 100),  # 100 px tall, in-subset
            person(0, 0, 10, 30),  # 30 px tall, below the 50 px floor
        )
        boxes, ignore = build_subset_masks(ann, *STANDARD_SUBSETS["Reasonable"])

        assert len(boxes) == 2, "the short box was deleted instead of ignored"
        assert not ignore[0]
        assert ignore[1]

    def test_occluded_boxes_excluded_from_reasonable(self):
        ann = annotation(
            person(0, 0, 40, 100, visibility=0.9),
            person(0, 0, 40, 100, visibility=0.3),
        )
        _, ignore = build_subset_masks(ann, *STANDARD_SUBSETS["Reasonable"])
        assert not ignore[0]
        assert ignore[1]

    def test_heavy_subset_selects_the_occluded_ones(self):
        ann = annotation(
            person(0, 0, 40, 100, visibility=0.9),
            person(0, 0, 40, 100, visibility=0.3),
        )
        _, ignore = build_subset_masks(ann, *STANDARD_SUBSETS["Heavy"])
        assert ignore[0], "a fully visible person should not be in the Heavy subset"
        assert not ignore[1]

    def test_visible_box_overrides_occlusion_field(self):
        gt = GroundTruthBox(box=(0, 0, 100, 100), visible_box=(0, 0, 100, 50), occlusion=1.0)
        _, ignore = build_subset_masks(annotation(gt), *STANDARD_SUBSETS["Reasonable"])
        # area ratio is 0.5, below the 0.65 floor, despite occlusion=1.0
        assert ignore[0]

    def test_empty_annotation(self):
        boxes, ignore = build_subset_masks(annotation(), *STANDARD_SUBSETS["All"])
        assert boxes.shape == (0, 4) and ignore.shape == (0,)


class TestMatching:
    def test_perfect_detection_is_a_true_positive(self):
        gt, ignore = build_subset_masks(
            annotation(person(0, 0, 40, 100)), *STANDARD_SUBSETS["Reasonable"]
        )
        outcomes, n_required = match_detections(detections((0, 0, 40, 100, 0.9)), gt, ignore)
        assert n_required == 1
        assert list(outcomes) == [1]

    def test_poorly_localised_detection_is_a_false_positive(self):
        gt, ignore = build_subset_masks(
            annotation(person(0, 0, 40, 100)), *STANDARD_SUBSETS["Reasonable"]
        )
        # IoU well below 0.5
        outcomes, _ = match_detections(detections((200, 200, 240, 300, 0.9)), gt, ignore)
        assert list(outcomes) == [0]

    def test_one_gt_can_only_be_claimed_once(self):
        """A second detection on the same person is a false positive, not a second hit."""
        gt, ignore = build_subset_masks(
            annotation(person(0, 0, 40, 100)), *STANDARD_SUBSETS["Reasonable"]
        )
        outcomes, _ = match_detections(
            detections((0, 0, 40, 100, 0.9), (1, 1, 41, 101, 0.8)), gt, ignore
        )
        assert list(outcomes) == [1, 0]

    def test_ignore_region_uses_ioa_and_discards_the_detection(self):
        """A small detection inside a large ignore region must be discarded (-1).

        Its IoU with the region is tiny, so an IoU-based implementation would score it as a
        false positive and inflate MR^-2.
        """
        ann = annotation(person(0, 0, 500, 400, ignore=True))
        gt, ignore = build_subset_masks(ann, *STANDARD_SUBSETS["All"])
        outcomes, n_required = match_detections(detections((100, 100, 140, 200, 0.9)), gt, ignore)

        assert n_required == 0
        assert list(outcomes) == [-1], "detection in an ignore region was not discarded"

    def test_real_gt_preferred_over_overlapping_ignore_region(self):
        ann = annotation(
            person(0, 0, 500, 400, ignore=True),
            person(100, 100, 140, 200),
        )
        gt, ignore = build_subset_masks(ann, *STANDARD_SUBSETS["All"])
        outcomes, _ = match_detections(detections((100, 100, 140, 200, 0.9)), gt, ignore)
        assert list(outcomes) == [1], "matched the ignore region instead of the real person"

    def test_higher_scoring_detection_matches_first(self):
        gt, ignore = build_subset_masks(
            annotation(person(0, 0, 40, 100)), *STANDARD_SUBSETS["Reasonable"]
        )
        # Passed in ascending score order; matching must sort internally.
        outcomes, _ = match_detections(
            detections((2, 2, 42, 102, 0.4), (0, 0, 40, 100, 0.99)), gt, ignore
        )
        # Outcomes are aligned with score-descending order, so index 0 is the 0.99 box.
        assert outcomes[0] == 1
        assert outcomes[1] == 0

    def test_no_detections_gives_no_outcomes(self):
        gt, ignore = build_subset_masks(
            annotation(person(0, 0, 40, 100)), *STANDARD_SUBSETS["Reasonable"]
        )
        outcomes, n_required = match_detections(Detections.empty(), gt, ignore)
        assert len(outcomes) == 0 and n_required == 1


class TestMissRateCurve:
    def test_perfect_detector_has_zero_miss_rate(self):
        result = MatchResult(scores=[0.9, 0.8], is_tp=[True, True], n_gt=2, n_images=2)
        fppi, miss_rate = miss_rate_fppi_curve(result)
        assert miss_rate[-1] == pytest.approx(0.0)
        assert fppi[-1] == pytest.approx(0.0)

    def test_miss_rate_decreases_monotonically(self):
        result = MatchResult(
            scores=[0.9, 0.8, 0.7, 0.6],
            is_tp=[True, False, True, False],
            n_gt=4,
            n_images=2,
        )
        _, miss_rate = miss_rate_fppi_curve(result)
        assert np.all(np.diff(miss_rate) <= 1e-9)

    def test_fppi_increases_monotonically(self):
        result = MatchResult(
            scores=[0.9, 0.8, 0.7], is_tp=[False, True, False], n_gt=3, n_images=3
        )
        fppi, _ = miss_rate_fppi_curve(result)
        assert np.all(np.diff(fppi) >= -1e-9)

    def test_detector_that_finds_nothing(self):
        result = MatchResult(scores=[], is_tp=[], n_gt=5, n_images=5)
        fppi, miss_rate = miss_rate_fppi_curve(result)
        assert miss_rate[0] == pytest.approx(1.0)
        assert fppi[0] == pytest.approx(0.0)


class TestLogAverageMissRate:
    def test_perfect_detector_scores_near_zero(self):
        result = MatchResult(
            scores=[0.9] * 10, is_tp=[True] * 10, n_gt=10, n_images=10
        )
        assert log_average_miss_rate(result) < 1e-6

    def test_useless_detector_scores_one(self):
        result = MatchResult(scores=[], is_tp=[], n_gt=10, n_images=10)
        assert log_average_miss_rate(result) == pytest.approx(1.0)

    def test_is_bounded_in_zero_one(self):
        rng = np.random.default_rng(0)
        for _ in range(30):
            n = int(rng.integers(1, 60))
            result = MatchResult(
                scores=sorted(rng.uniform(0, 1, n).tolist(), reverse=True),
                is_tp=rng.random(n).astype(bool).tolist(),
                n_gt=int(rng.integers(1, 60)),
                n_images=int(rng.integers(1, 20)),
            )
            value = log_average_miss_rate(result)
            assert 0.0 <= value <= 1.0 or np.isnan(value)

    def test_better_detector_gets_lower_score(self):
        """The metric must be ordered correctly — lower is better."""
        good = MatchResult(
            scores=[0.9, 0.85, 0.8, 0.3],
            is_tp=[True, True, True, False],
            n_gt=4,
            n_images=10,
        )
        bad = MatchResult(
            scores=[0.9, 0.85, 0.8, 0.3],
            is_tp=[True, False, False, False],
            n_gt=4,
            n_images=10,
        )
        assert log_average_miss_rate(good) < log_average_miss_rate(bad)

    def test_no_ground_truth_gives_nan(self):
        result = MatchResult(scores=[0.5], is_tp=[False], n_gt=0, n_images=1)
        assert np.isnan(log_average_miss_rate(result))

    def test_conservative_detector_is_not_punished_with_one(self):
        """A model too precise to reach a requested FPPI keeps its best miss rate there.

        Substituting 1.0 for unreached FPPI points would punish a high-precision model for
        making too few mistakes, which inverts the metric's meaning.
        """
        # 10 detections, all correct, so FPPI never exceeds 0.
        result = MatchResult(scores=[0.9] * 8, is_tp=[True] * 8, n_gt=10, n_images=10)
        value = log_average_miss_rate(result)
        assert value == pytest.approx(0.2, abs=1e-6)


class TestRecallAtFppi:
    def test_recall_at_generous_budget(self):
        result = MatchResult(
            scores=[0.9, 0.8, 0.7], is_tp=[True, True, False], n_gt=4, n_images=10
        )
        assert recall_at_fppi(result, 1.0) == pytest.approx(0.5)

    def test_no_gt_gives_nan(self):
        assert np.isnan(recall_at_fppi(MatchResult(n_gt=0, n_images=1), 0.1))


class TestEndToEnd:
    def test_perfect_predictions_across_subsets(self):
        annotations = {
            "a": annotation(person(0, 0, 40, 100), person(200, 0, 240, 120)),
            "b": annotation(person(10, 10, 50, 110)),
        }
        predictions = {
            "a": detections((0, 0, 40, 100, 0.95), (200, 0, 240, 120, 0.93)),
            "b": detections((10, 10, 50, 110, 0.9)),
        }
        results = evaluate_all_subsets(predictions, annotations)

        assert results["Reasonable"]["n_gt"] == 3
        assert results["Reasonable"]["mr2"] < 1e-6
        assert results["Reasonable"]["recall@1.0fppi"] == pytest.approx(1.0)

    def test_missing_image_counts_as_missed(self):
        """A model that skipped an image must be penalised, not silently excused."""
        annotations = {"a": annotation(person(0, 0, 40, 100))}
        results = evaluate_all_subsets({}, annotations)
        assert results["Reasonable"]["mr2"] == pytest.approx(1.0)
        assert results["Reasonable"]["n_images"] == 1

    def test_accumulate_counts_images_not_detections(self):
        annotations = {f"i{i}": annotation(person(0, 0, 40, 100)) for i in range(7)}
        result = accumulate({}, annotations, STANDARD_SUBSETS["Reasonable"])
        assert result.n_images == 7
        assert result.n_gt == 7


class TestJaccardIndex:
    def test_perfect_match_is_one(self):
        annotations = {"a": annotation(person(0, 0, 40, 100), person(200, 0, 240, 120))}
        predictions = {"a": detections((0, 0, 40, 100, 0.9), (200, 0, 240, 120, 0.9))}
        ji, _ = jaccard_index(predictions, annotations)
        assert ji == pytest.approx(1.0)

    def test_duplicates_reduce_ji(self):
        """JI punishes over-detection, which is what makes it the right crowd-counting metric."""
        annotations = {"a": annotation(person(0, 0, 40, 100))}
        clean = {"a": detections((0, 0, 40, 100, 0.9))}
        duped = {"a": detections((0, 0, 40, 100, 0.9), (1, 1, 41, 101, 0.85))}
        assert jaccard_index(duped, annotations)[0] < jaccard_index(clean, annotations)[0]

    def test_misses_reduce_ji(self):
        annotations = {"a": annotation(person(0, 0, 40, 100), person(200, 0, 240, 120))}
        partial = {"a": detections((0, 0, 40, 100, 0.9))}
        assert jaccard_index(partial, annotations)[0] == pytest.approx(0.5)

    def test_no_predictions_is_zero(self):
        annotations = {"a": annotation(person(0, 0, 40, 100))}
        assert jaccard_index({}, annotations)[0] == pytest.approx(0.0)
