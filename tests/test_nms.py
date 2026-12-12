"""Tests for the NMS variants — the core of RQ3.

The first test is the most important one in the project: it encodes the exact geometric
configuration the dissertation argues greedy NMS cannot handle, and asserts both that greedy
fails on it and that the proposed method does not. If the crowd-aware variant ever stops
passing ``test_crowd_aware_keeps_both_overlapping_people``, the contribution has regressed.
"""

from __future__ import annotations

import numpy as np
import pytest

from pedx.core.types import Detections
from pedx.nms import NMS_VARIANTS, apply_nms
from pedx.nms.adaptive import crowd_aware_nms, estimate_density
from pedx.nms.cluster import cluster_nms
from pedx.nms.greedy import greedy_nms
from pedx.nms.ops import pairwise_ioa, pairwise_iou
from pedx.nms.soft import soft_nms


def two_people_with_duplicates() -> tuple[np.ndarray, np.ndarray]:
    """Two pedestrians overlapping at IoU ~0.65, each with a near-concentric duplicate.

    Boxes are 100x300 (a realistic pedestrian aspect ratio). Indices 0 and 1 are the real
    people; 2 and 3 are duplicate detections of 0 and 1 respectively.
    """
    boxes = np.array(
        [
            [100, 100, 200, 400],  # person A
            [121, 100, 221, 400],  # person B, genuinely overlapping A
            [102, 103, 201, 399],  # duplicate of A
            [123, 102, 222, 401],  # duplicate of B
        ],
        dtype=np.float32,
    )
    scores = np.array([0.95, 0.90, 0.88, 0.82], dtype=np.float32)
    return boxes, scores


def which_originals(kept_boxes: np.ndarray, all_boxes: np.ndarray) -> list[int]:
    """Map kept boxes back to their indices in *all_boxes*."""
    return [int(np.argmin(np.abs(all_boxes[:, 0] - b[0]))) for b in kept_boxes]


class TestGeometry:
    def test_iou_identical_boxes_is_one(self):
        box = np.array([[0, 0, 10, 10]], dtype=np.float64)
        assert pairwise_iou(box, box)[0, 0] == pytest.approx(1.0)

    def test_iou_disjoint_boxes_is_zero(self):
        a = np.array([[0, 0, 10, 10]], dtype=np.float64)
        b = np.array([[20, 20, 30, 30]], dtype=np.float64)
        assert pairwise_iou(a, b)[0, 0] == pytest.approx(0.0)

    def test_iou_half_overlap(self):
        a = np.array([[0, 0, 10, 10]], dtype=np.float64)
        b = np.array([[5, 0, 15, 10]], dtype=np.float64)
        # intersection 50, union 150 -> 1/3
        assert pairwise_iou(a, b)[0, 0] == pytest.approx(1 / 3)

    def test_ioa_is_asymmetric_and_detects_containment(self):
        """A small box inside a large one has low IoU but IoA of 1.0.

        This asymmetry is why ignore regions must be scored with IoA — see
        :mod:`pedx.eval.miss_rate`.
        """
        small = np.array([[10, 10, 20, 20]], dtype=np.float64)
        large = np.array([[0, 0, 100, 100]], dtype=np.float64)
        assert pairwise_iou(small, large)[0, 0] == pytest.approx(0.01)
        assert pairwise_ioa(small, large)[0, 0] == pytest.approx(1.0)

    def test_empty_inputs_give_empty_matrix(self):
        empty = np.zeros((0, 4))
        box = np.array([[0, 0, 1, 1]], dtype=np.float64)
        assert pairwise_iou(empty, box).shape == (0, 1)
        assert pairwise_iou(box, empty).shape == (1, 0)

    def test_degenerate_box_does_not_produce_nan(self):
        zero = np.array([[5, 5, 5, 5]], dtype=np.float64)
        box = np.array([[0, 0, 10, 10]], dtype=np.float64)
        assert np.isfinite(pairwise_iou(zero, box)).all()


class TestGreedyNMS:
    def test_removes_exact_duplicate(self):
        boxes = np.array([[0, 0, 10, 20], [0, 0, 10, 20]], dtype=np.float64)
        keep = greedy_nms(boxes, np.array([0.9, 0.8]), iou_threshold=0.5)
        assert len(keep) == 1
        assert keep[0] == 0  # the higher-scoring one survives

    def test_keeps_disjoint_boxes(self):
        boxes = np.array([[0, 0, 10, 20], [50, 0, 60, 20]], dtype=np.float64)
        keep = greedy_nms(boxes, np.array([0.9, 0.8]), iou_threshold=0.5)
        assert len(keep) == 2

    def test_respects_max_det(self):
        boxes = np.array([[i * 100, 0, i * 100 + 10, 20] for i in range(10)], dtype=np.float64)
        keep = greedy_nms(boxes, np.linspace(0.9, 0.1, 10), iou_threshold=0.5, max_det=3)
        assert len(keep) == 3

    def test_empty_input(self):
        assert len(greedy_nms(np.zeros((0, 4)), np.zeros(0))) == 0

    def test_fails_on_overlapping_pedestrians(self):
        """The motivating failure. Greedy NMS erases one of two real people.

        This is asserted as a *fact about the baseline*, not a bug to fix here — the whole
        RQ3 investigation exists because this assertion passes.
        """
        boxes, scores = two_people_with_duplicates()
        assert pairwise_iou(boxes, boxes)[0, 1] == pytest.approx(0.65, abs=0.02)

        keep = greedy_nms(boxes, scores, iou_threshold=0.55)
        survivors = which_originals(boxes[keep], boxes)
        assert 1 not in survivors, "greedy NMS unexpectedly kept the second person"
        assert len(keep) == 1


class TestSoftNMS:
    def test_decays_rather_than_deletes(self):
        boxes, scores = two_people_with_duplicates()
        keep, new_scores = soft_nms(boxes, scores, method="gaussian", score_threshold=0.01)
        # More boxes survive than under greedy...
        assert len(keep) > 1
        # ...but scores must actually have changed, or it is not Soft-NMS.
        assert new_scores[1] < scores[keep[1]]

    def test_returned_scores_are_descending(self):
        boxes, scores = two_people_with_duplicates()
        _, new_scores = soft_nms(boxes, scores, score_threshold=0.001)
        assert np.all(np.diff(new_scores) <= 1e-9)

    def test_linear_method_only_decays_above_threshold(self):
        boxes = np.array([[0, 0, 10, 20], [100, 0, 110, 20]], dtype=np.float64)
        scores = np.array([0.9, 0.8])
        _, new_scores = soft_nms(boxes, scores, method="linear", iou_threshold=0.3)
        # Disjoint boxes: no overlap, so no decay at all.
        assert new_scores[1] == pytest.approx(0.8)

    def test_rejects_unknown_method(self):
        with pytest.raises(ValueError, match="gaussian"):
            soft_nms(np.zeros((1, 4)), np.array([0.5]), method="bogus")


class TestClusterNMS:
    def test_matches_greedy_on_simple_cases(self):
        """Without DIoU, Cluster-NMS should converge to greedy NMS's answer."""
        rng = np.random.default_rng(0)
        for _ in range(20):
            n = int(rng.integers(2, 12))
            xy = rng.uniform(0, 200, size=(n, 2))
            wh = rng.uniform(20, 80, size=(n, 2))
            boxes = np.hstack([xy, xy + wh])
            scores = rng.uniform(0.1, 1.0, n)

            greedy = set(greedy_nms(boxes, scores, iou_threshold=0.5).tolist())
            cluster = set(
                cluster_nms(boxes, scores, iou_threshold=0.5, use_diou=False).tolist()
            )
            assert greedy == cluster

    def test_diou_is_more_permissive_than_plain(self):
        boxes, scores = two_people_with_duplicates()
        plain = cluster_nms(boxes, scores, iou_threshold=0.55, use_diou=False)
        diou = cluster_nms(boxes, scores, iou_threshold=0.55, use_diou=True, diou_beta=2.0)
        assert len(diou) >= len(plain)


class TestDensityEstimate:
    def test_detects_genuine_neighbour(self):
        """Density must be high for two real, spatially-separated overlapping people."""
        boxes, scores = two_people_with_duplicates()
        density = estimate_density(boxes, scores)
        assert density[0] > 0.5
        assert density[1] > 0.5

    def test_ignores_concentric_duplicates(self):
        """A box with only a concentric duplicate nearby is NOT in a crowd."""
        boxes = np.array(
            [[100, 100, 200, 400], [102, 102, 201, 399]], dtype=np.float64
        )
        density = estimate_density(boxes, np.array([0.9, 0.85]))
        assert density.max() < 0.1, "duplicate was misread as a crowd neighbour"

    def test_isolated_box_has_zero_density(self):
        boxes = np.array([[0, 0, 100, 300], [500, 0, 600, 300]], dtype=np.float64)
        assert estimate_density(boxes, np.array([0.9, 0.9])).max() == pytest.approx(0.0)

    def test_anisotropic_normalisation_matters(self):
        """Regression test for a real bug.

        With an isotropic (diagonal-normalised) separation measure, two side-by-side
        pedestrians register as concentric duplicates and density collapses to zero. This
        asserts the per-axis normalisation is in place.
        """
        boxes, scores = two_people_with_duplicates()
        assert estimate_density(boxes, scores)[0] > 0.5

    def test_weak_neighbours_are_excluded(self):
        boxes, _ = two_people_with_duplicates()
        # Person B is now pure noise; it must not raise A's density.
        scores = np.array([0.95, 0.01, 0.88, 0.005])
        density = estimate_density(boxes, scores, min_neighbour_score=0.05)
        assert density[0] < 0.1

    def test_single_and_empty_inputs(self):
        assert estimate_density(np.zeros((0, 4)), np.zeros(0)).shape == (0,)
        assert estimate_density(np.array([[0, 0, 1, 1]]), np.array([0.5]))[0] == 0.0


class TestCrowdAwareNMS:
    def test_crowd_aware_keeps_both_overlapping_people(self):
        """The headline claim of RQ3.

        Greedy NMS keeps one person; the crowd-aware variant must keep both, and must keep
        the second one at a *usable* score rather than demoting it into irrelevance the way
        Soft-NMS does.
        """
        boxes, scores = two_people_with_duplicates()

        keep, final_scores = crowd_aware_nms(
            boxes, scores, iou_threshold=0.55, soft_decay_in_crowds=False
        )
        survivors = which_originals(boxes[keep], boxes)

        assert 0 in survivors, "lost person A"
        assert 1 in survivors, "lost person B — the crowd failure was not fixed"

        # And the duplicates must still be gone: recall gains must not come from
        # simply suppressing less.
        assert len(keep) == 2, f"expected exactly 2 survivors, got {survivors}"

        # Person B keeps essentially its original confidence.
        b_position = survivors.index(1)
        assert final_scores[b_position] == pytest.approx(0.90, abs=0.02)

    def test_soft_variant_demotes_duplicates_without_deleting_people(self):
        boxes, scores = two_people_with_duplicates()
        keep, final_scores = crowd_aware_nms(
            boxes, scores, iou_threshold=0.55, soft_decay_in_crowds=True
        )
        survivors = which_originals(boxes[keep], boxes)

        assert {0, 1}.issubset(set(survivors))

        # Real people stay strong; duplicates are pushed far down the ranking.
        real = [final_scores[survivors.index(i)] for i in (0, 1)]
        dupes = [final_scores[i] for i, s in enumerate(survivors) if s in (2, 3)]
        assert min(real) > 0.5
        if dupes:
            assert max(dupes) < 0.3

    def test_does_not_suppress_less_in_sparse_scenes(self):
        """Precision guard: with no crowding, behaviour must match greedy NMS.

        A method that improves crowd recall by globally suppressing less would be worthless.
        """
        rng = np.random.default_rng(7)
        # Well-separated boxes, each with one tight duplicate.
        boxes_list, scores_list = [], []
        for i in range(6):
            x = i * 300.0
            boxes_list += [[x, 0, x + 100, 300], [x + 2, 3, x + 101, 299]]
            scores_list += [0.9, 0.85]
        boxes = np.array(boxes_list, dtype=np.float64)
        scores = np.array(scores_list) + rng.uniform(0, 0.01, len(scores_list))

        keep, _ = crowd_aware_nms(boxes, scores, iou_threshold=0.55, soft_decay_in_crowds=False)
        assert len(keep) == 6, "duplicates survived in a sparse scene"

    def test_max_iou_threshold_caps_permissiveness(self):
        boxes = np.array([[0, 0, 100, 300], [1, 1, 101, 301]], dtype=np.float64)
        keep, _ = crowd_aware_nms(
            boxes, np.array([0.9, 0.88]), iou_threshold=0.5, max_iou_threshold=0.9
        )
        # IoU here is ~0.98, above the cap, so the duplicate must go.
        assert len(keep) == 1

    def test_empty_input(self):
        keep, scores = crowd_aware_nms(np.zeros((0, 4)), np.zeros(0))
        assert len(keep) == 0 and len(scores) == 0


class TestDispatcher:
    @pytest.mark.parametrize("variant", sorted(NMS_VARIANTS))
    def test_every_variant_runs_and_returns_consistent_detections(self, variant):
        boxes, scores = two_people_with_duplicates()
        dets = Detections(boxes, scores, np.zeros(len(boxes), np.int32))

        out, extras = apply_nms(dets, variant=variant, iou_threshold=0.55)

        assert len(out.boxes) == len(out.scores) == len(out.labels)
        assert extras["variant"] == variant
        assert extras["n_out"] == len(out)
        assert len(out) <= len(dets)
        assert np.all(out.scores >= 0) and np.all(out.scores <= 1)

    @pytest.mark.parametrize("variant", sorted(NMS_VARIANTS))
    def test_every_variant_handles_empty_input(self, variant):
        out, extras = apply_nms(Detections.empty(), variant=variant)
        assert len(out) == 0
        assert extras["n_out"] == 0

    def test_unknown_variant_raises(self):
        boxes, scores = two_people_with_duplicates()
        dets = Detections(boxes, scores, np.zeros(len(boxes), np.int32))
        with pytest.raises(ValueError, match="Unknown NMS variant"):
            apply_nms(dets, variant="magic")

    def test_no_nms_is_an_upper_bound_on_recall(self):
        """"none" must never keep fewer boxes than a suppressing variant."""
        boxes, scores = two_people_with_duplicates()
        dets = Detections(boxes, scores, np.zeros(len(boxes), np.int32))
        none_out, _ = apply_nms(dets, variant="none")
        for variant in ("greedy", "cluster", "crowd-aware-hard"):
            out, _ = apply_nms(dets, variant=variant, iou_threshold=0.55)
            assert len(out) <= len(none_out)
