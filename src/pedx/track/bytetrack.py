"""ByteTrack (Zhang et al., ECCV 2022), implemented directly.

Written out rather than imported so that every design decision is explainable and so the
tracker can consume :class:`~pedx.core.types.Detections` produced by *any* of the NMS variants
under study — which a library tracker wired into its own framework's post-processing cannot do.

The core idea
-------------
Conventional trackers discard low-confidence detections before association. ByteTrack observes
that in a crowd, a **low-confidence detection is usually an occluded person, not noise**.
Throwing those away is exactly what causes identity switches and fragmented tracks when people
walk behind each other.

So association happens in two passes:

1. **High-confidence pass.** Match confident detections to all active tracks by IoU.
2. **Low-confidence rescue.** Match the *remaining* tracks against low-confidence detections.
   A track that survives here is a person who became briefly hard to see. Crucially, low
   detections are never used to *start* a track — only to sustain one — so noise cannot spawn
   phantom identities.

Why this pairs naturally with RQ3
---------------------------------
Both this and the crowd-aware NMS act on the same insight from opposite ends: information that
looks like noise in isolation (a demoted box, a low-confidence box) is recoverable given
context. The crowd-aware NMS *demotes rather than deletes* an uncertain overlapping box, and
ByteTrack's second pass is precisely the mechanism that can then rescue it. The ablation should
therefore report the two together — the tracking gain from crowd-aware NMS is expected to
exceed its detection gain, and that interaction is a result worth stating.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum

import numpy as np
from scipy.optimize import linear_sum_assignment

from ..core.logging import get_logger
from ..core.types import Detections
from ..nms.ops import pairwise_iou
from .kalman import KalmanBoxFilter, xyah_to_xyxy, xyxy_to_xyah

logger = get_logger(__name__)


class TrackState(Enum):
    """Lifecycle of a track."""

    TENTATIVE = "tentative"  # seen once; not yet reported
    CONFIRMED = "confirmed"  # seen enough times to be trusted
    LOST = "lost"  # temporarily unmatched, coasting on prediction
    REMOVED = "removed"  # gone for good


@dataclass
class Track:
    """One tracked pedestrian."""

    track_id: int
    mean: np.ndarray
    covariance: np.ndarray
    score: float
    state: TrackState = TrackState.TENTATIVE
    hits: int = 1
    age: int = 0
    time_since_update: int = 0
    start_frame: int = 0
    frame_id: int = 0
    #: Recent box centres, for drawing motion trails and for line-crossing tests.
    history: list[tuple[float, float]] = field(default_factory=list)

    @property
    def xyxy(self) -> np.ndarray:
        return xyah_to_xyxy(self.mean[:4])

    @property
    def centre(self) -> tuple[float, float]:
        box = self.xyxy
        return (float((box[0] + box[2]) / 2), float((box[1] + box[3]) / 2))

    @property
    def foot_point(self) -> tuple[float, float]:
        """Bottom-centre of the box — where the person meets the ground.

        The right reference point for zone occupancy and line crossing. A box *centre*
        drifts upward as a person is occluded from below, which makes centre-based zone
        tests flicker when someone walks behind a barrier; the foot point does not.
        """
        box = self.xyxy
        return (float((box[0] + box[2]) / 2), float(box[3]))

    @property
    def is_active(self) -> bool:
        return self.state in {TrackState.TENTATIVE, TrackState.CONFIRMED}


class ByteTracker:
    """Two-pass IoU tracker with Kalman motion prediction."""

    def __init__(
        self,
        high_threshold: float = 0.5,
        low_threshold: float = 0.1,
        match_threshold: float = 0.8,
        second_match_threshold: float = 0.5,
        max_age: int = 30,
        min_hits: int = 3,
        frame_rate: float = 30.0,
    ) -> None:
        """
        Args:
            high_threshold: detections at or above this start the first association pass and
                may create new tracks.
            low_threshold: detections between this and *high_threshold* are used only to
                rescue existing tracks.
            match_threshold: maximum IoU *distance* (``1 - IoU``) accepted in pass one. The
                default 0.8 corresponds to a permissive IoU of 0.2, which is appropriate
                because the Kalman prediction has already narrowed the search.
            second_match_threshold: stricter distance for the low-confidence pass — a weak
                detection needs stronger geometric agreement to be believed.
            max_age: frames a lost track coasts before removal. Scaled by *frame_rate*, so
                the tolerance is a duration (~1 s) rather than a frame count.
            min_hits: consecutive detections before a track is reported. Suppresses
                one-frame false positives from ever reaching the user.
            frame_rate: source frame rate.
        """
        if not 0.0 <= low_threshold <= high_threshold <= 1.0:
            raise ValueError("Require 0 <= low_threshold <= high_threshold <= 1.")

        self.high_threshold = high_threshold
        self.low_threshold = low_threshold
        self.match_threshold = match_threshold
        self.second_match_threshold = second_match_threshold
        self.max_age = max(1, int(max_age * frame_rate / 30.0))
        self.min_hits = min_hits

        self.kf = KalmanBoxFilter()
        self.tracks: list[Track] = []
        self.frame_id = 0
        self._next_id = 1

    def reset(self) -> None:
        """Clear all state. Call between videos, or identities will carry over."""
        self.tracks = []
        self.frame_id = 0
        self._next_id = 1

    def _new_id(self) -> int:
        track_id = self._next_id
        self._next_id += 1
        return track_id

    @staticmethod
    def _associate(
        track_boxes: np.ndarray,
        detection_boxes: np.ndarray,
        max_distance: float,
    ) -> tuple[list[tuple[int, int]], list[int], list[int]]:
        """Solve one association pass optimally.

        Uses the Hungarian algorithm on IoU distance rather than greedy nearest-neighbour.
        In a crowd this is not a refinement but a correctness issue: greedy matching lets one
        detection claim the wrong track and cascade errors through the rest of the frame,
        which is a primary source of identity switches.

        Returns:
            ``(matches, unmatched_track_indices, unmatched_detection_indices)``.
        """
        n_tracks, n_dets = len(track_boxes), len(detection_boxes)
        if n_tracks == 0 or n_dets == 0:
            return [], list(range(n_tracks)), list(range(n_dets))

        cost = 1.0 - pairwise_iou(track_boxes, detection_boxes)
        rows, cols = linear_sum_assignment(cost)

        matches: list[tuple[int, int]] = []
        matched_tracks: set[int] = set()
        matched_dets: set[int] = set()

        for r, c in zip(rows, cols, strict=True):
            # The optimal assignment may still contain pairs that are simply too far apart.
            if cost[r, c] <= max_distance:
                matches.append((int(r), int(c)))
                matched_tracks.add(int(r))
                matched_dets.add(int(c))

        return (
            matches,
            [i for i in range(n_tracks) if i not in matched_tracks],
            [i for i in range(n_dets) if i not in matched_dets],
        )

    def update(self, detections: Detections) -> Detections:
        """Advance the tracker one frame.

        Args:
            detections: this frame's detections, in absolute pixel coordinates.

        Returns:
            Detections for **confirmed** tracks only, with ``track_ids`` populated. Tentative
            tracks are withheld until they clear ``min_hits``.
        """
        self.frame_id += 1

        scores = detections.scores
        high_mask = scores >= self.high_threshold
        low_mask = (scores >= self.low_threshold) & ~high_mask

        high_dets = detections[high_mask]
        low_dets = detections[low_mask]

        # --- 1. Propagate every active track forward ------------------------------------
        for track in self.tracks:
            track.mean, track.covariance = self.kf.predict(track.mean, track.covariance)
            track.age += 1
            track.time_since_update += 1

        active = [t for t in self.tracks if t.is_active or t.state is TrackState.LOST]

        # --- 2. First pass: confident detections against all tracks ---------------------
        track_boxes = np.array([t.xyxy for t in active]) if active else np.zeros((0, 4))
        matches, unmatched_tracks, unmatched_dets = self._associate(
            track_boxes, high_dets.boxes, self.match_threshold
        )

        for track_idx, det_idx in matches:
            self._update_track(active[track_idx], high_dets.boxes[det_idx], float(high_dets.scores[det_idx]))

        # --- 3. Second pass: rescue remaining tracks with weak detections ----------------
        remaining = [active[i] for i in unmatched_tracks]
        if remaining and len(low_dets) > 0:
            remaining_boxes = np.array([t.xyxy for t in remaining])
            second_matches, still_unmatched, _ = self._associate(
                remaining_boxes, low_dets.boxes, self.second_match_threshold
            )
            for track_idx, det_idx in second_matches:
                self._update_track(
                    remaining[track_idx], low_dets.boxes[det_idx], float(low_dets.scores[det_idx])
                )
            lost_now = [remaining[i] for i in still_unmatched]
        else:
            lost_now = remaining

        # --- 4. Mark unmatched tracks lost, and retire the stale ones --------------------
        for track in lost_now:
            if track.state is TrackState.TENTATIVE:
                # Never confirmed and already missing: almost certainly a false positive.
                track.state = TrackState.REMOVED
            elif track.time_since_update > self.max_age:
                track.state = TrackState.REMOVED
            else:
                track.state = TrackState.LOST

        # --- 5. Start new tracks from unmatched confident detections ---------------------
        for det_idx in unmatched_dets:
            self._create_track(high_dets.boxes[det_idx], float(high_dets.scores[det_idx]))

        self.tracks = [t for t in self.tracks if t.state is not TrackState.REMOVED]
        return self._report()

    def _update_track(self, track: Track, box: np.ndarray, score: float) -> None:
        track.mean, track.covariance = self.kf.update(
            track.mean, track.covariance, xyxy_to_xyah(box)
        )
        track.score = score
        track.hits += 1
        track.time_since_update = 0
        track.frame_id = self.frame_id
        if track.hits >= self.min_hits or track.state is TrackState.LOST:
            track.state = TrackState.CONFIRMED
        track.history.append(track.centre)
        if len(track.history) > 60:
            track.history.pop(0)

    def _create_track(self, box: np.ndarray, score: float) -> None:
        mean, covariance = self.kf.initiate(xyxy_to_xyah(box))
        track = Track(
            track_id=self._new_id(),
            mean=mean,
            covariance=covariance,
            score=score,
            state=TrackState.TENTATIVE,
            start_frame=self.frame_id,
            frame_id=self.frame_id,
        )
        # min_hits of 1 means "report immediately", which is what a low-latency demo wants.
        if self.min_hits <= 1:
            track.state = TrackState.CONFIRMED
        track.history.append(track.centre)
        self.tracks.append(track)

    def _report(self) -> Detections:
        """Emit confirmed, currently-visible tracks."""
        visible = [
            t
            for t in self.tracks
            if t.state is TrackState.CONFIRMED and t.time_since_update == 0
        ]
        if not visible:
            return Detections.empty()

        return Detections(
            boxes=np.array([t.xyxy for t in visible], dtype=np.float32),
            scores=np.array([t.score for t in visible], dtype=np.float32),
            labels=np.zeros(len(visible), dtype=np.int32),
            track_ids=np.array([t.track_id for t in visible], dtype=np.int64),
        )

    @property
    def n_confirmed(self) -> int:
        return sum(1 for t in self.tracks if t.state is TrackState.CONFIRMED)

    @property
    def total_identities(self) -> int:
        """How many distinct people have been seen since the last reset.

        This is the cumulative footfall count for a station or mall deployment.
        """
        return self._next_id - 1

    def get_track(self, track_id: int) -> Track | None:
        return next((t for t in self.tracks if t.track_id == track_id), None)
