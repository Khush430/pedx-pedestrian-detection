"""Crowd analytics built on top of tracking: footfall, zone occupancy, density, alerts.

This is the layer that turns "a detector with boxes" into something a station or shopping
centre operator would actually deploy, and it is where the dissertation's *application*
chapter gets its material. Every counter here depends on stable identities, which is the
concrete reason tracking is part of the system rather than an optional extra: you cannot count
footfall from detections alone without counting the same person once per frame.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field

import numpy as np

from ..core.logging import get_logger
from .bytetrack import Track

logger = get_logger(__name__)


def _side_of_line(
    point: tuple[float, float],
    a: tuple[float, float],
    b: tuple[float, float],
) -> float:
    """Signed cross product: which side of line *a*->*b* does *point* fall on?

    Sign gives the side, so a crossing is simply a sign change. Magnitude is proportional to
    distance from the line, which is used to ignore jitter right on the boundary.
    """
    return (b[0] - a[0]) * (point[1] - a[1]) - (b[1] - a[1]) * (point[0] - a[0])


def _point_in_polygon(point: tuple[float, float], polygon: list[tuple[float, float]]) -> bool:
    """Ray-casting point-in-polygon test, for arbitrary (possibly concave) zones."""
    x, y = point
    inside = False
    n = len(polygon)

    for i in range(n):
        x1, y1 = polygon[i]
        x2, y2 = polygon[(i + 1) % n]
        # Does the edge straddle the horizontal ray, and is the crossing to the right?
        if (y1 > y) != (y2 > y):
            x_intersect = x1 + (y - y1) * (x2 - x1) / (y2 - y1 + 1e-12)
            if x < x_intersect:
                inside = not inside

    return inside


@dataclass
class LineCounter:
    """Counts identities crossing a line, with direction.

    The standard footfall primitive: a line across a corridor, platform entrance or shop
    doorway, giving separate in/out tallies.

    Robustness details that matter in practice:

    * Counting uses the **foot point**, not the box centre. A partially occluded person's box
      centre jumps upward, which can fake a crossing on a horizontal line.
    * A crossing needs the track to move a minimum distance *away* from the line
      (*min_margin*), so a person loitering exactly on it does not generate dozens of counts.
    * Each identity is counted at most once per direction per crossing event, tracked by
      remembering the last side it was firmly on.
    """

    name: str
    start: tuple[float, float]
    end: tuple[float, float]
    min_margin: float = 8.0
    count_in: int = 0
    count_out: int = 0
    #: track_id -> the last side the track was confidently on (+1 / -1).
    _last_side: dict[int, int] = field(default_factory=dict, repr=False)
    #: Identities counted, so a track that is lost and re-acquired under the same id
    #: cannot double-count in the same direction.
    _crossed: set[tuple[int, int]] = field(default_factory=set, repr=False)

    @property
    def net(self) -> int:
        return self.count_in - self.count_out

    @property
    def total(self) -> int:
        return self.count_in + self.count_out

    def update(self, tracks: list[Track]) -> list[tuple[int, str]]:
        """Process one frame.

        Returns:
            List of ``(track_id, "in" | "out")`` events that occurred this frame.
        """
        events: list[tuple[int, str]] = []
        live_ids = set()

        for track in tracks:
            live_ids.add(track.track_id)
            signed = _side_of_line(track.foot_point, self.start, self.end)

            # Too close to the line to be sure which side it is on: hold the previous state.
            if abs(signed) < self.min_margin:
                continue

            side = 1 if signed > 0 else -1
            previous = self._last_side.get(track.track_id)

            if previous is not None and previous != side:
                direction = "in" if side > 0 else "out"
                key = (track.track_id, side)
                if key not in self._crossed:
                    self._crossed.add(key)
                    if direction == "in":
                        self.count_in += 1
                    else:
                        self.count_out += 1
                    events.append((track.track_id, direction))

            self._last_side[track.track_id] = side

        # Forget identities that have disappeared, so the dicts do not grow without bound
        # over a long deployment.
        for stale in set(self._last_side) - live_ids:
            del self._last_side[stale]

        return events

    def reset(self) -> None:
        self.count_in = self.count_out = 0
        self._last_side.clear()
        self._crossed.clear()


@dataclass
class ZoneCounter:
    """Counts and time-stamps identities inside a polygon.

    Answers the operational questions: how many people are on this platform right now, and
    how long has each been waiting? Dwell time is the signal that distinguishes a busy
    concourse (high flow, low dwell) from a dangerous crush (high occupancy, rising dwell).
    """

    name: str
    polygon: list[tuple[float, float]]
    #: Occupancy above which the zone is flagged. For a real deployment this would come from
    #: the venue's safety limit for the area; the default is a placeholder.
    capacity: int | None = None
    _entry_frame: dict[int, int] = field(default_factory=dict, repr=False)
    _dwell: dict[int, int] = field(default_factory=dict, repr=False)
    unique_visitors: int = 0
    _seen: set[int] = field(default_factory=set, repr=False)

    def update(self, tracks: list[Track], frame_id: int) -> list[int]:
        """Process one frame.

        Returns:
            The ids currently inside the zone.
        """
        inside: list[int] = []

        for track in tracks:
            if not _point_in_polygon(track.foot_point, self.polygon):
                continue
            inside.append(track.track_id)

            if track.track_id not in self._entry_frame:
                self._entry_frame[track.track_id] = frame_id
                if track.track_id not in self._seen:
                    self._seen.add(track.track_id)
                    self.unique_visitors += 1

            self._dwell[track.track_id] = frame_id - self._entry_frame[track.track_id]

        # Anyone who left has their entry time cleared, so re-entry starts a fresh dwell.
        for gone in set(self._entry_frame) - set(inside):
            del self._entry_frame[gone]

        return inside

    @property
    def occupancy(self) -> int:
        return len(self._entry_frame)

    @property
    def is_over_capacity(self) -> bool:
        return self.capacity is not None and self.occupancy > self.capacity

    def dwell_frames(self, track_id: int) -> int:
        return self._dwell.get(track_id, 0)

    def max_dwell_frames(self) -> int:
        current = [self._dwell.get(t, 0) for t in self._entry_frame]
        return max(current) if current else 0

    def reset(self) -> None:
        self._entry_frame.clear()
        self._dwell.clear()
        self._seen.clear()
        self.unique_visitors = 0


@dataclass
class CrowdDensityMonitor:
    """Tracks crowd size over time and raises alerts on level and on rate of change.

    Two signals, because they mean different things operationally:

    * **Level** — how many people are present. Compared against a threshold.
    * **Rate of change** — how fast that is rising. A concourse filling at 20 people/second
      is the precursor to a crush, and it is detectable well before the absolute count
      becomes alarming. This is the more actionable of the two, and it is only computable
      because tracking gives a temporally coherent count.

    Counts are smoothed over a short window first: raw per-frame detection counts are noisy,
    and differentiating a noisy signal amplifies the noise into constant false alarms.
    """

    alert_threshold: int = 50
    critical_threshold: int = 100
    window_frames: int = 30
    #: People per second of increase that triggers a surge warning.
    surge_rate: float = 5.0
    frame_rate: float = 30.0
    _counts: deque[int] = field(default_factory=lambda: deque(maxlen=300), repr=False)

    def update(self, count: int) -> dict[str, object]:
        """Record this frame's count and evaluate alerts.

        Returns:
            Dict with ``count``, ``smoothed``, ``rate_per_second``, ``level`` (one of
            ``"normal"``, ``"elevated"``, ``"alert"``, ``"critical"``) and ``surging``.
        """
        self._counts.append(int(count))

        window = list(self._counts)[-self.window_frames :]
        smoothed = float(np.mean(window)) if window else 0.0

        rate = 0.0
        if len(window) >= max(4, self.window_frames // 2):
            # Slope of a least-squares line over the window, converted to per-second.
            x = np.arange(len(window), dtype=np.float64)
            slope = float(np.polyfit(x, np.asarray(window, dtype=np.float64), 1)[0])
            rate = slope * self.frame_rate

        if smoothed >= self.critical_threshold:
            level = "critical"
        elif smoothed >= self.alert_threshold:
            level = "alert"
        elif smoothed >= self.alert_threshold * 0.6:
            level = "elevated"
        else:
            level = "normal"

        return {
            "count": int(count),
            "smoothed": round(smoothed, 1),
            "rate_per_second": round(rate, 2),
            "level": level,
            "surging": rate >= self.surge_rate,
            "peak": max(self._counts) if self._counts else 0,
        }

    def reset(self) -> None:
        self._counts.clear()


def density_heatmap(
    tracks: list[Track],
    width: int,
    height: int,
    sigma: float = 40.0,
    downscale: int = 8,
) -> np.ndarray:
    """Accumulate a Gaussian-blurred spatial density map from foot points.

    Args:
        tracks: current tracks.
        width, height: frame size.
        sigma: kernel width in full-resolution pixels.
        downscale: compute at ``1/downscale`` resolution then upsample. A blur wide enough to
            be meaningful is expensive at full resolution and would dominate the frame budget;
            the result is smooth by construction, so the detail lost is not detail that
            existed.

    Returns:
        ``(height, width)`` float32 map normalised to ``[0, 1]``.
    """
    import cv2

    small_w = max(width // downscale, 1)
    small_h = max(height // downscale, 1)
    accumulator = np.zeros((small_h, small_w), dtype=np.float32)

    for track in tracks:
        x, y = track.foot_point
        px = int(np.clip(x / downscale, 0, small_w - 1))
        py = int(np.clip(y / downscale, 0, small_h - 1))
        accumulator[py, px] += 1.0

    if accumulator.max() > 0:
        accumulator = cv2.GaussianBlur(accumulator, (0, 0), max(sigma / downscale, 0.5))
        peak = accumulator.max()
        if peak > 0:
            accumulator /= peak

    return cv2.resize(accumulator, (width, height), interpolation=cv2.INTER_LINEAR)
