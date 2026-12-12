"""Frame rendering: boxes, identities, trails, heatmaps, zones and the HUD.

Visual design decisions here are not decoration — the figures produced by this module go into
the dissertation, and a screenshot of a crowded scene with 200 overlapping boxes is unreadable
if drawn naively. Specifically:

* Box outlines are thin and identity-coloured; there are no filled boxes, which would occlude
  the very people being detected.
* Labels are drawn only when the box is large enough to carry text, and are omitted entirely
  above a crowding threshold. In a dense scene the text is what makes the image illegible.
* Colours come from a deterministic hash of the track id, so the same person keeps the same
  colour across frames *and* across runs, which makes figures comparable between experiments.
"""

from __future__ import annotations

import colorsys

import cv2
import numpy as np

from ..core.types import Detections
from ..track.bytetrack import Track

#: Above this many boxes, per-box text is suppressed to keep the frame readable.
LABEL_CROWD_LIMIT = 40

_ALERT_COLOURS = {
    "normal": (120, 200, 120),
    "elevated": (80, 200, 240),
    "alert": (60, 140, 250),
    "critical": (70, 70, 240),
}


def colour_for_id(track_id: int) -> tuple[int, int, int]:
    """Deterministic, well-separated BGR colour for a track id.

    Uses the golden-ratio hue sequence rather than a random palette: consecutive ids get
    maximally distinct hues, so adjacent people in a crowd never end up near-identical
    colours the way random sampling regularly does.
    """
    hue = (track_id * 0.61803398875) % 1.0
    r, g, b = colorsys.hsv_to_rgb(hue, 0.75, 0.98)
    return (int(b * 255), int(g * 255), int(r * 255))


def score_colour(score: float) -> tuple[int, int, int]:
    """Red-to-green ramp for a confidence value, for untracked detections."""
    score = float(np.clip(score, 0.0, 1.0))
    r, g, b = colorsys.hsv_to_rgb(0.33 * score, 0.85, 0.95)
    return (int(b * 255), int(g * 255), int(r * 255))


def draw_detections(
    frame: np.ndarray,
    detections: Detections,
    thickness: int = 2,
    show_scores: bool = True,
    colour_by: str = "auto",
) -> np.ndarray:
    """Draw detection or track boxes onto a copy of *frame*.

    Args:
        frame: BGR image. Not modified.
        detections: boxes to draw; if ``track_ids`` is present they are used for colour
            and labelling.
        thickness: outline thickness.
        show_scores: annotate with confidence or track id where space allows.
        colour_by: ``"auto"`` (id if tracked, else score), ``"id"``, ``"score"``, or
            ``"uniform"``.

    Returns:
        A new annotated frame.
    """
    canvas = frame.copy()
    if len(detections) == 0:
        return canvas

    has_ids = detections.track_ids is not None
    crowded = len(detections) > LABEL_CROWD_LIMIT

    for i in range(len(detections)):
        x1, y1, x2, y2 = (int(v) for v in detections.boxes[i])
        score = float(detections.scores[i])
        track_id = int(detections.track_ids[i]) if has_ids else None

        if colour_by == "uniform":
            colour = (80, 220, 120)
        elif colour_by == "score" or (colour_by == "auto" and not has_ids):
            colour = score_colour(score)
        else:
            colour = colour_for_id(track_id if track_id is not None else i)

        cv2.rectangle(canvas, (x1, y1), (x2, y2), colour, thickness)

        # Only label when there is room and the frame is not saturated with boxes.
        if not show_scores or crowded or (y2 - y1) < 34 or (x2 - x1) < 26:
            continue

        text = f"{track_id}" if track_id is not None else f"{score:.2f}"
        _draw_label(canvas, text, (x1, y1), colour)

    return canvas


def _draw_label(
    canvas: np.ndarray,
    text: str,
    origin: tuple[int, int],
    colour: tuple[int, int, int],
    font_scale: float = 0.42,
) -> None:
    """Draw text with a filled backing plate so it stays readable over any background."""
    x, y = origin
    (tw, th), baseline = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, font_scale, 1)

    # Flip the plate below the box if it would fall off the top of the frame.
    top = y - th - baseline - 2
    if top < 0:
        top = y + 2
    bottom = top + th + baseline + 2

    cv2.rectangle(canvas, (x, top), (x + tw + 6, bottom), colour, -1)
    # Choose black or white text by the plate's luminance, so both stay legible.
    luminance = 0.114 * colour[0] + 0.587 * colour[1] + 0.299 * colour[2]
    text_colour = (0, 0, 0) if luminance > 140 else (255, 255, 255)
    cv2.putText(
        canvas,
        text,
        (x + 3, bottom - baseline - 1),
        cv2.FONT_HERSHEY_SIMPLEX,
        font_scale,
        text_colour,
        1,
        cv2.LINE_AA,
    )


def draw_trails(
    frame: np.ndarray,
    tracks: list[Track],
    max_length: int = 25,
    thickness: int = 2,
) -> np.ndarray:
    """Draw motion trails, fading with age.

    Trails are what make a *tracking* result visually distinguishable from a *detection*
    result in a still figure — without them, a screenshot of the tracker looks identical to
    a screenshot of the detector.
    """
    canvas = frame.copy()

    for track in tracks:
        points = track.history[-max_length:]
        if len(points) < 2:
            continue

        colour = colour_for_id(track.track_id)
        for i in range(1, len(points)):
            # Older segments are drawn thinner and dimmer.
            alpha = i / len(points)
            faded = tuple(int(c * (0.35 + 0.65 * alpha)) for c in colour)
            cv2.line(
                canvas,
                (int(points[i - 1][0]), int(points[i - 1][1])),
                (int(points[i][0]), int(points[i][1])),
                faded,
                max(1, int(thickness * alpha)),
                cv2.LINE_AA,
            )

    return canvas


def overlay_heatmap(
    frame: np.ndarray,
    heatmap: np.ndarray,
    alpha: float = 0.45,
    colormap: int = cv2.COLORMAP_TURBO,
    threshold: float = 0.06,
) -> np.ndarray:
    """Blend a density heatmap over the frame.

    Areas below *threshold* are left untouched rather than tinted the colormap's lowest
    colour, which would wash the entire image and hide the scene.
    """
    canvas = frame.copy()
    if heatmap.size == 0 or float(heatmap.max()) <= 0:
        return canvas

    if heatmap.shape[:2] != canvas.shape[:2]:
        heatmap = cv2.resize(heatmap, (canvas.shape[1], canvas.shape[0]))

    coloured = cv2.applyColorMap((np.clip(heatmap, 0, 1) * 255).astype(np.uint8), colormap)
    mask = (heatmap > threshold).astype(np.float32)[..., None] * alpha

    return (canvas * (1 - mask) + coloured * mask).astype(np.uint8)


def draw_line_counter(
    frame: np.ndarray,
    start: tuple[float, float],
    end: tuple[float, float],
    count_in: int,
    count_out: int,
    name: str = "",
) -> np.ndarray:
    """Draw a counting line with its in/out tallies."""
    canvas = frame.copy()
    p1 = (int(start[0]), int(start[1]))
    p2 = (int(end[0]), int(end[1]))

    cv2.line(canvas, p1, p2, (255, 255, 255), 4, cv2.LINE_AA)
    cv2.line(canvas, p1, p2, (40, 180, 250), 2, cv2.LINE_AA)

    midpoint = ((p1[0] + p2[0]) // 2, (p1[1] + p2[1]) // 2)
    label = f"{name}  in {count_in}  out {count_out}" if name else f"in {count_in}  out {count_out}"
    _draw_label(canvas, label, (midpoint[0] - 40, midpoint[1] - 8), (40, 180, 250), font_scale=0.5)

    return canvas


def draw_zone(
    frame: np.ndarray,
    polygon: list[tuple[float, float]],
    occupancy: int = 0,
    capacity: int | None = None,
    name: str = "",
) -> np.ndarray:
    """Draw a monitored zone, tinted red when it exceeds capacity."""
    canvas = frame.copy()
    if len(polygon) < 3:
        return canvas

    points = np.array([[int(x), int(y)] for x, y in polygon], dtype=np.int32)
    over = capacity is not None and occupancy > capacity
    colour = (70, 70, 240) if over else (120, 200, 120)

    # Translucent fill, so the people inside the zone remain visible.
    fill = canvas.copy()
    cv2.fillPoly(fill, [points], colour)
    canvas = cv2.addWeighted(fill, 0.16, canvas, 0.84, 0)
    cv2.polylines(canvas, [points], True, colour, 2, cv2.LINE_AA)

    label = f"{name}: {occupancy}" + (f"/{capacity}" if capacity else "")
    if over:
        label += "  OVER CAPACITY"
    _draw_label(canvas, label, (int(points[:, 0].min()), int(points[:, 1].min())), colour, 0.5)

    return canvas


def draw_hud(
    frame: np.ndarray,
    lines: list[tuple[str, str]],
    fps: float | None = None,
    alert_level: str = "normal",
    position: str = "top-left",
) -> np.ndarray:
    """Draw a stats panel.

    Args:
        frame: BGR image.
        lines: ``(label, value)`` pairs.
        fps: shown prominently if given.
        alert_level: keys the panel's accent colour to the crowd alert state, so the
            operator sees the status without reading numbers.
        position: ``"top-left"`` or ``"top-right"``.

    Returns:
        A new annotated frame.
    """
    canvas = frame.copy()
    height, width = canvas.shape[:2]

    rows = list(lines)
    if fps is not None:
        rows.insert(0, ("FPS", f"{fps:.1f}"))

    if not rows:
        return canvas

    font_scale = 0.46
    row_height = 20
    label_w = max(
        cv2.getTextSize(k, cv2.FONT_HERSHEY_SIMPLEX, font_scale, 1)[0][0] for k, _ in rows
    )
    value_w = max(
        cv2.getTextSize(v, cv2.FONT_HERSHEY_SIMPLEX, font_scale, 1)[0][0] for _, v in rows
    )
    panel_w = label_w + value_w + 34
    panel_h = row_height * len(rows) + 16

    x0 = 12 if position == "top-left" else width - panel_w - 12
    y0 = 12

    # Dark translucent backing, so the HUD is readable over a bright or busy scene.
    panel = canvas[y0 : y0 + panel_h, x0 : x0 + panel_w]
    if panel.size:
        canvas[y0 : y0 + panel_h, x0 : x0 + panel_w] = (panel * 0.35).astype(np.uint8)

    accent = _ALERT_COLOURS.get(alert_level, _ALERT_COLOURS["normal"])
    cv2.rectangle(canvas, (x0, y0), (x0 + panel_w, y0 + panel_h), accent, 1)
    cv2.rectangle(canvas, (x0, y0), (x0 + 3, y0 + panel_h), accent, -1)

    for i, (key, value) in enumerate(rows):
        y = y0 + 14 + i * row_height + 6
        cv2.putText(
            canvas, key, (x0 + 12, y), cv2.FONT_HERSHEY_SIMPLEX,
            font_scale, (185, 185, 185), 1, cv2.LINE_AA,
        )
        cv2.putText(
            canvas, value, (x0 + 22 + label_w, y), cv2.FONT_HERSHEY_SIMPLEX,
            font_scale, (255, 255, 255), 1, cv2.LINE_AA,
        )

    return canvas


def draw_alert_banner(frame: np.ndarray, message: str, level: str = "alert") -> np.ndarray:
    """Draw a full-width banner across the bottom for a crowd alert."""
    canvas = frame.copy()
    height, width = canvas.shape[:2]
    colour = _ALERT_COLOURS.get(level, _ALERT_COLOURS["alert"])

    band_h = 34
    y0 = height - band_h
    band = canvas[y0:height, 0:width]
    canvas[y0:height, 0:width] = (band * 0.25).astype(np.uint8)
    cv2.rectangle(canvas, (0, y0), (width, height), colour, 2)

    (tw, _), _ = cv2.getTextSize(message, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
    cv2.putText(
        canvas,
        message,
        (max((width - tw) // 2, 8), y0 + 23),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.6,
        colour,
        2,
        cv2.LINE_AA,
    )

    return canvas
