"""Shared figure styling for every plot in the project.

Figures go straight into the dissertation, so they are built to one system rather than styled
per-plot. Two consequences worth stating:

* **Colour encodes identity, never rank.** A model keeps its colour across every figure, so a
  reader who learns "blue is YOLO11s" in Figure 4.1 can rely on it in 4.7. Palette slots are
  therefore assigned from a fixed order and never cycled or re-sorted by value.
* **Text never wears the series colour.** Values, labels and axes stay in ink tokens; a small
  coloured mark beside a label carries the identity. Coloured text on a white page fails
  contrast at body size.

Palette
-------
Slots are taken **unchanged** from the reference data-visualisation palette, which documents
them as validated for colour-vision deficiency at these exact values:

* ``SERIES`` slots 1-3 are safe for *all-pairs* forms (scatter, bubble) in both modes.
* Up to five slots are safe for *adjacent-pair* forms (lines, grouped bars).

Both caps are respected below, and no hue is re-stepped. Three light-mode slots sit under
3:1 contrast on a light surface, so every figure that uses them also ships direct labels or an
accompanying table — the "relief rule" — which this module does by default.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import matplotlib as mpl
import numpy as np
from matplotlib.axes import Axes

#: Categorical slots, light mode. Fixed order; assign by index, never cycle.
SERIES_LIGHT: tuple[str, ...] = (
    "#2a78d6",  # 1 blue
    "#eb6834",  # 2 orange
    "#1baf7a",  # 3 aqua
    "#eda100",  # 4 yellow
    "#e87ba4",  # 5 magenta
)

#: The same hues re-stepped for a dark surface (for slides and the dashboard).
SERIES_DARK: tuple[str, ...] = (
    "#3987e5",
    "#d95926",
    "#199e70",
    "#c98500",
    "#d55181",
)

#: Only the first three slots are validated for all-pairs forms such as scatter.
SCATTER_SLOT_CAP = 3

#: Single-hue ramp for sequential magnitude (heatmaps, density).
SEQUENTIAL_BLUE: tuple[str, ...] = (
    "#cde2fb", "#b7d3f6", "#9ec5f4", "#86b6ef", "#6da7ec",
    "#5598e7", "#3987e5", "#2a78d6", "#256abf", "#1c5cab",
    "#184f95", "#104281", "#0d366b",
)


@dataclass(frozen=True)
class Theme:
    """Surface and ink tokens for one mode."""

    surface: str
    text_primary: str
    text_secondary: str
    text_muted: str
    grid: str
    axis: str
    series: tuple[str, ...]
    #: Accent for "our method", so the contribution is visually identifiable at a glance.
    highlight: str
    baseline: str


LIGHT = Theme(
    surface="#fcfcfb",
    text_primary="#0b0b0b",
    text_secondary="#52514e",
    text_muted="#8a8983",
    grid="#e8e7e3",
    axis="#c3c2b7",
    series=SERIES_LIGHT,
    highlight="#2a78d6",
    baseline="#8a8983",
)

DARK = Theme(
    surface="#1a1a19",
    text_primary="#ffffff",
    text_secondary="#c3c2b7",
    text_muted="#8a8983",
    grid="#2e2e2c",
    axis="#4a4a46",
    series=SERIES_DARK,
    highlight="#3987e5",
    baseline="#8a8983",
)


def get_theme(mode: str = "light") -> Theme:
    if mode not in {"light", "dark"}:
        raise ValueError(f"mode must be 'light' or 'dark', got {mode!r}")
    return LIGHT if mode == "light" else DARK


def apply_style(mode: str = "light") -> Theme:
    """Set global matplotlib defaults and return the active theme.

    Grid and axes are deliberately recessive: a data mark must never compete with the
    scaffolding that positions it. Only the y-grid is drawn, and it sits behind the marks.
    """
    theme = get_theme(mode)

    mpl.rcParams.update(
        {
            "figure.facecolor": theme.surface,
            "axes.facecolor": theme.surface,
            "savefig.facecolor": theme.surface,
            "savefig.bbox": "tight",
            "savefig.dpi": 200,
            "font.family": "sans-serif",
            "font.sans-serif": ["Helvetica Neue", "Helvetica", "Arial", "DejaVu Sans"],
            "font.size": 9,
            "axes.titlesize": 11,
            "axes.titleweight": "bold",
            "axes.titlecolor": theme.text_primary,
            "axes.titlelocation": "left",
            "axes.titlepad": 12,
            "axes.labelsize": 9,
            "axes.labelcolor": theme.text_secondary,
            "axes.edgecolor": theme.axis,
            "axes.linewidth": 0.8,
            # Only the bottom spine survives; the rest is chart junk.
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.spines.left": False,
            "axes.grid": True,
            "axes.grid.axis": "y",
            "grid.color": theme.grid,
            "grid.linewidth": 0.7,
            "grid.alpha": 1.0,
            "xtick.color": theme.text_secondary,
            "ytick.color": theme.text_secondary,
            "xtick.labelsize": 8.5,
            "ytick.labelsize": 8.5,
            "xtick.direction": "out",
            "ytick.direction": "out",
            "xtick.major.size": 3,
            "ytick.major.size": 0,
            "legend.frameon": False,
            "legend.fontsize": 8.5,
            "legend.labelcolor": theme.text_secondary,
            "lines.linewidth": 2.0,
            "lines.markersize": 8,
            "lines.solid_capstyle": "round",
            "axes.axisbelow": True,
        }
    )
    return theme


def draw_bars(
    ax: Axes,
    positions: Any,
    values: Any,
    thickness: float,
    colour: str,
    horizontal: bool = False,
    round_ends: bool = True,
    **kwargs: Any,
) -> Any:
    """Draw a bar series with softly rounded ends.

    Implemented with ``ax.bar``/``ax.barh`` plus a same-colour outline drawn with a round
    join style. That is the only approach that keeps the geometry in **data coordinates**:
    matplotlib's rounded-box patch (``FancyBboxPatch``) specifies its corner radius in
    *points*, so mixing it with data-unit sizes produces bars whose height bears no relation
    to their value — and, because patches added directly do not participate in autoscaling,
    silently wrong axis limits as well.

    Args:
        ax: target axes.
        positions: category positions (x for vertical bars, y for horizontal).
        values: bar lengths.
        thickness: bar width (vertical) or height (horizontal), in data units.
        colour: fill colour.
        horizontal: draw a horizontal bar chart.
        round_ends: apply the rounded outline. The outline adds roughly 1 pt of visual
            overhang, which is imperceptible and worth the softer end.
        **kwargs: forwarded to the matplotlib call.

    Returns:
        The ``BarContainer``.
    """
    style: dict[str, Any] = {
        "color": colour,
        "zorder": 3,
        **kwargs,
    }
    if round_ends:
        style.update(edgecolor=colour, linewidth=2.4, joinstyle="round")
    else:
        style.update(linewidth=0)

    if horizontal:
        return ax.barh(positions, values, height=thickness, **style)
    return ax.bar(positions, values, width=thickness, **style)


def set_title(
    ax: Axes,
    title: str,
    subtitle: str = "",
    theme: Theme | None = None,
) -> None:
    """Set a left-aligned title with an optional subtitle underneath.

    Handled by one helper because the spacing is easy to get wrong: matplotlib's title pad
    is fixed by the stylesheet, so a subtitle placed at a fraction just above the axes
    collides with it. Here the pad is widened only when a subtitle is present.
    """
    theme = theme or LIGHT
    ax.set_title(title, pad=28 if subtitle else 12)
    if subtitle:
        ax.text(
            0.0,
            1.015,
            subtitle,
            transform=ax.transAxes,
            fontsize=8.5,
            color=theme.text_secondary,
            va="bottom",
            ha="left",
        )


def annotate_value(
    ax: Axes,
    x: float,
    y: float,
    text: str,
    theme: Theme,
    ha: str = "center",
    va: str = "bottom",
    weight: str = "bold",
    offset: tuple[float, float] = (0, 3),
) -> None:
    """Direct-label a value in ink, never in the series colour."""
    ax.annotate(
        text,
        (x, y),
        textcoords="offset points",
        xytext=offset,
        ha=ha,
        va=va,
        fontsize=8.5,
        color=theme.text_primary,
        fontweight=weight,
    )


def series_colour(theme: Theme, index: int, cap: int | None = None) -> str:
    """Return the palette slot for *index*, refusing to cycle past the validated cap.

    Cycling would repaint two different models the same colour, silently breaking the
    "colour follows the entity" rule. Raising instead forces the caller to fold extra series
    into "Other" or to facet — which is the correct fix.
    """
    limit = cap if cap is not None else len(theme.series)
    limit = min(limit, len(theme.series))
    if index >= limit:
        raise ValueError(
            f"Series index {index} exceeds the validated palette cap of {limit}. "
            "Fold the extra series into 'Other', or split into small multiples."
        )
    return theme.series[index]


def pareto_frontier(x: np.ndarray, y: np.ndarray, maximise_x: bool = True) -> np.ndarray:
    """Indices on the Pareto frontier, sorted along *x*.

    Args:
        x: the "more is better" axis when *maximise_x* (e.g. FPS).
        y: always "less is better" (e.g. MR^-2).

    Returns:
        Indices of non-dominated points. A point is dominated when another is at least as
        good on both axes and strictly better on one.
    """
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    n = len(x)
    if n == 0:
        return np.zeros((0,), dtype=np.int64)

    sign = 1.0 if maximise_x else -1.0
    keep: list[int] = []

    for i in range(n):
        if np.isnan(x[i]) or np.isnan(y[i]):
            continue
        dominated = False
        for j in range(n):
            if i == j or np.isnan(x[j]) or np.isnan(y[j]):
                continue
            better_or_equal = (sign * x[j] >= sign * x[i]) and (y[j] <= y[i])
            strictly_better = (sign * x[j] > sign * x[i]) or (y[j] < y[i])
            if better_or_equal and strictly_better:
                dominated = True
                break
        if not dominated:
            keep.append(i)

    order = np.argsort(sign * x[keep])
    return np.asarray(keep, dtype=np.int64)[order]
