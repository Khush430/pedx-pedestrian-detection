"""Figure and table generation for the dissertation.

Every artefact here is regenerated from the results JSON, so a rerun of the benchmark
updates the write-up's figures without any manual editing. Tables are emitted in both
Markdown (for reading in the terminal and in the repo) and LaTeX with ``booktabs`` (for
pasting straight into the thesis).

Each figure also writes a companion CSV. That is the "table view" that makes the figures
accessible: three light-mode palette slots fall below 3:1 contrast on a light surface, and
the relief rule requires either direct labels or a table — this module ships both.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from ..core.logging import get_logger
from .style import (
    SCATTER_SLOT_CAP,
    annotate_value,
    apply_style,
    draw_bars,
    pareto_frontier,
    series_colour,
    set_title,
)

logger = get_logger(__name__)

#: Family -> palette slot. Three families, which is exactly the all-pairs validated cap,
#: so the Pareto scatter can colour by family and stay colour-vision safe.
FAMILY_SLOT: dict[str, int] = {"one-stage": 0, "two-stage": 1, "transformer": 2}

FAMILY_MARKER: dict[str, str] = {"one-stage": "o", "two-stage": "s", "transformer": "D"}

#: Real-time threshold. 25 FPS is the usual floor for smooth pedestrian video; it is drawn
#: on the Pareto plot so "real-time" is a visible line rather than a claim in the caption.
REALTIME_FPS = 25.0


def _save(fig: plt.Figure, path: Path, formats: tuple[str, ...] = ("png", "pdf")) -> list[Path]:
    """Save a figure as PNG (for the repo/dashboard) and PDF (vector, for LaTeX)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    written: list[Path] = []
    for fmt in formats:
        out = path.with_suffix(f".{fmt}")
        fig.savefig(out)
        written.append(out)
    plt.close(fig)
    logger.info("Wrote %s", " ".join(str(p.name) for p in written))
    return written


def _companion_csv(df: pd.DataFrame, path: Path) -> Path:
    """Write the figure's underlying numbers as the accessible table view."""
    out = path.with_suffix(".csv")
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out, index=False)
    return out


# ---------------------------------------------------------------------------------------
# Figure 1: accuracy / latency Pareto front  (RQ2)
# ---------------------------------------------------------------------------------------


def plot_pareto(
    results: list[dict[str, Any]],
    output: str | Path = "reports/figures/pareto",
    mode: str = "light",
    accuracy_key: str = "mr2_reasonable",
    accuracy_label: str = "MR$^{-2}$, Reasonable subset  (lower is better)",
    speed_key: str = "fps_p50",
) -> list[Path]:
    """Scatter accuracy against throughput, with the Pareto frontier drawn.

    The central figure for RQ2. A scatter of two measures is the right form here — the
    question *is* the trade-off, and any single-axis ranking would hide it. Note this is two
    measures on two **axes**, which is correct; it is not a dual-y-axis chart.

    Args:
        results: one dict per model, with ``name``, ``family``, *accuracy_key* and
            *speed_key*.
        output: path stem; ``.png``, ``.pdf`` and ``.csv`` are written.
        mode: ``"light"`` for print, ``"dark"`` for slides.
        accuracy_key: metric on the y-axis. Assumed **lower is better**.
        accuracy_label: y-axis label.
        speed_key: metric on the x-axis (higher is better).
    """
    theme = apply_style(mode)
    output = Path(output)

    rows = [
        r
        for r in results
        if r.get(speed_key) is not None
        and r.get(accuracy_key) is not None
        and np.isfinite(r[speed_key])
        and np.isfinite(r[accuracy_key])
    ]
    if not rows:
        logger.warning("No complete results for the Pareto plot; skipping.")
        return []

    fig, ax = plt.subplots(figsize=(7.2, 5.0))

    speeds = np.array([r[speed_key] for r in rows], dtype=np.float64)
    # Plotted as percentages: MR^-2 is universally reported as a percentage in this
    # literature, and a bare "0.152" invites being misread as 0.15%.
    accuracies = np.array([r[accuracy_key] for r in rows], dtype=np.float64) * 100.0

    # Fix the limits before annotating, so annotations anchored to the axes land inside it.
    ax.set_xlim(0, float(speeds.max()) * 1.20)
    pad = (accuracies.max() - accuracies.min()) * 0.18 or 1.0
    ax.set_ylim(accuracies.min() - pad, accuracies.max() + pad)

    # --- the real-time boundary, drawn behind everything ---
    ax.axvspan(0, REALTIME_FPS, color=theme.grid, alpha=0.55, zorder=0, linewidth=0)
    ax.axvline(REALTIME_FPS, color=theme.axis, linewidth=1.0, linestyle=(0, (4, 3)), zorder=1)
    ax.annotate(
        f"below {REALTIME_FPS:.0f} FPS\nnot real-time",
        xy=(REALTIME_FPS, ax.get_ylim()[1]),
        textcoords="offset points",
        xytext=(-8, -8),
        ha="right",
        va="top",
        fontsize=8,
        color=theme.text_muted,
        linespacing=1.35,
    )

    # --- the frontier ---
    frontier = pareto_frontier(speeds, accuracies, maximise_x=True)
    frontier_set = set(frontier.tolist())
    if len(frontier) > 1:
        ax.plot(
            speeds[frontier],
            accuracies[frontier],
            color=theme.axis,
            linewidth=1.4,
            zorder=2,
            label="Pareto frontier",
        )

    # --- the points, coloured by family ---
    seen_families: set[str] = set()
    for i, row in enumerate(rows):
        family = str(row.get("family", "one-stage"))
        colour = series_colour(theme, FAMILY_SLOT.get(family, 0), cap=SCATTER_SLOT_CAP)
        on_frontier = i in frontier_set

        ax.scatter(
            speeds[i],
            accuracies[i],
            s=150 if on_frontier else 95,
            color=colour,
            marker=FAMILY_MARKER.get(family, "o"),
            # A 2px surface ring keeps overlapping marks separable.
            edgecolors=theme.surface,
            linewidths=2.0,
            zorder=4 if on_frontier else 3,
            label=family if family not in seen_families else None,
        )
        seen_families.add(family)

        # Direct-label every point, and flip the label inward near the right edge so it
        # cannot be clipped by the axes.
        near_edge = speeds[i] > ax.get_xlim()[1] * 0.78
        ax.annotate(
            str(row["name"]),
            (speeds[i], accuracies[i]),
            textcoords="offset points",
            xytext=(-12, 8) if near_edge else (11, 3),
            ha="right" if near_edge else "left",
            fontsize=8.5,
            color=theme.text_primary,
            fontweight="bold" if on_frontier else "normal",
        )

    ax.set_xlabel("Throughput (FPS at median latency) — higher is better")
    ax.set_ylabel(accuracy_label)
    set_title(
        ax,
        "Accuracy vs speed: the real-time pedestrian detection trade-off",
        "Bottom-right is best: fast and accurate. Bold labels are on the Pareto frontier.",
        theme,
    )
    ax.grid(axis="both", color=theme.grid, linewidth=0.7)
    ax.yaxis.set_major_formatter(lambda v, _: f"{v:.0f}%")

    # Legend below the plot: the marks occupy a diagonal band, so every in-axes corner
    # either collides with a point or with the real-time annotation.
    ax.legend(
        loc="upper center",
        bbox_to_anchor=(0.5, -0.15),
        ncol=4,
        handletextpad=0.6,
        columnspacing=1.8,
    )
    fig.tight_layout()

    df = pd.DataFrame(
        {
            "model": [r["name"] for r in rows],
            "family": [r.get("family", "") for r in rows],
            "fps": speeds,
            accuracy_key: accuracies,
            "on_pareto_frontier": [i in set(frontier.tolist()) for i in range(len(rows))],
        }
    )
    _companion_csv(df, output)
    return _save(fig, output)


# ---------------------------------------------------------------------------------------
# Figure 2: miss rate vs FPPI curves  (RQ1)
# ---------------------------------------------------------------------------------------


def plot_miss_rate_curves(
    curves: dict[str, tuple[np.ndarray, np.ndarray]],
    output: str | Path = "reports/figures/miss_rate_fppi",
    mode: str = "light",
    title: str = "Miss rate vs false positives per image",
    subset_name: str = "Reasonable",
    mr2_values: dict[str, float] | None = None,
) -> list[Path]:
    """Plot the miss-rate/FPPI curves that MR^-2 summarises.

    Worth showing alongside the scalar: two models with the same MR^-2 can have very
    different shapes, and the shape is what tells you how the model behaves at the operating
    point you actually intend to deploy at.

    Both axes are logarithmic, which is the convention in this literature and is not
    cosmetic — MR^-2 integrates over log-spaced FPPI, so a log axis is the scale on which the
    metric's own averaging is uniform.

    Args:
        curves: model name -> ``(fppi, miss_rate)`` from
            :func:`pedx.eval.miss_rate.miss_rate_fppi_curve`.
        output: path stem.
        mode: theme.
        title: figure title.
        subset_name: named in the subtitle.
        mr2_values: optional MR^-2 per model, appended to each legend entry.
    """
    theme = apply_style(mode)
    output = Path(output)

    usable = {k: v for k, v in curves.items() if len(v[0]) > 1}
    if not usable:
        logger.warning("No usable curves; skipping the miss-rate figure.")
        return []

    if len(usable) > len(theme.series):
        raise ValueError(
            f"{len(usable)} curves exceeds the {len(theme.series)}-slot palette. "
            "Plot the top models and fold the rest into small multiples."
        )

    fig, ax = plt.subplots(figsize=(6.6, 4.8))

    # The FPPI window MR^-2 averages over, shaded so the metric's meaning is visible.
    ax.axvspan(1e-2, 1e0, color=theme.grid, alpha=0.5, zorder=0, linewidth=0)
    # Anchored to the bottom of the band: these curves run from top-left to bottom-right,
    # so the low-miss-rate floor is the one region they never occupy at low FPPI.
    ax.annotate(
        "MR$^{-2}$ averaging window",
        xy=(1.05e-2, 0.023),
        xytext=(3, 0),
        textcoords="offset points",
        fontsize=7.8,
        color=theme.text_muted,
        va="bottom",
        ha="left",
    )

    records: list[dict[str, Any]] = []
    for i, (name, (fppi, miss_rate)) in enumerate(sorted(usable.items())):
        colour = series_colour(theme, i)
        # Drop the leading zero-FPPI points, which cannot be drawn on a log axis.
        valid = fppi > 0
        x, y = fppi[valid], np.clip(miss_rate[valid], 1e-3, 1.0)

        label = name
        if mr2_values and name in mr2_values and np.isfinite(mr2_values[name]):
            label = f"{name}  (MR$^{{-2}}$ {mr2_values[name] * 100:.1f}%)"

        ax.plot(x, y, color=colour, linewidth=2.0, label=label, zorder=3 + i, solid_capstyle="round")
        records.extend(
            {"model": name, "fppi": float(a), "miss_rate": float(b)} for a, b in zip(x, y, strict=True)
        )

    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("False positives per image (FPPI)")
    ax.set_ylabel("Miss rate  (lower is better)")
    set_title(ax, title, f"{subset_name} subset · log-log axes", theme)

    ax.set_xlim(1e-3, 1e1)
    ax.set_ylim(0.02, 1.0)
    ax.grid(axis="both", which="major", color=theme.grid, linewidth=0.7)
    ax.grid(axis="both", which="minor", color=theme.grid, linewidth=0.4, alpha=0.6)

    # Percentage tick labels: "0.3" invites misreading as 0.3%, not 30%.
    ticks = [0.03, 0.05, 0.1, 0.2, 0.3, 0.5, 0.8, 1.0]
    ax.set_yticks(ticks)
    ax.set_yticklabels([f"{t * 100:.0f}%" for t in ticks])

    ax.legend(loc="lower left", handlelength=1.6)
    fig.tight_layout()

    _companion_csv(pd.DataFrame(records), output)
    return _save(fig, output)


# ---------------------------------------------------------------------------------------
# Figure 3: per-subset grouped bars  (RQ1)
# ---------------------------------------------------------------------------------------


def plot_subset_breakdown(
    results: list[dict[str, Any]],
    output: str | Path = "reports/figures/subset_breakdown",
    mode: str = "light",
    subsets: tuple[str, ...] = ("Reasonable", "Small", "Heavy", "All"),
    metric: str = "mr2",
) -> list[Path]:
    """Grouped bars: MR^-2 per occlusion/scale subset, per model.

    This is the figure that answers RQ1 directly. The expected shape — every model degrading
    sharply from *Reasonable* to *Heavy* — is the empirical statement that occlusion, not
    overall accuracy, is the binding constraint in crowds.

    Args:
        results: one dict per model, with ``name`` and ``subsets[name][metric]``.
        output: path stem.
        mode: theme.
        subsets: subset order along the x-axis, easiest to hardest.
        metric: key within each subset dict.
    """
    theme = apply_style(mode)
    output = Path(output)

    rows = [r for r in results if r.get("subsets")]
    if not rows:
        logger.warning("No subset results; skipping the breakdown figure.")
        return []
    if len(rows) > len(theme.series):
        raise ValueError(
            f"{len(rows)} models exceeds the {len(theme.series)}-slot palette. "
            "Select the models to compare, or facet into small multiples."
        )

    fig, ax = plt.subplots(figsize=(7.6, 4.6))

    n_models = len(rows)
    group_width = 0.80
    slot_width = group_width / n_models
    # A visible surface gap between adjacent bars, so groups read as groups.
    bar_width = slot_width * 0.86

    records: list[dict[str, Any]] = []
    max_value = 0.0

    for m, row in enumerate(rows):
        colour = series_colour(theme, m)
        positions: list[float] = []
        values: list[float] = []

        for s, subset in enumerate(subsets):
            value = row["subsets"].get(subset, {}).get(metric)
            if value is None or not np.isfinite(value):
                continue
            # Centre each model's bar within its slot inside the group.
            positions.append(s - group_width / 2 + (m + 0.5) * slot_width)
            values.append(float(value) * 100.0)
            records.append(
                {"model": row["name"], "subset": subset, metric: float(value) * 100.0}
            )

        if not positions:
            continue

        draw_bars(ax, positions, values, bar_width, colour)
        max_value = max(max_value, max(values))

        # One direct label per series, on the hardest subset, so the reader can attach a
        # name to a colour without the legend. A number on every bar would be noise.
        annotate_value(ax, positions[-1], values[-1], f"{values[-1]:.0f}", theme)

    ax.set_xticks(range(len(subsets)))
    ax.set_xticklabels(
        [
            {
                "Reasonable": "Reasonable\n≥50 px, ≥65% vis.",
                "Small": "Small\n50–75 px",
                "Heavy": "Heavy occlusion\n20–65% vis.",
                "All": "All\n≥20 px, ≥20% vis.",
            }.get(s, s)
            for s in subsets
        ],
        linespacing=1.6,
    )
    ax.set_ylabel("MR$^{-2}$ (%)  ·  lower is better")
    set_title(
        ax,
        "Where detectors fail: miss rate by scale and occlusion",
        "Every model degrades sharply under heavy occlusion — the binding constraint in crowds.",
        theme,
    )
    ax.set_xlim(-0.6, len(subsets) - 0.4)
    # Headroom for the legend row above the bars and the direct labels.
    ax.set_ylim(0, max_value * 1.28)

    handles = [
        plt.Line2D([], [], marker="s", linestyle="", markersize=7, color=series_colour(theme, m))
        for m in range(n_models)
    ]
    ax.legend(
        handles,
        [r["name"] for r in rows],
        loc="upper center",
        bbox_to_anchor=(0.5, -0.17),
        ncol=min(n_models, 5),
        columnspacing=1.6,
    )
    fig.tight_layout()

    _companion_csv(pd.DataFrame(records), output)
    return _save(fig, output)


# ---------------------------------------------------------------------------------------
# Figure 4: NMS ablation  (RQ3)
# ---------------------------------------------------------------------------------------


def plot_nms_ablation(
    ablation: list[dict[str, Any]],
    output: str | Path = "reports/figures/nms_ablation",
    mode: str = "light",
    metric: str = "mr2",
    baseline_variant: str = "greedy",
    ours_prefix: str = "crowd-aware",
) -> list[Path]:
    """Horizontal bars comparing NMS variants — the RQ3 result.

    One measure across labelled categories, so this is a single-series bar chart: one colour,
    no legend (the title names the measure), sorted best-to-worst, with every bar directly
    labelled. Horizontal because the category names are long.

    The baseline and "our" bars are distinguished by ink and annotation rather than by
    inventing extra hues, which would imply a categorical distinction that does not exist.

    Args:
        ablation: dicts with ``variant`` and *metric*.
        output: path stem.
        mode: theme.
        metric: the value to plot; assumed lower-is-better.
        baseline_variant: which variant is the reference for the delta annotation.
        ours_prefix: variants starting with this are highlighted as the contribution.
    """
    theme = apply_style(mode)
    output = Path(output)

    rows = [
        r for r in ablation if r.get(metric) is not None and np.isfinite(r[metric])
    ]
    if not rows:
        logger.warning("No ablation results; skipping the NMS figure.")
        return []

    # Best (lowest) at the top.
    rows = sorted(rows, key=lambda r: float(r[metric]), reverse=True)
    baseline = next(
        (float(r[metric]) for r in rows if r["variant"] == baseline_variant), None
    )

    fig, ax = plt.subplots(figsize=(7.2, 0.52 * len(rows) + 1.9))

    labels: list[str] = []
    for i, row in enumerate(rows):
        value = float(row[metric]) * 100.0
        is_ours = str(row["variant"]).startswith(ours_prefix)
        is_baseline = row["variant"] == baseline_variant

        # Ours in the accent, everything else in a recessive neutral: the comparison is
        # ours-vs-rest, and colour should say exactly that and nothing more.
        colour = theme.highlight if is_ours else theme.baseline
        draw_bars(ax, [i], [value], 0.62, colour, horizontal=True)

        text = f"{value:.1f}"
        if baseline is not None and not is_baseline:
            delta = (float(row[metric]) - baseline) * 100.0
            if abs(delta) >= 0.05:
                text += f"   ({delta:+.1f} pp)"
        annotate_value(ax, value, i, text, theme, ha="left", va="center", offset=(8, 0))

        name = str(row.get("label", row["variant"]))
        # Only add the marker when the label does not already say it.
        if is_baseline and "baseline" not in name.lower():
            name += "  ·  baseline"
        labels.append(name)

    ax.set_yticks(range(len(rows)))
    ax.set_yticklabels(labels)
    ax.set_xlabel("MR$^{-2}$ (%)  ·  lower is better")
    set_title(ax, "RQ3: does crowd-aware suppression recover the recall greedy NMS destroys?", theme=theme)
    ax.grid(axis="x", color=theme.grid, linewidth=0.7)
    ax.grid(axis="y", visible=False)
    ax.set_xlim(0, max(float(r[metric]) for r in rows) * 100.0 * 1.30)
    ax.set_ylim(-0.7, len(rows) - 0.3)
    ax.spines["bottom"].set_visible(True)
    fig.tight_layout()

    _companion_csv(pd.DataFrame(rows), output)
    return _save(fig, output)


# ---------------------------------------------------------------------------------------
# Figure 5: the controlled synthetic experiment  (RQ3, causal)
# ---------------------------------------------------------------------------------------


def plot_overlap_sensitivity(
    by_variant: dict[str, dict[float, float]],
    output: str | Path = "reports/figures/overlap_sensitivity",
    mode: str = "light",
    metric_label: str = "MR$^{-2}$ (%)  ·  lower is better",
) -> list[Path]:
    """Metric against the synthetic overlap dial, one line per NMS variant.

    The strongest form of the RQ3 evidence, because overlap is the *only* variable that moves
    (see :mod:`pedx.data.synthetic`). If the crowd-aware line separates from greedy as
    overlap rises, the mechanism is demonstrated rather than merely correlated.

    Args:
        by_variant: ``{variant: {overlap_level: metric}}``.
        output: path stem.
        mode: theme.
        metric_label: y-axis label.
    """
    theme = apply_style(mode)
    output = Path(output)

    usable = {k: v for k, v in by_variant.items() if len(v) > 1}
    if not usable:
        logger.warning("Not enough overlap levels; skipping the sensitivity figure.")
        return []
    if len(usable) > len(theme.series):
        raise ValueError(f"{len(usable)} variants exceeds the palette cap.")

    fig, ax = plt.subplots(figsize=(6.6, 4.4))

    records: list[dict[str, Any]] = []
    for i, (variant, series) in enumerate(sorted(usable.items())):
        colour = series_colour(theme, i)
        levels = sorted(series)
        values = [series[level] * 100.0 for level in levels]

        ax.plot(levels, values, color=colour, linewidth=2.0, marker="o", markersize=8,
                markeredgecolor=theme.surface, markeredgewidth=2.0, zorder=3 + i)
        # Label at the line's right end rather than in a legend box.
        ax.annotate(
            variant,
            (levels[-1], values[-1]),
            textcoords="offset points",
            xytext=(10, 0),
            va="center",
            fontsize=8.5,
            color=theme.text_primary,
            fontweight="bold",
        )
        records.extend(
            {"variant": variant, "overlap_level": lvl, "value": v}
            for lvl, v in zip(levels, values, strict=True)
        )

    ax.set_xlabel("Designed pairwise overlap (IoU between adjacent figures)")
    ax.set_ylabel(metric_label)
    set_title(
        ax,
        "Controlled experiment: miss rate as crowding increases",
        "Synthetic scenes; overlap is the only variable that changes",
        theme,
    )
    ax.grid(axis="both", color=theme.grid, linewidth=0.7)
    ax.set_ylim(bottom=0)
    # Headroom for the right-hand direct labels. The dial values are the x positions, so
    # the limit comes from the levels, not from the metric values.
    max_level = max(max(series) for series in usable.values())
    ax.set_xlim(left=-0.03, right=max_level * 1.25 if max_level > 0 else 1.0)
    fig.tight_layout()

    _companion_csv(pd.DataFrame(records), output)
    return _save(fig, output)


# ---------------------------------------------------------------------------------------
# Tables
# ---------------------------------------------------------------------------------------


def results_dataframe(results: list[dict[str, Any]]) -> pd.DataFrame:
    """Flatten benchmark results into a tidy frame."""
    rows: list[dict[str, Any]] = []
    for r in results:
        row: dict[str, Any] = {
            "Model": r.get("name"),
            "Family": r.get("family"),
            "Params (M)": r.get("n_params_m"),
            "Image size": r.get("imgsz"),
            "AP": r.get("AP"),
            "AP50": r.get("AP50"),
            "JI": r.get("ji"),
            "FPS (p50)": r.get("fps_p50"),
            "Latency p95 (ms)": r.get("latency_p95_ms"),
        }
        for subset, metrics in (r.get("subsets") or {}).items():
            row[f"MR2 {subset}"] = metrics.get("mr2")
        rows.append(row)
    return pd.DataFrame(rows)


def to_markdown_table(df: pd.DataFrame, float_format: str = "{:.3f}") -> str:
    """Render a frame as a Markdown table."""
    formatted = df.copy()
    for col in formatted.columns:
        if pd.api.types.is_float_dtype(formatted[col]):
            formatted[col] = formatted[col].map(
                lambda v: "—" if pd.isna(v) else float_format.format(v)
            )
    return formatted.to_markdown(index=False)


def to_latex_table(
    df: pd.DataFrame,
    caption: str,
    label: str,
    float_format: str = "{:.3f}",
    lower_is_better: tuple[str, ...] = ("MR2", "Latency"),
) -> str:
    """Render a frame as a ``booktabs`` LaTeX table with the best value bolded per column.

    Requires ``\\usepackage{booktabs}``. Bolding is computed here rather than left to the
    reader: with four subsets and six models, finding the winner by eye is error-prone, and
    a wrong bold in a thesis table is a correction you do not want in your viva.
    """
    formatted = df.copy()

    for col in formatted.columns:
        if not pd.api.types.is_numeric_dtype(formatted[col]):
            continue
        values = formatted[col].astype(float)
        if values.notna().sum() == 0:
            formatted[col] = "—"
            continue

        minimise = any(token.lower() in col.lower() for token in lower_is_better)
        best = values.min() if minimise else values.max()

        formatted[col] = [
            "—"
            if pd.isna(v)
            else (
                f"\\textbf{{{float_format.format(v)}}}"
                if np.isclose(v, best)
                else float_format.format(v)
            )
            for v in values
        ]

    body = formatted.to_latex(
        index=False,
        escape=False,
        column_format="l" + "r" * (len(formatted.columns) - 1),
    )
    # Swap pandas' \toprule/\midrule block for a clean booktabs float.
    body = body.replace("\\begin{tabular}", "\\begin{tabular}")

    return (
        "\\begin{table}[htbp]\n"
        "  \\centering\n"
        f"  \\caption{{{caption}}}\n"
        f"  \\label{{tab:{label}}}\n"
        "  \\small\n"
        f"{body}"
        "\\end{table}\n"
    )


def write_report(
    results: list[dict[str, Any]],
    ablation: list[dict[str, Any]] | None = None,
    output_dir: str | Path = "reports",
    hardware: dict[str, Any] | None = None,
    mode: str = "light",
) -> dict[str, Any]:
    """Generate the full set of figures and tables.

    Returns:
        Dict of written paths, keyed by artefact name.
    """
    output_dir = Path(output_dir)
    figures_dir = output_dir / "figures"
    figures_dir.mkdir(parents=True, exist_ok=True)

    written: dict[str, Any] = {}

    # --- raw results, so nothing has to be recomputed to answer a question later ---
    raw_path = output_dir / "results.json"
    with raw_path.open("w", encoding="utf-8") as fh:
        json.dump(
            {"hardware": hardware or {}, "results": results, "ablation": ablation or []},
            fh,
            indent=2,
            default=str,
        )
    written["results_json"] = raw_path

    # --- figures ---
    if results:
        written["pareto"] = plot_pareto(results, figures_dir / "pareto", mode=mode)
        # Cap the subset figure at the palette limit; the table still carries every model.
        written["subsets"] = plot_subset_breakdown(
            results[:5], figures_dir / "subset_breakdown", mode=mode
        )

    if ablation:
        written["nms_ablation"] = plot_nms_ablation(
            ablation, figures_dir / "nms_ablation", mode=mode
        )

    # --- tables ---
    df = results_dataframe(results)
    if not df.empty:
        markdown = to_markdown_table(df)
        latex = to_latex_table(
            df,
            caption=(
                "Pedestrian detection accuracy and throughput on CrowdHuman val. "
                "MR$^{-2}$ and latency: lower is better. AP, JI and FPS: higher is better."
            ),
            label="main-results",
        )
        (output_dir / "results.md").write_text(
            "# Benchmark results\n\n"
            + (f"Hardware: `{hardware.get('device', 'unknown')}`\n\n" if hardware else "")
            + markdown
            + "\n",
            encoding="utf-8",
        )
        (output_dir / "results.tex").write_text(latex, encoding="utf-8")
        written["results_md"] = output_dir / "results.md"
        written["results_tex"] = output_dir / "results.tex"

    if ablation:
        ab_df = pd.DataFrame(ablation)
        (output_dir / "ablation.md").write_text(
            "# NMS ablation (RQ3)\n\n" + to_markdown_table(ab_df) + "\n", encoding="utf-8"
        )
        (output_dir / "ablation.tex").write_text(
            to_latex_table(
                ab_df,
                caption="Effect of the suppression algorithm on crowded-scene accuracy.",
                label="nms-ablation",
            ),
            encoding="utf-8",
        )
        written["ablation_md"] = output_dir / "ablation.md"

    logger.info("Report written to %s", output_dir)
    return written
