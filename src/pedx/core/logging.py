"""Console + file logging with a single Rich console shared across the project."""

from __future__ import annotations

import logging
import sys
from pathlib import Path

from rich.console import Console
from rich.logging import RichHandler
from rich.table import Table
from rich.theme import Theme

_THEME = Theme(
    {
        "info": "cyan",
        "good": "bold green",
        "warn": "yellow",
        "bad": "bold red",
        "metric": "bold magenta",
        "dim": "grey58",
    }
)

console = Console(theme=_THEME, highlight=False)

_CONFIGURED = False


def setup_logging(level: str = "INFO", log_file: str | Path | None = None) -> logging.Logger:
    """Configure root logging once; repeat calls only add the file handler."""
    global _CONFIGURED

    root = logging.getLogger()
    if not _CONFIGURED:
        root.setLevel(logging.DEBUG)
        for handler in list(root.handlers):
            root.removeHandler(handler)
        rich_handler = RichHandler(
            console=console,
            rich_tracebacks=True,
            show_path=False,
            # Markup is OFF for log records on purpose. With it on, Rich parses any
            # bracketed text as a style tag, so a message like "export [train]: 30 images"
            # silently loses "[train]". Styled user-facing output goes through
            # `console.print`, which has the theme; log records stay literal.
            markup=False,
            log_time_format="%H:%M:%S",
        )
        rich_handler.setLevel(getattr(logging, level.upper(), logging.INFO))
        root.addHandler(rich_handler)
        # Ultralytics is extremely chatty at INFO; we surface what matters ourselves.
        logging.getLogger("ultralytics").setLevel(logging.WARNING)
        logging.getLogger("matplotlib").setLevel(logging.WARNING)
        logging.getLogger("PIL").setLevel(logging.WARNING)
        _CONFIGURED = True

    if log_file is not None:
        log_file = Path(log_file)
        log_file.parent.mkdir(parents=True, exist_ok=True)
        existing = {getattr(h, "baseFilename", None) for h in root.handlers}
        if str(log_file.resolve()) not in existing:
            fh = logging.FileHandler(log_file, encoding="utf-8")
            fh.setLevel(logging.DEBUG)
            fh.setFormatter(
                logging.Formatter("%(asctime)s | %(levelname)-8s | %(name)s | %(message)s")
            )
            root.addHandler(fh)

    return root


def get_logger(name: str) -> logging.Logger:
    return logging.getLogger(name)


def banner(title: str, subtitle: str = "") -> None:
    """Print a run header so long console logs stay navigable."""
    console.rule(f"[good]{title}[/good]")
    if subtitle:
        console.print(f"  [dim]{subtitle}[/dim]")


def print_table(
    title: str,
    columns: list[str],
    rows: list[list[object]],
    highlight_col: int | None = None,
    higher_is_better: bool = True,
) -> None:
    """Render a results table, optionally bolding the best value in one column."""
    table = Table(title=title, title_style="bold", header_style="bold cyan", expand=False)

    # Right-align a column only when every value in it is a number. Right-aligning prose
    # (a description, a file path) makes a table markedly harder to scan.
    def _is_numeric(value: object) -> bool:
        if isinstance(value, bool):
            return False
        if isinstance(value, (int, float)):
            return True
        try:
            float(str(value).rstrip("%"))
        except ValueError:
            return False
        return True

    for i, col in enumerate(columns):
        values = [row[i] for row in rows if i < len(row)]
        numeric = bool(values) and all(_is_numeric(v) for v in values)
        table.add_column(
            col,
            justify="right" if numeric else "left",
            overflow="fold" if not numeric else "ellipsis",
        )

    best_row = None
    if highlight_col is not None and rows:
        numeric = []
        for idx, row in enumerate(rows):
            try:
                numeric.append((float(row[highlight_col]), idx))
            except (TypeError, ValueError):
                continue
        if numeric:
            best_row = (max(numeric) if higher_is_better else min(numeric))[1]

    for idx, row in enumerate(rows):
        cells = [str(c) for c in row]
        if idx == best_row:
            cells = [f"[metric]{c}[/metric]" for c in cells]
        table.add_row(*cells)

    console.print(table)


def die(message: str, code: int = 1) -> None:
    """Print an error and exit. Used by the CLI for user-facing failures."""
    console.print(f"[bad]error:[/bad] {message}")
    sys.exit(code)
