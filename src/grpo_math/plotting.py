"""Shared matplotlib styling for the run's PNG charts.

Uses the Agg backend (no display needed) and a small validated palette:
categorical slots 1-3 (blue/orange/aqua) are the documented colorblind-safe
subset; light-surface ink and grid tokens keep the chrome recessive. Because
slot 3 (aqua) sits below 3:1 contrast on the light surface, bar charts that
use it carry direct value labels.
"""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402

# Categorical palette slots 1-3, in fixed assignment order (never cycled).
SERIES_COLORS = ("#2a78d6", "#eb6834", "#1baf7a")
SURFACE = "#fcfcfb"
PRIMARY_INK = "#0b0b0b"
SECONDARY_INK = "#52514e"
MUTED_INK = "#898781"
GRIDLINE = "#e1e0d9"
BASELINE = "#c3c2b7"


def apply_style() -> None:
    """Set rcParams for every chart in this project."""
    plt.rcParams.update(
        {
            "figure.facecolor": SURFACE,
            "axes.facecolor": SURFACE,
            "savefig.facecolor": SURFACE,
            "text.color": PRIMARY_INK,
            "axes.labelcolor": SECONDARY_INK,
            "axes.titlecolor": PRIMARY_INK,
            "axes.edgecolor": BASELINE,
            "axes.linewidth": 1.0,
            "axes.grid": True,
            "axes.grid.axis": "y",
            "grid.color": GRIDLINE,
            "grid.linewidth": 0.8,
            "xtick.color": MUTED_INK,
            "ytick.color": MUTED_INK,
            "font.family": ["Segoe UI", "DejaVu Sans", "sans-serif"],
            "axes.spines.top": False,
            "axes.spines.right": False,
            "lines.linewidth": 2.0,
            "legend.frameon": False,
        }
    )


def new_axes(width: float = 8.0, height: float = 4.2):
    """Create a styled single Axes."""
    apply_style()
    _, ax = plt.subplots(figsize=(width, height))
    return ax


def save_axes(ax, path, title: str, xlabel: str, ylabel: str) -> None:
    """Title, axis labels, tight layout and save; returns nothing."""
    ax.set_title(title)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.figure.tight_layout()
    ax.figure.savefig(path, dpi=150)
    plt.close(ax.figure)
