"""Shared figure style: dark ink on white, thin marks, recessive grid, 150 dpi PNGs."""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
FIGURES = ROOT / "figures"
FIGURES.mkdir(exist_ok=True)

INK = "#191919"
INK2 = "#666666"
GRID = "#e6e6e6"
BLUE = "#257de0"  # categorical slot 1: data / ours
ORANGE = "#f47230"  # slot 2: model / Gaia
AQUA = "#00b894"  # slot 3
SEQ_CMAP = "Blues"  # sequential: one hue, light -> dark

plt.rcParams.update(
    {
        "figure.facecolor": "white",
        "axes.facecolor": "white",
        "savefig.facecolor": "white",
        "axes.edgecolor": INK2,
        "axes.labelcolor": INK,
        "axes.titlecolor": INK,
        "axes.titlesize": 11,
        "axes.titleweight": "bold",
        "axes.labelsize": 10,
        "xtick.color": INK2,
        "ytick.color": INK2,
        "xtick.labelcolor": INK,
        "ytick.labelcolor": INK,
        "text.color": INK,
        "axes.grid": True,
        "grid.color": GRID,
        "grid.linewidth": 0.6,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "lines.linewidth": 1.5,
        "legend.frameon": False,
        "font.size": 10,
    }
)


def save(fig, name: str) -> Path:
    p = FIGURES / name
    fig.savefig(p, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return p
