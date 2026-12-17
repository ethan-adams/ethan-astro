"""Lane 1 probe, step 4a/4b: catalog-level figures.

(a) figures/lane1/a_mmr_vs_period.png: modified minimum mass ratio vs period, all 6,224,
    strong subset (3-sigma lower bound > 1) highlighted, TESS-probed stars ringed.
(b) figures/lane1/b_cmd.png: observed G vs BP-RP and absolute G vs BP-RP.

Run: PYTHONPATH=. uv run python scripts/lane1_figures.py
"""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
D = ROOT / "data" / "lane1"
F = ROOT / "figures" / "lane1"
F.mkdir(parents=True, exist_ok=True)

GREY, STRONG, RING = "#9aa3ad", "#d1495b", "#1b4965"


def main() -> None:
    df = pd.read_parquet(D / "cc_full.parquet")
    s = df.mod_min_mass_ratio_three_sigma > 1
    probed = set()
    cls = D / "tess_classes.csv"
    if cls.exists():
        probed = set(pd.read_csv(cls).source_id)
    pr = df.source_id.isin(probed)

    fig, ax = plt.subplots(figsize=(8, 5.2))
    ax.scatter(df.period[~s], df.mod_min_mass_ratio[~s], s=3, c=GREY, alpha=0.5, lw=0, label=f"all candidates (n={(~s).sum():,})")
    ax.scatter(df.period[s], df.mod_min_mass_ratio[s], s=9, c=STRONG, lw=0, label=f"strong: 3σ lower bound > 1 (n={s.sum()})")
    if pr.any():
        ax.scatter(df.period[pr], df.mod_min_mass_ratio[pr], s=60, facecolors="none", edgecolors=RING, lw=1.2, label=f"TESS-checked here (n={pr.sum()})")
    ax.axhline(1, color="k", lw=0.8, ls="--")
    ax.text(0.26, 1.04, "q = 1: unseen companion as massive as the star", fontsize=8)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("Gaia orbital period (days)")
    ax.set_ylabel("modified minimum mass ratio  q̂_min = M_unseen / M_star")
    ax.set_title("Gaia DR4 compact-companion candidates: mass ratio vs period")
    ax.legend(loc="upper right", fontsize=8, frameon=False)
    fig.tight_layout()
    fig.savefig(F / "a_mmr_vs_period.png", dpi=150)
    plt.close(fig)

    fig, axs = plt.subplots(1, 2, figsize=(11, 5.2))
    for ax, y, lab in [(axs[0], "phot_g_mean_mag", "apparent G (mag)"), (axs[1], "abs_g", "absolute G (mag, no extinction correction)")]:
        ax.scatter(df.bp_rp[~s], df[y][~s], s=3, c=GREY, alpha=0.5, lw=0, label="all candidates")
        ax.scatter(df.bp_rp[s], df[y][s], s=9, c=STRONG, lw=0, label="strong subset")
        if pr.any():
            ax.scatter(df.bp_rp[pr], df[y][pr], s=60, facecolors="none", edgecolors=RING, lw=1.2, label="TESS-checked")
        ax.invert_yaxis()
        ax.set_xlabel("BP − RP (mag)")
        ax.set_ylabel(lab)
    axs[1].axhline(4, color="k", lw=0.8, ls="--")
    axs[1].text(axs[1].get_xlim()[1] - 0.05, 3.8, "Kraft break (M_G ≈ 4)", ha="right", fontsize=8)
    axs[0].legend(loc="lower left", fontsize=8, frameon=False)
    fig.suptitle("Where the candidates sit on the colour–magnitude diagram")
    fig.tight_layout()
    fig.savefig(F / "b_cmd.png", dpi=150)
    plt.close(fig)
    print("wrote", F / "a_mmr_vs_period.png", F / "b_cmd.png")


if __name__ == "__main__":
    main()
