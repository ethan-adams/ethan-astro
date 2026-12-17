"""Lane 4 probe, step 4: periodogram figures from scripts/lane4_periodogram.py output.

Writes:
  figures/lane4/periodograms_top.png          TOP 30 windows, Gaia period marked
  figures/lane4/periodograms_known_control.png KNOWN windows + CONTROL windows
  figures/lane4/outcomes.png                  outcome counts per group
  figures/lane4/worked_example.png            residuals vs time and phase-folded

Run: PYTHONPATH=. uv run python scripts/lane4_figures.py
"""
from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from parallax.plots import AQUA, BLUE, INK, INK2, ORANGE, save

ROOT = Path(__file__).resolve().parents[1]
D = ROOT / "data" / "lane4"
RES = ROOT / "results"

SHORT = {"re-detected": "re-detected", "significant, other period": "signif., other P",
         "not re-detected": "not re-detected", "significant": "significant",
         "not significant": "not significant", "insufficient": "too few transits"}


def panel(a, r, conf):
    f = D / f"pgram_{int(r.source_id)}.npz"
    if not f.exists():
        a.text(0.5, 0.5, SHORT.get(r.outcome, r.outcome), ha="center", transform=a.transAxes)
        a.set_title(f"({int(r.number_mp)})", fontsize=8)
        return
    z = np.load(f)
    per = 24 / z["freq"]
    a.plot(per, z["power"], color=BLUE, lw=0.9)
    a.axhline(float(z["null_p99"]), color=INK2, ls="--", lw=0.8)
    if pd.notna(r.get("gaia_period_h")):
        a.axvline(r.gaia_period_h, color=ORANGE, lw=1.4)
    if conf is not None:
        for po in conf.loc[conf.number_mp == r.number_mp, "orb_period_d"].dropna() * 24:
            a.axvline(po, color=AQUA, lw=1.4, ls="-.")
    a.set_xscale("log")
    a.set_xlim(3, max(per.max(), 300))
    a.set_ylim(0, 1.05)
    a.tick_params(labelsize=7)
    a.grid(False)
    a.set_title(f"({int(r.number_mp)})  FAP {r.fap:.3f}\n{SHORT.get(r.outcome, r.outcome)}",
                fontsize=8)


def grid(df, name, title, conf=None, ncol=6):
    n = len(df)
    nrow = int(np.ceil(n / ncol))
    fig, ax = plt.subplots(nrow, ncol, figsize=(2.3 * ncol, 2.0 * nrow + 0.9), sharey=True)
    ax = np.atleast_2d(ax)
    for i, (_, r) in enumerate(df.iterrows()):
        panel(ax.flat[i], r, conf)
    for j in range(n, ax.size):
        ax.flat[j].axis("off")
    for a in ax[-1]:
        a.set_xlabel("period (h)", fontsize=8)
    for a in ax[:, 0]:
        a.set_ylabel("LS power", fontsize=8)
    fig.suptitle(title, fontsize=11, fontweight="bold")
    fig.text(0.5, 0.005, "blue: our periodogram of per-transit AL residuals.  orange: Gaia wobble_period.  "
             "dash-dot aqua: known orbital period.  dashed gray: 99th pct of time-scrambled max power.",
             ha="center", fontsize=8, color=INK2)
    fig.tight_layout(rect=(0, 0.02, 1, 0.97))
    save(fig, name)


def worked(r, name, conf):
    w = pd.read_parquet(D / f"series_{int(r.source_id)}.parquet")
    t = (w.t - w.t.min()).to_numpy() * 24  # hours
    y, dy = w.y.to_numpy(), w.dy.to_numpy()

    def fit(P):
        X = np.column_stack([np.ones_like(t), np.sin(2 * np.pi * t / P), np.cos(2 * np.pi * t / P)])
        W = 1 / dy**2
        beta = np.linalg.solve(X.T @ (X * W[:, None]), X.T @ (W * y))
        return beta

    fig, ax = plt.subplots(1, 2, figsize=(12, 4.2), gridspec_kw={"width_ratios": [1.6, 1]})
    a = ax[0]
    a.errorbar(t, y, yerr=dy, fmt="o", ms=4, color=INK, elinewidth=0.7, label="per-transit mean AL residual")
    tt = np.linspace(t.min(), t.max(), 800)
    for P, col, lab in [(r.gaia_period_h, ORANGE, f"sinusoid at Gaia P = {r.gaia_period_h:.1f} h"),
                        (r.our_period_h, BLUE, f"sinusoid at our P = {r.our_period_h:.1f} h")]:
        b = fit(P)
        a.plot(tt, b[0] + b[1] * np.sin(2 * np.pi * tt / P) + b[2] * np.cos(2 * np.pi * tt / P),
               color=col, lw=1.5, label=lab)
    a.set(xlabel="hours since window start", ylabel="AL residual to orbit fit (mas)",
          title=f"({int(r.number_mp)}) {str(r.denomination).title()}: one 10-day window, "
                f"{int(r.n_transits)} transits")
    a.legend(fontsize=8, loc="best")
    a = ax[1]
    P = r.gaia_period_h
    ph = (t / P) % 1.0
    b = fit(P)
    for off in (0, 1):
        a.errorbar(ph + off, y, yerr=dy, fmt="o", ms=4, color=INK, elinewidth=0.7)
    pp = np.linspace(0, 2, 400)
    a.plot(pp, b[0] + b[1] * np.sin(2 * np.pi * pp) + b[2] * np.cos(2 * np.pi * pp), color=ORANGE, lw=1.5)
    a.set(xlabel=f"phase at Gaia period {P:.1f} h (shown twice)", ylabel="AL residual (mas)",
          title=f"Folded: Gaia amp {r.gaia_amp_mas:.2f} mas, ours {r.our_amp_mas:.2f} mas, FAP {r.fap:.4f}")
    lit = conf.loc[conf.number_mp == r.number_mp, "orb_period_d"].dropna() * 24
    note = (f"known orbital period {', '.join(f'{x:.1f} h' for x in lit)}" if len(lit)
            else "no known satellite")
    span_h = r.span_d * 24
    fig.text(0.5, -0.02, f"{note}.  Window span {span_h:.0f} h = {span_h / r.gaia_period_h:.1f} cycles of "
             f"Gaia's period.  Our verdict: {r.outcome}.", ha="center", fontsize=9, color=INK2)
    fig.tight_layout()
    save(fig, name)
    return r


def outcomes(pg):
    groups = ["TOP", "KNOWN", "CONTROL"]
    cats = [("re-detected", BLUE), ("significant, other period", ORANGE), ("significant", ORANGE),
            ("not re-detected", "#bdbdbd"), ("not significant", "#bdbdbd"),
            ("insufficient", "#e6e6e6")]
    fig, a = plt.subplots(figsize=(8, 2.8))
    for i, g in enumerate(groups):
        sub = pg[pg.group == g]
        left = 0
        for c, col in cats:
            n = int((sub.outcome == c).sum())
            if n:
                a.barh(i, n, left=left, color=col, edgecolor="white", linewidth=2, height=0.6)
                lab = f"{SHORT[c]}\n{n}" if n >= 3 else f"{SHORT[c].split()[0][:6]}.\n{n}"
                a.text(left + n / 2, i, lab, ha="center", va="center", fontsize=7.5, color=INK)
                left += n
    a.set_yticks(range(len(groups)), [f"{g} ({int((pg.group == g).sum())})" for g in groups])
    a.invert_yaxis()
    a.set_xlabel("windows")
    a.grid(False)
    a.set_title("Independent re-detection from per-observation residuals (FAP < 0.01)")
    save(fig, "lane4/outcomes.png")


def main():
    pg = pd.read_csv(RES / "lane4_periodograms.csv")
    conf = pd.read_csv(D / "johnston_confirmed.csv")
    top = pg[pg.group == "TOP"]
    grid(top, "lane4/periodograms_top.png",
         "Top 30 DR4 wobble windows by SNR: our periodogram vs Gaia's period")
    kc = pg[pg.group.isin(["KNOWN", "CONTROL"]) & (pg.outcome != "insufficient")]
    grid(kc, "lane4/periodograms_known_control.png",
         "Known binaries (first 10) and size-matched non-detections (last 10)", conf=conf, ncol=5)
    outcomes(pg)
    # Example A: the best-SNR KNOWN window we re-detect AND whose Gaia period matches the
    # literature orbital period. Example B: the single highest-SNR window in the table.
    lit = conf.groupby("number_mp").orb_period_d.apply(lambda x: list(x.dropna() * 24))
    k = pg[(pg.group == "KNOWN") & (pg.outcome == "re-detected")].copy()
    k["lit_ok"] = [any(abs(g - q) <= 0.1 * q for q in lit.get(n, []))
                   for g, n in zip(k.gaia_period_h, k.number_mp)]
    a = k[k.lit_ok].sort_values("gaia_snr", ascending=False).iloc[0]
    b = top.sort_values("gaia_snr", ascending=False).iloc[0]
    worked(a, "lane4/worked_example.png", conf)
    worked(b, "lane4/worked_example_top_snr.png", conf)
    print("worked examples:", int(a.number_mp), int(b.number_mp))


if __name__ == "__main__":
    main()
