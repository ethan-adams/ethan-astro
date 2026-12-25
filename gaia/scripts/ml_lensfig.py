"""Figure: what the lenses are. Left, lens mass (median, 16-84%) against event timescale (blending
bracket), coloured by the most probable type; rings mark a measured theta_E, squares a measured pi_E.
Right, type probabilities for every event, sorted by P(star).
Usage: ml_lensfig.py out.png"""
import sys
from pathlib import Path
import numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[2]
g = pd.read_parquet(ROOT / "data" / "ext" / "galmodel.parquet")
al = pd.read_parquet(ROOT / "data" / "ext" / "astrolens.parquet")[["source_id", "dchi2", "null_p95"]]
g = g.merge(al, on="source_id", how="left")
g["th_det"] = (g.dchi2 > g.null_p95) & (g.dchi2 > 9)
KINDS = [("p_star", "star", "#4c78a8"), ("p_bd", "brown dwarf", "#9ecae9"), ("p_wd", "white dwarf", "#f58518"),
         ("p_ns", "neutron star", "#e45756"), ("p_bh", "black hole", "#222222")]
g["top"] = g[[k for k, _, _ in KINDS]].idxmax(axis=1)
col = {k: c for k, _, c in KINDS}

fig, (a, b) = plt.subplots(1, 2, figsize=(15, 6.5), gridspec_kw=dict(width_ratios=[1.1, 1]))
for k, lab, c in KINDS:
    x = g[g.top == k]
    if x.empty: continue
    a.errorbar(x.tE, x.M_med, xerr=[x.tE - x.tE_lo, x.tE_hi - x.tE], yerr=[x.M_med - x.M_lo, x.M_hi - x.M_med],
               fmt="o", color=c, ms=6, lw=0.8, alpha=0.85, label=f"most likely {lab}")
d = g[g.th_det]; a.plot(d.tE, d.M_med, "o", ms=14, mfc="none", mec="k", mew=1.2, label="theta_E measured (Gaia astrometry)")
d = g[g.piE_used.notna()]; a.plot(d.tE, d.M_med, "s", ms=13, mfc="none", mec="#2ca02c", mew=1.5, label="pi_E measured (parallax)")
a.set_xscale("log"); a.set_yscale("log"); a.set_xlabel("event timescale tE (days)"); a.set_ylabel("lens mass (solar masses)")
a.set_title("Lens mass from a Milky Way model, all 63 shortlisted events", fontsize=11)
a.axhline(0.08, color="0.6", lw=0.8, ls=":"); a.set_xlim(10, 1500); a.text(11, 0.085, "star / brown dwarf limit", fontsize=8, color="0.4")
a.legend(fontsize=8, loc="upper left"); a.grid(alpha=0.2, which="both")

o = g.sort_values("p_star", ascending=False).reset_index(drop=True)
left = np.zeros(len(o))
for k, lab, c in KINDS:
    b.barh(np.arange(len(o)), o[k], left=left, color=c, label=lab, height=0.85); left += o[k].to_numpy()
b.set_yticks(np.arange(len(o))); b.set_yticklabels([str(s) for s in o.source_id], fontsize=5.5); b.invert_yaxis()
b.set_xlim(0, 1); b.set_xlabel("probability"); b.set_title("What each lens probably is", fontsize=11)
b.legend(fontsize=8, ncol=5, loc="lower center", bbox_to_anchor=(0.5, -0.16))
fig.tight_layout(); fig.savefig(sys.argv[1], dpi=110)
