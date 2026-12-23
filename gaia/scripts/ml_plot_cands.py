"""Grid of candidate light curves (G black, BP blue, RP red) with the fitted G model."""
import sys, glob
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np, pandas as pd, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from parallax import microlens
cands = pd.read_parquet(sys.argv[1]); out = sys.argv[2]
SCAN = Path(__file__).resolve().parents[2] / "data" / "ml_scan"
n = len(cands); cols = 4; rows = int(np.ceil(n / cols))
fig, ax = plt.subplots(rows, cols, figsize=(16, 2.6 * rows), squeeze=False); ax = ax.ravel()
for a, r in zip(ax, cands.itertuples(index=False)):
    stem = r.file.replace("data/", "").replace("/", "__").replace(".parquet", "")
    lc = pd.read_parquet(SCAN / f"{stem}.lc.parquet"); lc = lc[lc.source_id == r.source_id]
    for b, c in (("bp", "#3b7dd8"), ("rp", "#d8453b"), ("g", "k")):
        t, f = lc[f"{b}_obs_time"].to_numpy(float), lc[f"{b}_flux"].to_numpy(float)
        ok = np.isfinite(t) & np.isfinite(f) & (f > 0)
        m = -2.5 * np.log10(f[ok]); a.plot(t[ok], m - np.median(m) + {"g": 0, "bp": 0.8, "rp": -0.8}[b], ".", color=c, ms=2.5)
    tt = np.linspace(1650, 3700, 3000)
    A = microlens.magnification(np.hypot(r.u0, (tt - r.t0) / r.tE))
    a.plot(tt, -2.5 * np.log10(r.fs_g * A + 1 - r.fs_g), color="#e0218a", lw=1.2)
    a.invert_yaxis(); a.set_ylim(1.6, -3.5)
    a.set_title(f"{r.source_id}  tE={r.tE:.0f}d  {'KNOWN' if r.known else 'not in Gaia list'}", fontsize=8,
                color="k" if r.known else "#c00")
    a.tick_params(labelsize=7)
for a in ax[n:]: a.axis("off")
fig.tight_layout(); fig.savefig(out, dpi=75)
