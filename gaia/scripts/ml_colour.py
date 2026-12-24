"""Colour test with ZTF: lensing magnifies every colour by the same factor, so the brightening in
ZTF g and r inside the event window should match (blending can differ a little by colour).
Be stars and young stars usually brighten unequally. Reports the g and r brightening (flux ratio
minus 1, nightly medians, window = t0 +/- the physical model's half-width) and their ratio."""
import sys
from pathlib import Path
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent)); sys.path.insert(0, str(HERE))
import numpy as np, pandas as pd
from parallax import gaia
import ext_ztf

DATA = gaia.ROOT.parent / "data"
s = pd.read_csv(DATA / "ml_survivors.csv").set_index("source_id")
ph = pd.read_parquet(DATA / "ext" / "physical_survivors.parquet").set_index("source_id")
cm = pd.read_parquet(DATA / "ext" / "combined_survivors.parquet").set_index("source_id")
rows = []
for sid in ph.index:
    r, p = s.loc[sid], ph.loc[sid]
    z = ext_ztf.load(sid, r.ra, r.dec)
    if z is None or z.empty: continue
    half = max(p.tE_phys * np.sqrt(max(1.5 ** 2 - min(p.u0_phys, 1.4) ** 2, 0.1)), 15)
    res = dict(source_id=sid, ztf=cm.loc[sid, "ztf"])
    for b in ("zg", "zr"):
        d = z[(z.filtercode == b) & (z.mag > 12.5)]
        n = pd.DataFrame({"n": np.floor(d.mjd), "t": d.mjd, "f": 10 ** (-0.4 * d.mag)}).groupby("n").median()
        win = np.abs(n.t - r.t0_mjd) < half
        res[f"n_{b}"] = int(win.sum())
        res[f"lift_{b}"] = n.f[win].median() / n.f[~win].median() - 1 if win.sum() >= 3 and (~win).sum() >= 10 else np.nan
        res[f"err_{b}"] = 1.4826 * np.median(np.abs(n.f[~win] / n.f[~win].median() - 1)) / np.sqrt(max(win.sum(), 1)) if (~win).sum() >= 10 else np.nan
    res["g_over_r"] = res["lift_zg"] / res["lift_zr"] if res.get("lift_zr", 0) and np.isfinite(res.get("lift_zr", np.nan)) else np.nan
    rows.append(res)
o = pd.DataFrame(rows)
o["sig_g"], o["sig_r"] = o.lift_zg / o.err_zg, o.lift_zr / o.err_zr
o.to_parquet(DATA / "ext" / "colour_survivors.parquet")
show = o[(o.sig_g > 3) & (o.sig_r > 3)]
print(show[["source_id", "ztf", "n_zg", "n_zr", "lift_zg", "lift_zr", "g_over_r", "sig_g", "sig_r"]].round(3).to_string())
