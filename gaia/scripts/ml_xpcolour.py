"""Colour test using Gaia alone (works in the south, where ZTF cannot look). Lensing brightens every
colour by the same factor. Light leaking in from a neighbour does not: BP and RP are measured
through a larger window than G, so contamination lifts them by a different amount.

For each star: take the epochs where G is lifted (> 3 robust sigma, +-1.5 d), and measure the
brightening (median flux in those epochs / median outside, minus 1) in G, BP and RP. Reports
BP/G and RP/G lift ratios. Calibrated on Gaia's own published events (gaia/results/ml_xpcolour_known.parquet).

Usage: ml_xpcolour.py candidates.csv out.parquet"""
import sys
from pathlib import Path
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import numpy as np, pandas as pd
from parallax import gaia, microlens

DATA = gaia.ROOT.parent / "data"


def lifts(lc):
    t, f, _ = lc["g"]
    if len(f) < 20: return None
    fm = np.median(f); mad = 1.4826 * np.median(np.abs(f - fm))
    up = t[f > fm + 3 * mad]
    if len(up) < 2: return None
    out = {"n_up": len(up)}
    for b, B in (("g", "G"), ("bp", "BP"), ("rp", "RP")):
        tb, fb, _ = lc[b]
        if len(fb) < 20: out[B] = np.nan; continue
        w = np.min(np.abs(tb[:, None] - up[None, :]), axis=1) < 1.5
        out[B] = np.median(fb[w]) / np.median(fb[~w]) - 1 if w.sum() >= 2 and (~w).sum() >= 10 else np.nan
    out["bp_g"], out["rp_g"] = out["BP"] / out["G"], out["RP"] / out["G"]
    return out


def candidate_lc(sid, file):
    stem = file.replace("data/", "").replace("/", "__").replace(".parquet", "")
    lc = pd.read_parquet(DATA / "ml_scan" / f"{stem}.lc.parquet")
    s = lc[lc.source_id == sid]  # one row per epoch
    return microlens.from_columns({c: s[c].to_numpy(float) for c in s.columns if c != "source_id"})


def known():
    k = pd.read_parquet(gaia.ROOT / "data" / "ml_known.parquet")
    rows = []
    for sid in k.source_id:
        p = gaia.epoch_path(int(sid), "EPOCH_PHOTOMETRY")
        if not p.exists(): continue
        o = lifts(microlens.load_votable(p))
        if o: rows.append(dict(source_id=sid, **o))
    d = pd.DataFrame(rows).merge(k, on="source_id", how="left")
    d.to_parquet(gaia.ROOT / "results" / "ml_xpcolour_known.parquet")
    return d


def main():
    kp = gaia.ROOT / "results" / "ml_xpcolour_known.parquet"
    k = pd.read_parquet(kp) if kp.exists() else known()
    print(f"Gaia's events: {len(k)}; BP/G and RP/G lift ratio quantiles (5, 25, 50, 75, 95%):")
    for c in ("bp_g", "rp_g"): print(" ", c, np.nanquantile(k[c], [.05, .25, .5, .75, .95]).round(2))
    if len(sys.argv) < 3: return
    c = pd.read_csv(sys.argv[1])
    v = pd.read_parquet(DATA / "ml_vet_sofar.parquet")[["source_id", "file"]]
    c = c.merge(v, on="source_id", how="left")
    rows = []
    for r in c.itertuples():
        o = lifts(candidate_lc(r.source_id, r.file))
        if o: rows.append(dict(source_id=r.source_id, **o))
    o = pd.DataFrame(rows); o.to_parquet(sys.argv[2])
    print("candidates:"); print(o.round(2).to_string(index=False))
    for col in ("bp_g", "rp_g"): print(" ", col, np.nanquantile(o[col], [.05, .25, .5, .75, .95]).round(2))


if __name__ == "__main__":
    main()
