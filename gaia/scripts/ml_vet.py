"""Compute vetting features (mlvet) for (a) Gaia's tune-half events that pass the search's final cut,
using their DataLink light curves, and (b) candidates from the scan so far. Prints how each vetting
cut trades Gaia's events kept against unknown candidates kept."""
import sys, glob
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np, pandas as pd
from parallax import gaia, microlens, mlsearch, mlvet

ROOT = gaia.ROOT; DATA = ROOT.parent / "data"
d = pd.read_parquet(ROOT / "results" / "ml_completeness.parquet")
k = d[d.passed_cheap & mlsearch.final(d.fillna({"tE": -1})).to_numpy()].copy()
rows = []
for r in k.itertuples(index=False):
    lc = microlens.clean(microlens.load_votable(gaia.epoch_path(int(r.source_id), "EPOCH_PHOTOMETRY")))
    rows.append(dict(source_id=r.source_id, half=r.half, **mlvet.features(lc, r.t0, r.u0, r.tE)))
kv = pd.DataFrame(rows)

u = pd.read_parquet(sys.argv[1]) if len(sys.argv) > 1 else pd.read_parquet(DATA / "ml_final_sofar.parquet")
rows = []
for file, grp in u.groupby("file"):
    stem = file.replace("data/", "").replace("/", "__").replace(".parquet", "")
    lcs = pd.read_parquet(DATA / "ml_scan" / f"{stem}.lc.parquet")
    for r in grp.itertuples(index=False):
        s = lcs[lcs.source_id == r.source_id]
        lc = microlens.clean(microlens.from_columns({c: s[c].to_numpy(float) for c in s.columns if c != "source_id"}))
        rows.append(dict(source_id=r.source_id, **mlvet.features(lc, r.t0, r.u0, r.tE)))
uv = u.merge(pd.DataFrame(rows), on="source_id")
kv.to_parquet(ROOT / "results" / "ml_vet_known.parquet"); uv.to_parquet(DATA / "ml_vet_sofar.parquet")
print(kv.groupby("half")[["n_bump", "top1", "top2", "skew"]].median().round(2).to_string())
print(uv.groupby("known")[["n_bump", "top1", "top2", "skew"]].median().round(2).to_string())
t = kv[kv.half == "tune"]; un = uv[~uv.known]
for nb in (3, 4, 5, 6):
    for t2 in (1.0, 0.8, 0.6):
        for sk in (np.inf, 3, 2):
            mk = lambda z: (z.n_bump >= nb) & (z.top2 <= t2) & (z["skew"].abs().fillna(0) <= sk)
            print(f"n_bump>={nb} top2<={t2} |skew|<={sk}: tune events kept {mk(t).mean():.2f}, unknown left {mk(un).sum()}")
