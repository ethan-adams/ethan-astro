"""Collect the scan's fitted candidates from every finished file and apply the final cut.
Writes data/ml_final_sofar.parquet (with a 'known' flag for Gaia's own DR4 events)."""
import sys, glob
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np, pandas as pd
from parallax import gaia, mlsearch

DATA = gaia.ROOT.parent / "data"
fs = sorted(glob.glob(str(DATA / "ml_scan" / "*.cand.parquet")))
c = pd.concat([pd.read_parquet(f) for f in fs], ignore_index=True)
c = c.dropna(subset=["tE"]).reset_index(drop=True)
f = c[np.asarray(mlsearch.final(c))].copy()
f["known"] = f.source_id.isin(set(pd.read_parquet(gaia.ROOT / "data" / "ml_known.parquet").source_id))
f.to_parquet(DATA / "ml_final_sofar.parquet")
print(f"{len(fs)} files, {len(c)} fitted, {len(f)} pass the final cut ({f.known.sum()} are Gaia's own events)")
