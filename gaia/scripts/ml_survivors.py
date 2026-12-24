"""After vetting: drop Gaia's own events, catalogue-vetoed stars and bumps seen on fewer than
MIN_DAYS visits; write data/ml_survivors.csv for the external checks."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import pandas as pd
from parallax import gaia, mlvet

DATA = gaia.ROOT.parent / "data"
v = pd.read_parquet(DATA / "ml_vet_sofar.parquet")
v["veto"] = mlvet.veto(v)
v.to_parquet(DATA / "ml_vet_sofar.parquet")
s = v[(~v.known) & (~v.veto) & (v.n_days >= mlvet.MIN_DAYS)].copy()
s["t0_mjd"] = s.t0 + 55197.0  # Gaia time is BJD - 2455197.5
cols = ["source_id", "ra", "dec", "l", "b", "phot_g_mean_mag", "bp_rp", "t0", "t0_mjd", "tE", "u0", "fs_g", "dchi2", "n_days", "gsa_name", "alert"]
s[cols].sort_values("dchi2", ascending=False).to_csv(DATA / "ml_survivors.csv", index=False)
print(f"{len(v)} vetted: {(~v.known).sum()} not Gaia's, {v.veto.sum()} vetoed by catalogues, {len(s)} survivors")
