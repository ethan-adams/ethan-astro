"""Combine the external checks (ZTF, ASAS-SN, catalogues) into one table and a ranked shortlist.
Rule: drop any candidate that a catalogue calls an impostor or that any survey contradicts; rank the
rest by how many surveys confirm the bump, then by the Gaia signal."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import pandas as pd
from parallax import gaia

E = gaia.ROOT.parent / "data" / "ext"
s = pd.read_csv(gaia.ROOT.parent / "data" / "ml_survivors.csv")
z = pd.read_parquet(E / "ztf_survivors.parquet")[["source_id", "verdict"]].rename(columns={"verdict": "ztf"})
a = pd.read_parquet(E / "asassn_survivors.parquet")[["source_id", "verdict"]].rename(columns={"verdict": "asassn"})
c = pd.read_parquet(E / "catalogs_survivors.parquet")[["source_id", "label", "reason"]].rename(columns={"label": "catalog"})
m = s.merge(z, on="source_id", how="left").merge(a, on="source_id", how="left").merge(c, on="source_id", how="left")
m["n_confirm"] = (m[["ztf", "asassn"]] == "confirms").sum(axis=1)
m["n_contra"] = (m[["ztf", "asassn"]] == "contradicts").sum(axis=1)
m["out"] = (m.catalog == "impostor") | (m.n_contra > 0)
m.to_parquet(E / "combined_survivors.parquet")
k = m[~m.out].sort_values(["n_confirm", "dchi2"], ascending=False)
print(f"{len(m)} survivors: {m.out.sum()} ruled out, {len(k)} left, {(k.n_confirm > 0).sum()} confirmed by another survey")
print(k[["source_id", "phot_g_mean_mag", "t0_mjd", "tE", "u0", "fs_g", "ztf", "asassn", "catalog", "reason"]].round(2).to_string(max_colwidth=40))
