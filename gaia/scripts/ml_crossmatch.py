"""Positions for candidates (from gaia_source) and a cross-match against Gaia Science Alerts
(data/ext/gsa_alerts.csv, http://gsaweb.ast.cam.ac.uk/alerts/alerts.csv) within 2 arcsec."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np, pandas as pd
from parallax import gaia

DATA = gaia.ROOT.parent / "data"
c = pd.read_parquet(sys.argv[1]); out = sys.argv[2]
ids = c.source_id.astype(np.int64).unique().tolist()
pos = pd.concat([gaia.query("SELECT source_id, ra, dec, phot_g_mean_mag, bp_rp, l, b FROM gaiadr4.gaia_source "
                            f"WHERE source_id IN ({','.join(map(str, ids[i:i + 300]))})") for i in range(0, len(ids), 300)])
pos.columns = [x.lower() for x in pos.columns]
c = c.drop(columns=[x for x in ("ra", "dec", "l", "b", "phot_g_mean_mag", "bp_rp") if x in c]).merge(pos, on="source_id", how="left")
g = pd.read_csv(DATA / "ext" / "gsa_alerts.csv", skipinitialspace=True)
g.columns = [x.strip("#").strip() for x in g.columns]
gr, gd = np.radians(g.RaDeg.to_numpy()), np.radians(g.DecDeg.to_numpy())
names, cls, com, sep = [], [], [], []
for r in c.itertuples(index=False):
    ra, de = np.radians(r.ra), np.radians(r.dec)
    s = np.degrees(np.arccos(np.clip(np.sin(de) * np.sin(gd) + np.cos(de) * np.cos(gd) * np.cos(gr - ra), -1, 1))) * 3600
    i = int(np.argmin(s))
    hit = s[i] < 2.0
    names.append(g.Name[i] if hit else None); cls.append(g.Class[i] if hit else None)
    com.append(g.Comment[i] if hit else None); sep.append(s[i])
c["gsa_name"], c["gsa_class"], c["gsa_comment"], c["gsa_sep"] = names, cls, com, sep
c.to_parquet(out)
m = c[c.gsa_name.notna()]
print(f"{len(c)} candidates, {len(m)} match an alert")
print(m[["source_id", "known", "tE", "t0", "gsa_name", "gsa_class", "gsa_comment"]].to_string(max_colwidth=50))
