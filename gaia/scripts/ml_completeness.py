"""Run the full search pipeline (first pass, cheap cut, fit, final cut) on the light curves of
Gaia's own DR4 events (from DataLink), split into the tune and test halves. The test half was
never used to set any cut, so its pass rate is the honest completeness relative to Gaia's list."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np, pandas as pd
from parallax import gaia, mlsearch, microlens
from ml_scan import fit_one

fk = pd.read_parquet(gaia.ROOT / "results" / "ml_known_features.parquet")
rows = []
for r in fk.itertuples(index=False):
    passed1 = bool(mlsearch.select(pd.DataFrame([r._asdict()])).iloc[0])
    passed2 = passed1 and bool(mlsearch.cheap(pd.DataFrame([r._asdict()])).iloc[0])
    fit = {}
    if passed2:
        tb = microlens.load_votable(gaia.epoch_path(int(r.source_id), "EPOCH_PHOTOMETRY"))
        sub = pd.DataFrame({f"{b}_{k}": v for b in microlens.BANDS for k, v in zip(("obs_time", "flux", "flux_error"), tb[b])}
                           if False else {})
        cols = {}
        for b in microlens.BANDS:
            t, f, e = tb[b]
            cols.update({f"{b}_obs_time": t, f"{b}_flux": f, f"{b}_flux_error": e})
        n = max(len(v) for v in cols.values())
        sub = pd.DataFrame({k: np.pad(v, (0, n - len(v)), constant_values=np.nan) for k, v in cols.items()})
        fit = fit_one(sub, r)
    rows.append(dict(r._asdict(), passed_first=passed1, passed_cheap=passed2, **fit))
d = pd.DataFrame(rows)
d["passed_final"] = d.passed_cheap & mlsearch.final(d.fillna({"tE": np.nan})).fillna(False).to_numpy() if "tE" in d else False
d.to_parquet(gaia.ROOT / "results" / "ml_completeness.parquet")
for h in ("tune", "test"):
    x = d[d.half == h]
    print(f"{h}: {len(x)} events; first pass {x.passed_first.mean():.2f}, cheap cut {x.passed_cheap.mean():.2f}, final {x.passed_final.mean():.2f}")
