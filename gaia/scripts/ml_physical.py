"""Physical-blending test. A lens can only add light (source fraction fs <= 1). Many candidates fit
best with fs >> 1, a shape no lens makes. Refit G with fs fixed at 1 (no blend light, the most
generous physical case) and record how much worse the fit gets: dchi2_phys = chi2(fs=1) - chi2(free).
Calibrated on Gaia's own events (tune half), whose light curves come from DataLink.
Usage: ml_physical.py candidates.parquet out.parquet"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np, pandas as pd
from parallax import gaia, microlens, mlsearch

DATA = gaia.ROOT.parent / "data"
GRID = dict(tE_grid=np.geomspace(2, 1500, 25), u0_grid=np.array([0.01, 0.05, 0.1, 0.2, 0.4, 0.7, 1.0, 1.5, 2.2, 3.0]))


def test(lc, t0):
    out = {}
    for name, blend in (("free", True), ("phys", False)):
        microlens.BLEND = blend
        f = microlens.fit(lc, bands=("g",), t0_grid=t0 + np.array([-60, -20, -5, 0, 5, 20, 60.0]), **GRID)
        out[name] = f.get("chi2", np.nan) if f.get("ok") else np.nan
        out[f"tE_{name}"], out[f"u0_{name}"] = f.get("tE", np.nan), f.get("u0", np.nan)
    microlens.BLEND = True
    n = len(lc["g"][0])
    return dict(dchi2_phys=out["phys"] - out["free"], dchi2_phys_per_pt=(out["phys"] - out["free"]) / max(n, 1),
                tE_phys=out["tE_phys"], u0_phys=out["u0_phys"])


if __name__ == "__main__":
    c = pd.read_parquet(sys.argv[1])
    v = pd.read_parquet(DATA / "ml_vet_sofar.parquet")[["source_id", "file"]]
    c = c.merge(v, on="source_id", how="left")
    rows = []
    for file, grp in c.groupby("file"):
        lcs = pd.read_parquet(DATA / "ml_scan" / (file.replace("data/", "").replace("/", "__").replace(".parquet", "") + ".lc.parquet"))
        for r in grp.itertuples(index=False):
            s = lcs[lcs.source_id == r.source_id]
            lc = microlens.clean(microlens.from_columns({k: s[k].to_numpy(float) for k in s.columns if k != "source_id"}))
            rows.append(dict(source_id=r.source_id, **test(lc, r.t0)))
    res = pd.DataFrame(rows)
    # calibration: Gaia's tune-half events that pass the search's final cut
    d = pd.read_parquet(gaia.ROOT / "results" / "ml_completeness.parquet")
    k = d[(d.half == "tune") & d.passed_cheap & mlsearch.final(d.fillna({"tE": -1})).to_numpy()]
    cal = []
    for r in k.itertuples(index=False):
        lc = microlens.clean(microlens.load_votable(gaia.epoch_path(int(r.source_id), "EPOCH_PHOTOMETRY")))
        cal.append(dict(source_id=r.source_id, **test(lc, r.t0)))
    cal = pd.DataFrame(cal); cal.to_parquet(gaia.ROOT / "results" / "ml_physical_known.parquet")
    q = cal.dchi2_phys.quantile([.5, .9, .95, .99])
    print("Gaia events, chi2 cost of physical blending: median %.1f, 90%% %.1f, 95%% %.1f, 99%% %.1f" % tuple(q))
    res["phys_ok"] = res.dchi2_phys <= q[.95]
    res.to_parquet(sys.argv[2])
    print(c[["source_id", "u0", "fs_g", "tE"]].merge(res, on="source_id").round(2).to_string())
