"""Control test against shared calibration problems: for each candidate, take ordinary stars from the
same bulk file that are close on the sky (nearby source_id = same HEALPix region) and of similar
brightness, and measure their median brightening inside the candidate's event window. A real event
is the candidate's alone; a calibration problem would lift the neighbours too.
Usage: ml_control.py candidates.csv out.parquet"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np, pandas as pd, pyarrow.parquet as pq, requests
from parallax import gaia

DATA = gaia.ROOT.parent / "data"; TMP = DATA / "gaia_ep_ctrl"; TMP.mkdir(exist_ok=True)
BASE = "https://cdn.gea.esac.esa.int/Gaia/gdr4/Photometry/EpochPhotometry/"
c = pd.read_csv(sys.argv[1])
idx = pd.read_parquet(gaia.ROOT / "data" / "ep_index.parquet")
v = pd.read_parquet(DATA / "ml_vet_sofar.parquet")[["source_id", "file"]]
c = c.merge(v, on="source_id", how="left")
rows = []
for file, grp in c.groupby("file"):
    tmp = TMP / Path(file).name
    if not tmp.exists():
        with requests.get(BASE + file, stream=True, timeout=120) as r:
            r.raise_for_status()
            with open(tmp, "wb") as fh:
                for ch in r.iter_content(1 << 22): fh.write(ch)
    tb = pq.read_table(tmp, columns=["source_id", "g_obs_time", "g_flux"]).to_pandas().dropna()
    tb = tb[tb.g_flux > 0]
    g = {k: (d.g_obs_time.to_numpy(float), d.g_flux.to_numpy(float)) for k, d in tb.groupby("source_id")}
    sids = np.array(sorted(g))
    for r in grp.itertuples(index=False):
        mt, mf = g[r.source_id]
        fm = np.median(mf)
        # event epochs = the dates where the candidate itself is lifted (> 3 robust sigma), +-1.5 d;
        # the fitted t0 can sit in a data gap, so a window around t0 can be empty
        mad = 1.4826 * np.median(np.abs(mf - fm))
        up = mt[mf > fm + 3 * mad]
        if len(up) == 0: up = mt[np.abs(mt - r.t0) < max(r.tE, 10)]
        inwin = lambda t: np.min(np.abs(t[:, None] - up[None, :]), axis=1) < 1.5 if len(up) else np.zeros(len(t), bool)
        lift = lambda t, f: np.median(f[inwin(t)]) / np.median(f[~inwin(t)]) - 1
        near = sids[np.argsort(np.abs(sids - np.int64(r.source_id)))[1:600]]
        lifts = []
        for s_ in near:
            t, f = g[s_]
            w = inwin(t)
            if len(f) < 30 or not (0.5 < np.median(f) / fm < 2) or w.sum() < 3 or (~w).sum() < 10: continue
            lifts.append(lift(t, f))
        own = lift(mt, mf); lifts = np.array(lifts)
        rows.append(dict(source_id=r.source_id, t0_mjd=r.t0_mjd, own_lift=own, n_ctrl=len(lifts),
                         ctrl_median=np.median(lifts) if len(lifts) else np.nan,
                         ctrl_p90=np.quantile(lifts, .9) if len(lifts) else np.nan,
                         frac_ctrl_ge_half=(lifts >= own / 2).mean() if len(lifts) else np.nan))
    tmp.unlink()
out = pd.DataFrame(rows); out.to_parquet(sys.argv[2])
print(out.round(3).to_string())
