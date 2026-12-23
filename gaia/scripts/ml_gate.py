"""Gate: our Paczynski fits must reproduce Gaia's own fits in gaiadr4.vari_microlensing.

  level 0: G only, no blending          (Gaia paczynski0_*)
  level 1: G, BP, RP, blending per band (Gaia paczynski1_*)

Writes results/ml_gate.parquet and prints how well t0 and tE agree."""
import sys, time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np, pandas as pd
from parallax import gaia, microlens

ml = pd.read_parquet(gaia.ROOT / "data" / "ml_known.parquet")
rows, t_start = [], time.time()
for r in ml.itertuples(index=False):  # itertuples keeps source_id as int64
    p = gaia.epoch_path(int(r.source_id), "EPOCH_PHOTOMETRY")
    if not p.exists():
        continue
    lc = microlens.clean(microlens.load_votable(p))
    row = dict(source_id=int(r.source_id), n_g=len(lc["g"][0]))
    for lev, bands, blend in ((0, ("g",), False), (1, microlens.BANDS, True)):
        microlens.BLEND = blend
        f = microlens.fit(lc, bands=bands)
        if not f.get("ok"):
            continue
        row.update({f"t0_{lev}": f["t0"], f"u0_{lev}": f["u0"], f"tE_{lev}": f["tE"], f"chi2dof_{lev}": f["chi2_dof"],
                    f"dchi2_{lev}": f["dchi2"], f"fs_{lev}": f["fs"].get("g"),
                    f"g_t0_{lev}": getattr(r, f"paczynski{lev}_tmax"), f"g_u0_{lev}": abs(getattr(r, f"paczynski{lev}_u0")),
                    f"g_tE_{lev}": getattr(r, f"paczynski{lev}_te")})
    microlens.BLEND = True
    rows.append(row)
d = pd.DataFrame(rows)
d.to_parquet(gaia.ROOT / "results" / "ml_gate.parquet")
print(f"{len(d)} events fitted in {time.time() - t_start:.0f}s")
for lev in (0, 1):
    dt = np.abs(d[f"t0_{lev}"] - d[f"g_t0_{lev}"]) / d[f"g_tE_{lev}"]
    rt = d[f"tE_{lev}"] / d[f"g_tE_{lev}"]
    print(f"level {lev}: |dt0|/tE median {dt.median():.3f}, 90% {dt.quantile(.9):.3f};  tE ratio median {rt.median():.3f}, "
          f"within 20% {np.mean(np.abs(rt - 1) < .2):.2f}, within 50% {np.mean(np.abs(rt - 1) < .5):.2f};  chi2/dof median {d[f'chi2dof_{lev}'].median():.2f}")
