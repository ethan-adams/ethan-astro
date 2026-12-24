"""Shortlist figure: Gaia G, ZTF and ASAS-SN on one time axis for each candidate, with the
physically blended (fs = 1) point-lens model from ml_physical.py. Each survey is shown as the
change from its own baseline (median outside the event), binned per night for ZTF and ASAS-SN.
Usage: ml_shortlist_fig.py ids_comma_separated out.png"""
import sys
from pathlib import Path
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent)); sys.path.insert(0, str(HERE))
import numpy as np, pandas as pd, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from parallax import gaia, microlens
import ext_ztf, ext_asassn

DATA = gaia.ROOT.parent / "data"
ids = [int(x) for x in sys.argv[1].split(",")]
s = pd.read_csv(DATA / "ml_survivors.csv").set_index("source_id")
ph = pd.read_parquet(DATA / "ext" / "physical_survivors.parquet").set_index("source_id")
cm = pd.read_parquet(DATA / "ext" / "combined_survivors.parquet").set_index("source_id")
v = pd.read_parquet(DATA / "ml_vet_sofar.parquet").set_index("source_id")


def nightly(t, m):
    d = pd.DataFrame({"n": np.floor(t), "t": t, "m": m}).groupby("n").median()
    return d.t.to_numpy(), d.m.to_numpy()


fig, axs = plt.subplots(len(ids), 1, figsize=(12, 2.3 * len(ids)), sharex=True)
for ax, sid in zip(np.atleast_1d(axs), ids):
    r, p = s.loc[sid], ph.loc[sid]
    half = max(2 * p.tE_phys, 30)
    out = lambda t: np.abs(t - r.t0_mjd) > half
    # Gaia
    stem = v.loc[sid, "file"].replace("data/", "").replace("/", "__").replace(".parquet", "")
    lc = pd.read_parquet(DATA / "ml_scan" / f"{stem}.lc.parquet"); lc = lc[lc.source_id == sid]
    t, f = lc.g_obs_time.to_numpy(float) + 55197.0, lc.g_flux.to_numpy(float)
    ok = np.isfinite(t) & (f > 0); t, m = t[ok], -2.5 * np.log10(f[ok])
    ax.plot(t, m - np.median(m[out(t)]), "o", ms=3.5, color="k", label="Gaia G", zorder=5)
    # ZTF
    z = ext_ztf.load(sid, r.ra, r.dec)
    if z is not None and len(z):
        for band, col in (("zg", "#2a9d8f"), ("zr", "#e76f51")):
            d = z[z.filtercode == band]
            if len(d) < 10 or np.median(d.mag) < 12.5: continue
            tt, mm = nightly(d.mjd.to_numpy(), d.mag.to_numpy())
            ax.plot(tt, mm - np.median(mm[out(tt)]), ".", ms=2.5, color=col, alpha=.8, label=f"ZTF {band[1]}")
    # ASAS-SN
    pth = DATA / "ext" / "asassn" / str(sid) / "lc.csv"
    if pth.exists():
        try:
            a = ext_asassn.read_lc(pth); a = a[(a.quality == 0) & (a.flux > 0)]
            for band, col in (("g", "#7b6cd9"), ("V", "#b9a6f2")):
                d = a[a.band == band]
                if len(d) < 10: continue
                tt, mm = nightly(d.mjd.to_numpy(), -2.5 * np.log10(d.flux.to_numpy()))
                ax.plot(tt, mm - np.median(mm[out(tt)]), ".", ms=2, color=col, alpha=.5, label=f"ASAS-SN {band}")
        except Exception:
            pass
    tt = np.linspace(56700, 60700, 4000)
    ax.plot(tt, -2.5 * np.log10(microlens.magnification(np.hypot(p.u0_phys, (tt - r.t0_mjd) / p.tE_phys))),
            color="#e0218a", lw=1.5, label="lens model")
    ax.axvspan(56860, 58850, color="0.93", zorder=0)
    lo = min(-0.5, -2.5 * np.log10(microlens.magnification(max(p.u0_phys, 0.05))) * 1.4)
    ax.set_ylim(0.25, lo)
    ax.set_ylabel("brighter  Δmag", fontsize=8)
    c = cm.loc[sid]
    ax.set_title(f"Gaia DR4 {sid}   G={r.phot_g_mean_mag:.1f}   ZTF: {c.ztf}   ASAS-SN: {c.asassn}   catalogues: {c.catalog}",
                 fontsize=9, loc="left")
    ax.legend(fontsize=6.5, ncol=7, loc="upper right", frameon=False)
np.atleast_1d(axs)[-1].set_xlabel("MJD (grey band = Gaia DR4 years, 2014 to 2020)")
fig.tight_layout(); fig.savefig(sys.argv[2], dpi=90)
