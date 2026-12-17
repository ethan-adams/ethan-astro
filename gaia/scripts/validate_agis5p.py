"""Baseline check: does our 5-parameter model reproduce Gaia's own single-star (AGIS) solution?

For each null-sample source (single-star-looking, AGIS 5-parameter): per-CCD data with
used_by_agis_al, weights sigma^2 = centroid_pos_error_al^2 + agis_source_excess_noise^2
(the DR4 recipe for reproducing AGIS, Sect. 4.5.1), no extra jitter. Compare with
gaiadr4.all_source_astrometry. Pull = (ours - Gaia) / sigma_Gaia.

Outputs: results/agis5p_reproduction.csv, figures/agis5p_reproduction.png
"""
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from parallax import astrometry as am
from parallax import gaia
from parallax.plots import BLUE, INK2, save

ROOT = Path(__file__).resolve().parents[1]

if __name__ == "__main__":
    sample = pd.read_csv(ROOT / "results" / "null_sample.csv")
    sids = [int(s) for s in sample.source_id if gaia.epoch_path(int(s)).exists()]
    ref = gaia.query(
        "SELECT source_id, ra, dec, parallax, parallax_error, pmra, pmra_error, pmdec, pmdec_error, ra_error, dec_error "
        f"FROM gaiadr4.all_source_astrometry WHERE source_id IN ({','.join(map(str, sorted(sids)))})"
    ).rename(columns={"SOURCE_ID": "source_id"}).set_index("source_id")
    rows = []
    for sid in sids:
        df, meta = am.load_ccd_table(sid)
        sel = am.select(df, "agis")
        exn = float(np.nanmedian(df.agis_source_excess_noise))
        ep = am.to_epochs(sel, meta, extra_noise=exn)
        f = am.fit_single(ep, jitter=None)
        r = ref.loc[sid]
        dra_g = (r.ra - meta["ra0"]) * np.cos(np.radians(meta["dec0"])) * 3.6e6
        ddec_g = (r.dec - meta["dec0"]) * 3.6e6
        out = {"source_id": sid, "n_ccd": len(ep), "excess_noise": exn, "uwe": f.uwe}
        for k, g, gv in [("parallax", "parallax", r.parallax), ("pmra", "pmra", r.pmra), ("pmdec", "pmdec", r.pmdec),
                         ("dra", "ra", dra_g), ("ddec", "dec", ddec_g)]:
            out[f"{k}_ours"], out[f"{k}_gaia"] = f.params[k], gv
            out[f"{k}_pull"] = (f.params[k] - gv) / r[f"{g}_error"]
            out[f"{k}_errratio"] = f.errors[k] / r[f"{g}_error"]
        rows.append(out)
    d = pd.DataFrame(rows)
    d.to_csv(ROOT / "results" / "agis5p_reproduction.csv", index=False)
    print(d[["source_id", "n_ccd", "uwe", "parallax_ours", "parallax_gaia", "parallax_pull", "pmra_pull", "pmdec_pull", "dra_pull", "ddec_pull", "parallax_errratio"]].round(3).to_string())
    for k in ["parallax", "pmra", "pmdec", "dra", "ddec"]:
        print(f"{k:9s} median|pull| {np.median(np.abs(d[k + '_pull'])):.3f}  max|pull| {np.max(np.abs(d[k + '_pull'])):.3f}  median err ratio {np.median(d[k + '_errratio']):.3f}")

    fig, axs = plt.subplots(1, 3, figsize=(12, 3.6), sharey=True)
    for ax, k, lab in zip(axs, ["parallax", "pmra", "pmdec"], ["parallax ϖ", "proper motion μα*", "proper motion μδ"]):
        x = d[k + "_pull"]
        lim = max(0.5, float(np.ceil(np.max(np.abs(x)) * 10) / 10))
        ax.hist(x, bins=np.linspace(-lim, lim, 21), color=BLUE, edgecolor="white")
        ax.axvline(0, color=INK2, lw=0.8)
        ax.set_title(lab)
        ax.set_xlabel("(ours − Gaia) / σ_Gaia")
        ax.text(0.03, 0.97, f"median |pull| = {np.median(np.abs(x)):.3f}", transform=ax.transAxes, va="top", fontsize=9,
                bbox=dict(facecolor="white", edgecolor="none", pad=1.5))
    axs[0].set_ylabel("number of stars")
    axs[0].set_ylim(0, axs[0].get_ylim()[1] * 1.3)
    fig.suptitle(f"Baseline: our single-star fit reproduces Gaia's published astrometry ({len(d)} stars)",
                 fontsize=12, fontweight="bold", x=0.01, ha="left", y=1.04)
    save(fig, "agis5p_reproduction.png")
