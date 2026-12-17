"""Injection-recovery: how big must an orbit be for our search to find it in real DR4 data?

Pre-registered in docs/methods/epoch-astrometry.md. Summary:
  * 40 single-star-looking sources (results/null_sample.csv), mode 'nss+agis', transit-binned.
  * Statistic D = 2 (lnL_orbit - lnL_single), each with its own REML jitter, blind search 10-4000 d.
  * Threshold D* = 99th percentile of D over the real uninjected data plus 10 wild-bootstrap
    null realizations per source (5-param model + residuals x random signs).
  * Inject on the real data (real noise kept): 12 periods (20-3000 d, log) x 10 amplitudes
    a0/sigma_AL (0.3-10, log), e ~ U(0, 0.5), isotropic orientation, uniform T.
    sigma_AL = sqrt(median(sigma_transit^2) + s0^2), s0 = the source's 5-parameter jitter.

Outputs: results/injection_{null,recovery}.csv, results/injection_summary.json,
         figures/injection_efficiency.png, figures/injection_null_threshold.png
"""
from __future__ import annotations

import json
import os
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from parallax import astrometry as am
from parallax.plots import BLUE, INK, INK2, ORANGE, SEQ_CMAP, save

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"
MODE = "nss+agis"
N_BOOT = 10
PERIODS = np.geomspace(20, 3000, 12)
AMPS = np.geomspace(0.3, 10, 10)
FAP = 0.01
# Search settings: identical for null and injected data.
SEARCH = dict(pmin=10, pmax=4000, eccs=(0.0, 0.3, 0.6), nphase=6, oversample=3, n_candidates=3, passes=2)


def search(ep: am.Epochs):
    f = am.fit_orbit(ep, **SEARCH)
    return f.dlnl2, f.params["P"], f.params["a0"]


def run_source(args):
    i, sid = args
    rng = np.random.default_rng(1000 + i)
    ep, _ = am.load_epochs(int(sid), MODE)
    single = am.fit_single(ep)
    w5 = ep.w - single.resid
    sig_al = float(np.sqrt(np.median(ep.sigma**2) + single.jitter**2))
    null = []
    D, P, a = search(ep)
    null.append({"source_id": sid, "kind": "real", "D": D, "P": P, "a0": a})
    for b in range(N_BOOT):
        wb = w5 + single.resid * rng.choice([-1.0, 1.0], len(ep))
        D, P, a = search(ep.with_w(wb))
        null.append({"source_id": sid, "kind": f"boot{b}", "D": D, "P": P, "a0": a})
    inj = []
    for P_in in PERIODS:
        for amp in AMPS:
            orb = {"P": float(P_in), "e": float(rng.uniform(0, 0.5)), "T": float(rng.uniform(-P_in / 2, P_in / 2)),
                   "a0": float(amp * sig_al), "inc": float(np.degrees(np.arccos(rng.uniform(-1, 1)))),
                   "omega": float(rng.uniform(0, 360)), "Omega": float(rng.uniform(0, 180))}
            w_orb = am.model_w(ep, {}, orb)
            D, P, a = search(ep.with_w(ep.w + w_orb))
            inj.append({"source_id": sid, "span_days": float(np.ptp(ep.t_days)), "P_in": P_in, "amp": amp, "a0_in": orb["a0"], "e_in": orb["e"],
                        "D": D, "P_rec": P, "a0_rec": a, "sigma_al": sig_al, "n_transits": len(ep)})
    return null, inj, {"source_id": sid, "sigma_al": sig_al, "jitter5": single.jitter, "n_transits": len(ep)}


def efficiency(inj: pd.DataFrame, thr: float):
    det = inj.D > thr
    good = det & (np.abs(inj.P_rec / inj.P_in - 1) < 0.05)
    # Round the grid keys so values reloaded from CSV match the in-memory grid exactly.
    g = inj.assign(det=det, good=good, pk=inj.P_in.round(6), ak=inj.amp.round(6)).groupby(["pk", "ak"])
    e_det = g.det.mean().unstack().loc[PERIODS.round(6), AMPS.round(6)].to_numpy()
    e_good = g.good.mean().unstack().loc[PERIODS.round(6), AMPS.round(6)].to_numpy()
    return e_det, e_good


def amp50(eff: np.ndarray) -> list:
    """a0/sigma_AL where efficiency first crosses 0.5 at each period (log interpolation)."""
    out = []
    for row in eff:
        k = np.where(row >= 0.5)[0]
        if len(k) == 0:
            out.append(None)
        elif k[0] == 0:
            out.append(float(AMPS[0]))
        else:
            j = k[0]
            x0, x1, y0, y1 = np.log(AMPS[j - 1]), np.log(AMPS[j]), row[j - 1], row[j]
            out.append(float(np.exp(x0 + (0.5 - y0) * (x1 - x0) / (y1 - y0))))
    return out


def plot_maps(e_det, e_good, thr, n_src, span_days):
    fig, axs = plt.subplots(1, 2, figsize=(13, 5), sharey=True)
    for ax, eff, title in [(axs[0], e_det, "Detected (D above the 1% false-alarm threshold)"),
                           (axs[1], e_good, "Detected and period recovered within 5%")]:
        m = ax.pcolormesh(PERIODS, AMPS, eff.T, cmap=SEQ_CMAP, vmin=0, vmax=1, shading="nearest")
        cs = ax.contour(PERIODS, AMPS, eff.T, levels=[0.5, 0.9], colors=[ORANGE, INK], linewidths=[2, 1.2])
        ax.clabel(cs, fmt={0.5: "50%", 0.9: "90%"}, fontsize=9)
        ax.set_xscale("log"); ax.set_yscale("log")
        ax.set_xlabel("injected period (days)")
        ax.set_title(title, fontsize=10)
        ax.grid(False)
        ax.axvline(span_days, color=INK2, lw=1, ls=":")
        ax.text(span_days * 0.97, AMPS[0] * 1.05, f"data span ({span_days / 365.25:.1f} yr)", rotation=90, ha="right", va="bottom", fontsize=8, color=INK2)
    axs[0].set_ylabel("injected a₀ / σ_AL (orbit size over per-transit noise)")
    cb = fig.colorbar(m, ax=axs, shrink=0.85, pad=0.02)
    cb.set_label("fraction of injections recovered")
    fig.suptitle(f"How big must an orbit be to find it? Injections into {n_src} real DR4 single stars",
                 fontsize=12, fontweight="bold", x=0.01, ha="left", y=1.02)
    return save(fig, "injection_efficiency.png")


def plot_null(null: pd.DataFrame, inj: pd.DataFrame, thr: float):
    fig, ax = plt.subplots(figsize=(10, 4.4))
    top = max(80.0, thr * 2)
    bins = np.linspace(0, top, 51)
    boot = null[null.kind != "real"]
    real = null[null.kind == "real"]
    ax.hist(boot.D.clip(upper=top - 1e-6), bins=bins, color=BLUE, edgecolor="white",
            label=f"no orbit: shuffled-noise copies ({len(boot)})")
    big = inj[inj.amp >= AMPS[5]]
    ax.hist(big.D.clip(upper=top - 1e-6), bins=bins, histtype="step", color=ORANGE, lw=1.5,
            label=f"injected orbits, a₀/σ_AL ≥ {AMPS[5]:.1f} ({len(big)})")
    ax.set_yscale("log")
    ax.set_ylim(0.5, None)
    # The 40 real, uninjected stars: one tick each, so exceedances are visible.
    for d in real.D.clip(upper=top - 0.5):
        ax.plot([d, d], [0.5, 0.85], color=INK, lw=1.2)
    n_over = int((real.D > thr).sum())
    ax.plot([], [], color=INK, lw=1.2, label=f"no orbit: the {len(real)} real stars as observed ({n_over} above the bar)")
    ax.axvline(thr, color=INK, lw=1.5, ls="--")
    ax.text(thr + 0.8, ax.get_ylim()[1] * 0.5, f"threshold D* = {thr:.1f}\n(1% of shuffled copies above)", va="top", fontsize=9)
    ax.set_xlabel("D = 2 Δln L (orbit vs single star); the last bin holds everything larger")
    ax.set_ylabel("count (log scale)")
    ax.set_title("Setting the bar: how big D gets by chance when there is no orbit")
    ax.legend(fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.18), ncols=1)
    return save(fig, "injection_null_threshold.png")


def summarize(null, inj, meta, n_src):
    thr = float(np.quantile(null.D, 1 - FAP))
    e_det, e_good = efficiency(inj, thr)
    summary = {
        "n_sources": n_src, "n_null": len(null), "n_injections": len(inj), "threshold_D": thr,
        "null_real_D_median": float(null[null.kind == "real"].D.median()),
        "null_real_frac_above_threshold": float((null[null.kind == "real"].D > thr).mean()),
        "null_boot_frac_above_threshold": float((null[null.kind != "real"].D > thr).mean()),
        "sigma_al_median_mas": float(meta.sigma_al.median()),
        "span_days_median": float(inj.groupby("source_id").span_days.first().median()) if "span_days" in inj else None,
        "periods": PERIODS.tolist(), "amps": AMPS.tolist(),
        "amp50_detect": amp50(e_det), "amp50_detect_and_period": amp50(e_good),
        "eff_detect": e_det.round(3).tolist(), "eff_detect_and_period": e_good.round(3).tolist(),
    }
    (RES / "injection_summary.json").write_text(json.dumps(summary, indent=1))
    plot_maps(e_det, e_good, thr, n_src, summary["span_days_median"] or 1741.0)
    plot_null(null, inj, thr)
    print(json.dumps({k: v for k, v in summary.items() if not k.startswith("eff")}, indent=1))


if __name__ == "__main__":
    import sys

    if "--plot-only" in sys.argv:  # redraw from saved CSVs, no refitting
        null = pd.read_csv(RES / "injection_null.csv")
        inj = pd.read_csv(RES / "injection_recovery.csv")
        meta = inj.groupby("source_id").sigma_al.first().reset_index()
        summarize(null, inj, meta, inj.source_id.nunique())
        sys.exit()
    sample = pd.read_csv(RES / "null_sample.csv")
    from parallax import gaia
    sids = [int(s) for s in sample.source_id if gaia.epoch_path(int(s)).exists()]
    print(f"{len(sids)} of {len(sample)} null sources have epoch data")
    jobs = list(enumerate(sids))
    nproc = max(1, (os.cpu_count() or 2) - 2)
    with Pool(nproc) as pool:
        out = pool.map(run_source, jobs)
    null = pd.DataFrame([r for o in out for r in o[0]])
    inj = pd.DataFrame([r for o in out for r in o[1]])
    meta = pd.DataFrame([o[2] for o in out])
    null.to_csv(RES / "injection_null.csv", index=False)
    inj.to_csv(RES / "injection_recovery.csv", index=False)
    summarize(null, inj, meta, len(sids))
