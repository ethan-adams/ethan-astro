"""THE GATE: fit DR4 epoch astrometry blind and compare with Gaia's published orbits.

Pre-registered in docs/methods/epoch-astrometry.md (committed before this script was run).
Primary mode 'nss+agis'; modes 'nss' and 'agis' are reported as secondary.

Outputs:
  results/gate_<mode>.csv          per-source comparison
  results/gate_summary.json        criteria and pass/fail
  figures/gate_pulls.png           pull histograms (primary mode)
  figures/gate_ours_vs_gaia.png    ours vs Gaia for P and a0
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from parallax import astrometry as am
from parallax.plots import BLUE, INK, INK2, ORANGE, save

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"
MODES = ["nss+agis", "nss", "agis"]
PRIMARY = "nss+agis"
COMPARE = [("P", "period"), ("e", "eccentricity"), ("a0", "semi_major_axis"), ("parallax", "parallax"), ("T", "t_periastron")]


def fit_one(row: pd.Series, mode: str) -> dict:
    ep, tab = am.load_epochs(int(row.source_id), mode)
    rv = row.rv_used_in_astrometry
    mu_r = am.radial_proper_motion(rv, row.parallax) if (row.parallax > 5 and np.isfinite(rv)) else 0.0
    f = am.fit_orbit(ep, pmin=10, pmax=4000, mu_r=mu_r)
    out = {"source_id": int(row.source_id), "label": row.label, "group": row.group, "mode": mode,
           "n_transits": len(ep), "tuwe": ep.meta.get("tuwe"), "jitter": f.jitter,
           "gaia_jitter": row.astrometric_jitter, "dlnl2": f.dlnl2, "gaia_significance": row.significance,
           "mu_r": mu_r}
    for k, g in COMPARE:
        ours, sig_o = f.params[k], f.errors[k]
        theirs, sig_g = row[g], row[g + "_error"]
        diff = ours - theirs
        if k == "T":  # periastron time is defined modulo P
            P = row.period
            diff = (diff + P / 2) % P - P / 2
        out.update({f"{k}_ours": ours, f"{k}_err_ours": sig_o, f"{k}_gaia": theirs, f"{k}_err_gaia": sig_g,
                    f"{k}_pull": diff / sig_g, f"{k}_errratio": sig_o / sig_g})
    out["alt_periods"] = ";".join(f"{c[0]:.1f}" for c in f.candidates[1:4])
    return out


def criteria(d: pd.DataFrame) -> dict:
    a = lambda k: np.abs(d[f"{k}_pull"])  # noqa: E731
    c = {
        "n": int(len(d)),
        "median_abs_pull_P": float(np.median(a("P"))),
        "frac_P_within_3sigma": float(np.mean(a("P") < 3)),
        "median_abs_pull_parallax": float(np.median(a("parallax"))),
        "median_abs_pull_e": float(np.median(a("e"))),
        "median_abs_pull_a0": float(np.median(a("a0"))),
        "median_abs_pull_T": float(np.median(a("T"))),
        "median_errratio_P": float(np.median(d.P_errratio)),
        "median_errratio_parallax": float(np.median(d.parallax_errratio)),
        "median_errratio_a0": float(np.median(d.a0_errratio)),
    }
    c["C1"] = c["median_abs_pull_P"] < 1
    c["C2"] = c["frac_P_within_3sigma"] >= 0.85
    c["C3"] = c["median_abs_pull_parallax"] < 1
    c["C4"] = (c["median_abs_pull_e"] < 1) and (c["median_abs_pull_a0"] < 1)
    c["PASS"] = bool(c["C1"] and c["C2"] and c["C3"] and c["C4"])
    return c


def plot_pulls(d: pd.DataFrame, c: dict):
    fig, axs = plt.subplots(1, 4, figsize=(13, 3.4), sharey=True)
    labels = {"P": "period P", "e": "eccentricity e", "a0": "semi-major axis a₀", "parallax": "parallax ϖ"}
    bins = np.linspace(-5, 5, 21)
    for ax, k in zip(axs, ["P", "e", "a0", "parallax"]):
        x = d[f"{k}_pull"].to_numpy()
        clipped = np.clip(x, -4.99, 4.99)
        ax.hist(clipped, bins=bins, color=BLUE, edgecolor="white", linewidth=1.0)
        for v in (-3, -1, 1, 3):
            ax.axvline(v, color=INK2, lw=0.8, ls=":" if abs(v) == 3 else "--")
        n_out = int(np.sum(np.abs(x) >= 5))
        med = np.median(np.abs(x))
        ax.set_title(labels[k])
        ax.set_xlabel("(ours − Gaia) / σ_Gaia")
        txt = f"median |pull| = {med:.2f}"
        if n_out:
            txt += f"\n{n_out} beyond ±5 (piled at edge)"
        ax.text(0.03, 0.97, txt, transform=ax.transAxes, va="top", fontsize=9, color=INK, bbox=dict(facecolor="white", edgecolor="none", pad=1.5))
    axs[0].set_ylabel("number of sources")
    axs[0].set_ylim(0, axs[0].get_ylim()[1] * 1.35)
    verdict = "PASS" if c["PASS"] else "FAIL"
    fig.suptitle(f"Gate: blind refit of {c['n']} DR4 orbits vs Gaia's published values ({verdict})",
                 fontsize=12, fontweight="bold", x=0.01, ha="left", y=1.04)
    return save(fig, "gate_pulls.png")


def plot_compare(d: pd.DataFrame):
    fig, axs = plt.subplots(1, 2, figsize=(10, 4.4))
    for ax, k, unit in [(axs[0], "P", "days"), (axs[1], "a0", "mas")]:
        x, y = d[f"{k}_gaia"], d[f"{k}_ours"]
        ax.errorbar(x, y, xerr=d[f"{k}_err_gaia"], yerr=d[f"{k}_err_ours"], fmt="o", ms=5, color=BLUE,
                    ecolor=BLUE, elinewidth=1, capsize=0, mec="white", mew=0.8)
        lo, hi = min(x.min(), y.min()) * 0.8, max(x.max(), y.max()) * 1.25
        ax.plot([lo, hi], [lo, hi], color=INK2, lw=1, ls="--")
        ax.set_xscale("log"); ax.set_yscale("log")
        ax.set_xlim(lo, hi); ax.set_ylim(lo, hi)
        ax.set_xlabel(f"Gaia DR4 published ({unit})")
        ax.set_ylabel(f"our blind fit ({unit})")
        bad = np.abs(d[f"{k}_pull"]) >= 3
        for _, r in d[bad].iterrows():
            ax.annotate(str(r.label) if r.label != "slice" else str(r.source_id)[-6:], (r[f"{k}_gaia"], r[f"{k}_ours"]),
                        xytext=(5, -10), textcoords="offset points", fontsize=8, color=INK)
    axs[0].set_title("Orbital period")
    axs[1].set_title("Photocentre semi-major axis a₀")
    fig.text(0.01, -0.02, "Dashed line: perfect agreement. Labelled points disagree by ≥ 3 σ_Gaia (in that panel's quantity).", color=INK2, fontsize=9)
    return save(fig, "gate_ours_vs_gaia.png")


if __name__ == "__main__":
    sample = pd.read_csv(RES / "gate_sample.csv")
    summary = {}
    for mode in MODES:
        rows = []
        for _, r in sample.iterrows():
            try:
                rows.append(fit_one(r, mode))
            except Exception as ex:  # report, never hide
                print(f"[{mode}] {r.source_id} FAILED: {type(ex).__name__}: {ex}")
        d = pd.DataFrame(rows)
        d.to_csv(RES / f"gate_{mode.replace('+', '_')}.csv", index=False)
        summary[mode] = criteria(d)
        print(f"\n=== mode {mode} ===")
        cols = ["source_id", "label", "n_transits", "P_gaia", "P_ours", "P_pull", "e_pull", "a0_pull", "parallax_pull", "T_pull", "jitter", "gaia_jitter", "dlnl2"]
        print(d[cols].round(3).to_string())
        print(json.dumps(summary[mode], indent=1))
        if mode == PRIMARY:
            plot_pulls(d, summary[mode])
            plot_compare(d)
    (RES / "gate_summary.json").write_text(json.dumps(summary, indent=1))
    print("\nPRIMARY", PRIMARY, "PASS" if summary[PRIMARY]["PASS"] else "FAIL")
