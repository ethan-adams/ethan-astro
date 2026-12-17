"""Lane 4 probe, step 2: catalog-level look at the DR4 asteroid wobble detections.

Needs scripts/lane4_fetch.py to have run. Writes:
  results/lane4_catalog.json        every count quoted in docs/research/lane4-probe.md Sec. 3
  results/lane4_asteroids.csv       one row per detected asteroid: best window + prior-report class
  results/lane4_known_periods.csv   Gaia wobble period vs Johnston orbital period, per window
  figures/lane4/distributions.png
  figures/lane4/known_vs_gaia_period.png

Prior-report classes (per asteroid, by MPC number):
  confirmed    in Johnston's confirmed table (astmoontable.html)
  gaia_prior   in Johnston "other reports" with ref L24e (Liberato+2024, Gaia DR3) or
               L26a (Liberato+2026, Gaia FPR), not marked refuted
  other_report in "other reports" from any other source, not refuted
  none         in neither list

Run: PYTHONPATH=. uv run python scripts/lane4_catalog.py
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from parallax.plots import AQUA, BLUE, INK2, ORANGE, save

ROOT = Path(__file__).resolve().parents[1]
D = ROOT / "data" / "lane4"
RES = ROOT / "results"
(ROOT / "figures" / "lane4").mkdir(parents=True, exist_ok=True)

P_WEAK = 5.0  # p_value is in percent (max in table 99.6); 5 % = the DR3 paper's 0.05 cut
SPIN_TOL = 0.05
KNOWN_TOL = 0.10
SCAN_SPIN_H = 6.0


def load() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    det = pd.read_parquet(D / "detections.parquet")
    src = pd.read_parquet(D / "sso_source.parquet")
    conf = pd.read_csv(D / "johnston_confirmed.csv")
    rep = pd.read_csv(D / "johnston_reports.csv")
    det = det.merge(src[["source_id", "denomination", "extrapolated_mag", "spin_period"]],
                    on="source_id", how="left")
    return det, src, conf, rep


def classify(numbers: pd.Series, conf: pd.DataFrame, rep: pd.DataFrame) -> pd.Series:
    live = rep[~rep.notes.fillna("").str.contains("refuted", case=False)]
    gaia = set(live[live.ref.isin(["L24e", "L26a"])].number_mp)
    other = set(live[~live.ref.isin(["L24e", "L26a"])].number_mp)
    confirmed = set(conf.number_mp)

    def c(n):
        if n in confirmed:
            return "confirmed"
        if n in gaia:
            return "gaia_prior"
        if n in other:
            return "other_report"
        return "none"

    return numbers.map(c)


def near_multiple(p: np.ndarray, base: float, offset: float, tol: float) -> np.ndarray:
    """True where p is within tol (fractional) of base*n + offset for some n >= 1."""
    n = np.maximum(np.round((p - offset) / base), 1)
    target = base * n + offset
    return np.abs(p - target) <= tol * target


def main() -> None:
    det, src, conf, rep = load()
    det["cls"] = classify(det.number_mp, conf, rep)
    det["weak"] = det.p_value >= P_WEAK
    det["low_snr"] = det.wobble_snr < 1

    # Spin confound: wobble period near 0.5, 1 or 2 x the DR4 spin period.
    sp = det.spin_period.to_numpy()
    spin_hit = np.zeros(len(det), bool)
    for k in (0.5, 1.0, 2.0):
        with np.errstate(invalid="ignore"):
            spin_hit |= np.abs(det.wobble_period - k * sp) <= SPIN_TOL * k * sp
    det["spin_confound"] = spin_hit

    # Scanning-law check: periods near multiples of 6 h vs near the half-way points.
    p = det.wobble_period.to_numpy()
    near6 = near_multiple(p, SCAN_SPIN_H, 0.0, 0.02)
    near_off = near_multiple(p, SCAN_SPIN_H, 3.0, 0.02)
    # Narrow-bin spikes: count within +/-2 % of 12, 18, 24 h vs the mean of the two
    # equal-width (in log P) bins on either side.
    spikes = {}
    for c in (12.0, 18.0, 24.0):
        lo, hi = c / 1.02, c * 1.02
        r = hi / lo
        on = int(((p >= lo) & (p < hi)).sum())
        side = (((p >= lo / r) & (p < lo)).sum() + ((p >= hi) & (p < hi * r)).sum()) / 2
        spikes[f"{c:.0f}h"] = {"in_bin": on, "neighbour_mean": float(side)}

    # Per-asteroid best window.
    best = det.sort_values("wobble_snr", ascending=False).groupby("source_id").head(1)
    n_win = det.groupby("source_id").size().rename("n_windows")
    any_strong = det.groupby("source_id").weak.apply(lambda s: (~s).any()).rename("any_strong")
    ast = best.set_index("source_id").join(n_win).join(any_strong).reset_index()
    ast.to_csv(RES / "lane4_asteroids.csv", index=False)

    # Known binaries: compare every window's period with each listed companion's period.
    k = det[det.cls == "confirmed"].merge(
        conf[["number_mp", "companion", "orb_period_d", "rot_period_h", "dyn_type",
              "d_primary_km", "method"]], on="number_mp")
    k["orb_period_h"] = k.orb_period_d * 24
    k["rel_diff"] = (k.wobble_period - k.orb_period_h) / k.orb_period_h
    # One row per window: the companion whose period is closest (documented choice).
    k["absdiff"] = k.rel_diff.abs()
    kw = k.sort_values("absdiff").groupby(["source_id", "transit_id"]).head(1)
    kw["match"] = kw.absdiff <= KNOWN_TOL
    inrange = kw.orb_period_h.between(3, 30 * 24)
    kw.drop(columns="absdiff").to_csv(RES / "lane4_known_periods.csv", index=False)
    ka = kw[inrange].groupby("number_mp").agg(any_match=("match", "any"),
                                              best_snr_match=("match", "first"))

    n_ast = det.source_id.nunique()
    cls_counts = ast.cls.value_counts().to_dict()
    out = {
        "n_windows": int(len(det)),
        "n_asteroids": int(n_ast),
        "phys_model_rows": int(len(pd.read_parquet(D / "phys_model.parquet"))),
        "p_value_units": "percent (max %.2f, %d of %d rows > 1)" % (
            det.p_value.max(), int((det.p_value > 1).sum()), len(det)),
        "windows_p_ge_5pct": int(det.weak.sum()),
        "windows_p_lt_1pct": int((det.p_value < 1).sum()),
        "windows_snr_lt_1": int(det.low_snr.sum()),
        "windows_snr_ge_3": int((det.wobble_snr >= 3).sum()),
        "windows_weak_and_low_snr": int((det.weak & det.low_snr).sum()),
        "asteroids_all_windows_weak": int((~ast.any_strong).sum()),
        "asteroids_best_snr_window_weak": int(ast.weak.sum()),
        "median_snr": float(det.wobble_snr.median()),
        "median_p_value_pct": float(det.p_value.median()),
        "period_h_min_median_max": [float(p.min()), float(np.median(p)), float(p.max())],
        "windows_spin_period_known": int(det.spin_period.notna().sum()),
        "windows_spin_confound": int(det.spin_confound.sum()),
        "windows_near_6h_multiple_2pct": int(near6.sum()),
        "windows_near_6h_multiple_plus_3h_2pct": int(near_off.sum()),
        "period_spikes_2pct": spikes,
        "asteroid_classes": {c: int(v) for c, v in cls_counts.items()},
        "asteroids_none_with_any_strong_window": int(((ast.cls == "none") & ast.any_strong).sum()),
        "asteroids_none_best_snr_ge_3": int(((ast.cls == "none") & (ast.wobble_snr >= 3)).sum()),
        "known": {
            "confirmed_asteroids_detected": int((ast.cls == "confirmed").sum()),
            "confirmed_windows": int((det.cls == "confirmed").sum()),
            "windows_with_listed_period_in_range": int(inrange.sum()),
            "windows_period_match_10pct": int(kw[inrange].match.sum()),
            "asteroids_with_listed_period_in_range": int(len(ka)),
            "asteroids_any_window_match": int(ka.any_match.sum()),
        },
    }
    (RES / "lane4_catalog.json").write_text(json.dumps(out, indent=2))
    print(json.dumps(out, indent=2))

    figures(det, ast, kw[inrange])


CLS_STYLE = {
    "confirmed": (BLUE, "known binary (Johnston)"),
    "gaia_prior": (ORANGE, "earlier Gaia candidate (DR3/FPR)"),
    "other": (AQUA, "other report or none"),
}


def figures(det: pd.DataFrame, ast: pd.DataFrame, kw: pd.DataFrame) -> None:
    fig, ax = plt.subplots(2, 2, figsize=(11, 8))

    a = ax[0, 0]
    bins = np.logspace(np.log10(0.25), np.log10(45), 40)
    a.hist(det.wobble_snr, bins=bins, color=BLUE, edgecolor="white", linewidth=0.6)
    a.set_xscale("log")
    a.axvline(1, color=INK2, ls="--", lw=1)
    a.axvline(3, color=INK2, ls=":", lw=1)
    a.set(xlabel="wobble_snr (per 10-day window)", ylabel="windows",
          title=f"Wobble SNR: median {det.wobble_snr.median():.2f}")
    a.text(0.97, a.get_ylim()[1] * 1.0, "SNR = 1", color=INK2, fontsize=8, ha="right")
    a.text(3.15, a.get_ylim()[1] * 0.80, "SNR = 3", color=INK2, fontsize=8)

    a = ax[0, 1]
    a.hist(det.p_value, bins=np.arange(0, 101, 2.5), color=BLUE, edgecolor="white", linewidth=0.6)
    a.axvline(P_WEAK, color=ORANGE, lw=1.5)
    a.set(xlabel="p_value (%: chance pure noise gives this wobble)", ylabel="windows",
          title=f"{int(det.weak.sum())} of {len(det)} windows have p >= 5 %")
    a.set_yscale("log")

    a = ax[1, 0]
    pb = np.logspace(np.log10(6), np.log10(240), 70)
    a.hist(det.wobble_period, bins=pb, color=BLUE, edgecolor="white", linewidth=0.6)
    a.set_xscale("log")
    for m in (6, 12, 18, 24, 48, 72, 96):
        a.axvline(m, color=ORANGE, lw=0.8, alpha=0.7)
    a.set(xlabel="wobble_period (h)", ylabel="windows",
          title="Wobble period (orange: multiples of Gaia's 6 h spin)")

    a = ax[1, 1]
    cls = ast.cls.where(ast.cls.isin(["confirmed", "gaia_prior"]), "other")
    for c in ["other", "gaia_prior", "confirmed"]:
        m = cls == c
        col, lab = CLS_STYLE[c]
        a.scatter(ast.radius[m], ast.wobble_amplitude[m], s=14 if c != "other" else 9,
                  color=col, alpha=0.85, edgecolor="white", linewidth=0.4,
                  label=f"{lab} ({int(m.sum())})")
    a.set(xscale="log", yscale="log", xlabel="assumed radius (km)",
          ylabel="wobble amplitude (mas), best window",
          title="Amplitude vs size, one point per asteroid")
    a.legend(fontsize=8, loc="upper left")
    fig.suptitle("Gaia DR4 astrometric_satellite_detections: 1,200 windows on 718 asteroids",
                 fontsize=12, fontweight="bold")
    fig.tight_layout()
    save(fig, "lane4/distributions.png")

    fig, a = plt.subplots(figsize=(6.5, 6))
    lim = [3, 300]
    a.plot(lim, lim, color=INK2, lw=1)
    a.fill_between(lim, [x * 0.9 for x in lim], [x * 1.1 for x in lim], color="#e6e6e6",
                   lw=0, label="within 10 %")
    for half in (0.5, 2.0):
        a.plot(lim, [x * half for x in lim], color=INK2, lw=0.8, ls=":")
    m = kw.match
    a.errorbar(kw.orb_period_h[~m], kw.wobble_period[~m], yerr=kw.wobble_period_error[~m],
               fmt="o", ms=5, color=ORANGE, elinewidth=0.8, label=f"no match ({int((~m).sum())})")
    a.errorbar(kw.orb_period_h[m], kw.wobble_period[m], yerr=kw.wobble_period_error[m],
               fmt="o", ms=5, color=BLUE, elinewidth=0.8, label=f"match ({int(m.sum())})")
    names = ", ".join(f"({n})" for n in sorted(kw[m].number_mp.astype(int).unique()))
    a.text(0.97, 0.03, f"matches: {names}", transform=a.transAxes, ha="right", fontsize=8,
           color=INK2)
    a.set(xscale="log", yscale="log", xlim=lim, ylim=lim,
          xlabel="known orbital period, Johnston archive (h)",
          ylabel="Gaia DR4 wobble_period (h)",
          title="Known binaries: does Gaia's period match?")
    a.text(lim[1] * 0.55, lim[1] * 0.24, "P/2", color=INK2, fontsize=8)
    a.text(lim[1] * 0.2, lim[1] * 0.5, "2P", color=INK2, fontsize=8)
    a.legend(fontsize=8, loc="upper left")
    save(fig, "lane4/known_vs_gaia_period.png")


if __name__ == "__main__":
    main()
