"""Teaching figures for one source: TZ Ari (Gaia DR4 76868614540049408), an M dwarf with a
known giant planet (TZ Ari b). Fits mode 'nss+agis' epoch astrometry blind over 10-4000 d.

Writes:
  figures/example_sky_track.png     what Gaia sees, then peel off proper motion and parallax
  figures/example_al_residuals.png  along-scan residuals vs time and folded on the orbit
  figures/example_periodogram.png   how strongly each trial period improves the fit
  results/example_fit.json          the fitted numbers
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
from astropy.coordinates import get_body_barycentric
from astropy.time import Time

from parallax import astrometry as am
from parallax.gaia import query
from parallax.plots import AQUA, BLUE, INK, INK2, ORANGE, save

ROOT = Path(__file__).resolve().parents[1]
SID = 76868614540049408
NAME = "TZ Ari"


def observer_factors(t_days: np.ndarray, ra0: float, dec0: float):
    """Parallax factors in (alpha*, delta) for an observer at ~1.01 x Earth's barycentric
    position (Gaia orbits L2). Checked against the file's parallax_factor_al: rms 0.001."""
    jd = t_days + am.J2017_5_JD
    x, y, z = get_body_barycentric("earth", Time(jd, format="jd", scale="tcb")).xyz.to("au").value * 1.01
    a, d = np.radians(ra0), np.radians(dec0)
    fa = x * np.sin(a) - y * np.cos(a)
    fd = x * np.cos(a) * np.sin(d) + y * np.sin(a) * np.sin(d) - z * np.cos(d)
    return fa, fd


def main():
    row = query(
        "SELECT period, period_error, eccentricity, semi_major_axis, semi_major_axis_error, parallax, "
        "rv_used_in_astrometry FROM gaiadr4.nss_two_body_orbit "
        f"WHERE source_id={SID} AND solution_type='Orbital'"
    ).iloc[0]
    ep, tab = am.load_epochs(SID, "nss+agis")
    mu_r = am.radial_proper_motion(row.rv_used_in_astrometry, row.parallax)
    f = am.fit_orbit(ep, pmin=10, pmax=4000, mu_r=mu_r)
    p = f.params
    th = np.array([p[k] for k in am.PARAMS5 + am.PARAMS_TI])
    P, e, T = p["P"], p["e"], p["T"]

    X5 = am.design_5p(ep, mu_r)
    Xo = am.design_orbit(ep, P, e, T)
    w5 = X5 @ th[:5]  # star-only part of the full model
    wo = Xo @ th[5:9]  # orbit's along-scan contribution
    resid_full = ep.w - w5 - wo
    sig = np.sqrt(ep.sigma**2 + f.jitter**2)
    single = f.single
    resid_single = single.resid
    yr = 2017.5 + ep.t_yr

    (ROOT / "results").mkdir(exist_ok=True)
    json.dump({"source_id": SID, "name": NAME, "mode": "nss+agis", "n_transits": len(ep),
               "params": {k: float(v) for k, v in p.items()}, "errors": {k: float(v) for k, v in f.errors.items()},
               "jitter": f.jitter, "single_jitter": single.jitter, "dlnl2": f.dlnl2,
               "gaia": {k: float(row[k]) for k in row.index}},
              open(ROOT / "results" / "example_fit.json", "w"), indent=1)

    # ---------------- sky track: three panels peeling the motion apart ----------------
    td = np.linspace(ep.t_days.min() - 30, ep.t_days.max() + 30, 4000)
    ty = td / am.YEAR_D
    fa, fd = observer_factors(td, ep.meta["ra0"], ep.meta["dec0"])
    k = 1 - mu_r * ty
    oa, od = am.orbit_offsets(td, P, e, T, p["A"], p["B"], p["F"], p["G"])
    pm_a, pm_d = p["dra"] + p["pmra"] * ty * k, p["ddec"] + p["pmdec"] * ty * k
    px_a, px_d = p["parallax"] * fa * k, p["parallax"] * fd * k
    # The same pieces at the observation times.
    fa_o, fd_o = observer_factors(ep.t_days, ep.meta["ra0"], ep.meta["dec0"])
    ko = 1 - mu_r * ep.t_yr
    oa_o, od_o = am.orbit_offsets(ep.t_days, P, e, T, p["A"], p["B"], p["F"], p["G"])
    s, c = np.sin(ep.psi), np.cos(ep.psi)

    fig, axs = plt.subplots(1, 3, figsize=(16, 5.6), gridspec_kw={"width_ratios": [1, 1, 1], "wspace": 0.35})
    # 1: everything, in arcsec
    tot_a = (pm_a + px_a + oa) / 1e3
    tot_d = (pm_d + px_d + od) / 1e3
    axs[0].plot(tot_a, tot_d, color=INK2, lw=1)
    obs_a = (p["dra"] + p["pmra"] * ep.t_yr * ko + p["parallax"] * fa_o * ko + oa_o) / 1e3
    obs_d = (p["ddec"] + p["pmdec"] * ep.t_yr * ko + p["parallax"] * fd_o * ko + od_o) / 1e3
    sc = axs[0].scatter(obs_a, obs_d, c=yr, cmap="Blues", vmin=yr.min() - 1.5, s=22, edgecolor=INK2, linewidth=0.4, zorder=3)
    axs[0].invert_xaxis()
    axs[0].set_aspect("equal", adjustable="datalim")
    axs[0].set_xlabel("Δα* (arcsec, East to the left)")
    axs[0].set_ylabel("Δδ (arcsec)")
    axs[0].set_title("1. What Gaia sees")
    cax = axs[0].inset_axes([0.58, 0.14, 0.36, 0.035])
    cb = fig.colorbar(sc, cax=cax, orientation="horizontal", ticks=[2015, 2017, 2019], format="%d")
    cb.set_label("year", fontsize=8)
    cb.ax.tick_params(labelsize=7)
    axs[0].text(0.03, 0.97, f"proper motion: {np.hypot(p['pmra'], p['pmdec']) / 1e3:.2f}″/yr", transform=axs[0].transAxes, fontsize=9, va="top")

    # 2: remove proper motion -> parallax ellipse (+ orbit), in mas
    axs[1].plot(px_a + oa, px_d + od, color=INK2, lw=1)
    axs[1].scatter(p["parallax"] * fa_o * ko + oa_o, p["parallax"] * fd_o * ko + od_o, c=yr, cmap="Blues",
                   vmin=yr.min() - 1.5, s=22, edgecolor=INK2, linewidth=0.4, zorder=3)
    axs[1].invert_xaxis()
    axs[1].set_aspect("equal", adjustable="datalim")
    axs[1].set_xlabel("Δα* (mas)")
    axs[1].set_ylabel("Δδ (mas)")
    axs[1].set_title("2. Remove proper motion")
    axs[1].text(0.03, 0.03, f"parallax {p['parallax']:.1f} mas.\nNear the ecliptic the yearly\nloop is squashed almost flat.",
                transform=axs[1].transAxes, fontsize=9)

    # 3: remove parallax too -> the photocentre orbit, in mas. Each transit measures only
    # one direction (along scan), so it is drawn as a ±1σ segment along that direction.
    ph = np.linspace(0, 1, 600)
    oa_c, od_c = am.orbit_offsets(T + ph * P, P, e, T, p["A"], p["B"], p["F"], p["G"])
    axs[2].plot(oa_c, od_c, color=ORANGE, lw=2, label="fitted orbit")
    meas = wo + resid_full  # orbit + noise, along scan
    ca, cd = oa_o, od_o
    # place each measurement on the orbit, shifted along scan by its residual
    pa, pd_ = ca + resid_full * s, cd + resid_full * c
    for i in range(len(ep)):
        axs[2].plot([pa[i] - sig[i] * s[i], pa[i] + sig[i] * s[i]], [pd_[i] - sig[i] * c[i], pd_[i] + sig[i] * c[i]],
                    color=BLUE, lw=1, alpha=0.7)
    axs[2].scatter(pa, pd_, s=10, color=BLUE, zorder=3, label="Gaia transits (±1σ along scan)")
    axs[2].scatter([0], [0], marker="+", s=80, color=INK, zorder=4)
    axs[2].invert_xaxis()
    axs[2].set_aspect("equal", adjustable="datalim")
    axs[2].set_xlabel("Δα* (mas)")
    axs[2].set_ylabel("Δδ (mas)")
    axs[2].set_title("3. Remove parallax: the planet's tug")
    axs[2].text(0.03, 0.97, f"a₀ = {p['a0']:.2f} mas\n+ = centre of mass", transform=axs[2].transAxes, fontsize=9, va="top")
    axs[2].legend(loc="lower left", fontsize=8)
    fig.suptitle(f"{NAME}: peeling Gaia DR4 sky motion down to the orbit (P = {P:.0f} d)", fontsize=13,
                 fontweight="bold", x=0.01, ha="left", y=1.02)
    save(fig, "example_sky_track.png")

    # ---------------- along-scan residuals ----------------
    phase = ((ep.t_days - T) / P) % 1.0
    fig, axs = plt.subplots(3, 1, figsize=(10, 9.5))
    s1 = np.sqrt(ep.sigma**2 + single.jitter**2)
    axs[0].errorbar(yr, resid_single, yerr=s1, fmt="o", ms=3.5, color=BLUE, elinewidth=0.8, label="data minus star-only fit")
    axs[0].scatter(yr, wo + (w5 - X5 @ np.array([single.params[k] for k in am.PARAMS5])), s=28, facecolor="none",
                   edgecolor=ORANGE, lw=1.2, zorder=3, label="orbit model at each transit")
    axs[0].axhline(0, color=INK2, lw=0.8)
    axs[0].set_xlabel("year")
    axs[0].set_ylabel("along-scan residual (mas)")
    axs[0].set_title("A. Fit a single star: the leftover is not noise (error bars include the large jitter that fit needs)")
    axs[0].legend(fontsize=8, loc="upper left", ncols=2)

    axs[1].errorbar(phase, meas, yerr=sig, fmt="o", ms=3.5, color=BLUE, elinewidth=0.8, label="data minus star part")
    axs[1].scatter(phase, wo, s=28, facecolor="none", edgecolor=ORANGE, lw=1.2, zorder=3, label="orbit model")
    axs[1].axhline(0, color=INK2, lw=0.8)
    axs[1].set_xlabel(f"orbital phase (P = {P:.1f} d, 0 = periastron)")
    axs[1].set_ylabel("along-scan signal (mas)")
    axs[1].set_title("B. Fold on the period: the leftover is the orbit")
    axs[1].legend(fontsize=8, loc="upper left", ncols=2)

    axs[2].errorbar(phase, resid_full, yerr=sig, fmt="o", ms=3.5, color=BLUE, elinewidth=0.8)
    axs[2].axhline(0, color=INK2, lw=0.8)
    axs[2].set_xlabel("orbital phase")
    axs[2].set_ylabel("residual (mas)")
    chi2n = np.sum((resid_full / sig) ** 2) / (len(ep) - 12)
    axs[2].set_title(f"C. Star + orbit fit: residuals consistent with noise (χ²/dof = {chi2n:.2f})")
    ylim = np.max(np.abs(np.r_[resid_single, meas])) * 1.15
    for ax in axs:
        ax.set_ylim(-ylim, ylim)
    fig.suptitle(f"{NAME}: Gaia's one-dimensional measurements, {len(ep)} transits", fontsize=13,
                 fontweight="bold", x=0.01, ha="left")
    fig.tight_layout()
    save(fig, "example_al_residuals.png")

    # ---------------- periodogram ----------------
    # Finer grid than the search uses, at the orbit fit's noise level, for display only.
    var = ep.sigma**2 + f.jitter**2
    per = am.frequency_grid(ep.t_days, 10, 4000, oversample=20)
    chi2_5 = am.fit_linear(X5, ep.w, ep.sigma, f.jitter)["chi2"]
    g_ecc, _ = am.orbit_grid_chi2(ep, per, var=var, mu_r=mu_r)
    g_circ, _ = am.orbit_grid_chi2(ep, per, eccs=(0.0,), var=var, mu_r=mu_r)
    fig, ax = plt.subplots(figsize=(10, 4))
    ax.plot(per, chi2_5 - g_ecc.min(axis=1), color=INK2, lw=0.7, alpha=0.6, label="best eccentric orbit at each period")
    ax.plot(per, chi2_5 - g_circ[:, 0], color=BLUE, lw=1.3, label="circular orbit")
    ax.set_xscale("log")
    ax.axvline(row.period, color=ORANGE, lw=1.5, ls="--", label=f"Gaia DR4 P = {row.period:.1f} d")
    ax.axvline(365.25, color=INK2, lw=1, ls=":", label="1 year")
    ax.set_xlabel("trial period (days)")
    ax.set_ylabel("Δχ² (star only − star + orbit)")
    ax.set_title(f"{NAME}: how much an orbit at each trial period improves the fit")
    ax.text(0.99, 0.97, f"our best: {P:.1f} ± {f.errors['P']:.1f} d", transform=ax.transAxes, ha="right", va="top", fontsize=9)
    ax.legend(fontsize=8, loc="upper left")
    save(fig, "example_periodogram.png")
    print(json.dumps({k: round(float(v), 4) for k, v in p.items()}, indent=0))
    print("errors", {k: round(float(v), 4) for k, v in f.errors.items()})
    print("jitter", f.jitter, "dlnl2", f.dlnl2, "chi2/dof", chi2n)


if __name__ == "__main__":
    main()
