"""Astrometric microlensing in Gaia DR4 epoch astrometry: measure the Einstein angle theta_E.

During an event the light-weighted centroid of the lensed images moves by
    delta = theta_E * u / (u^2 + 2)        (dark lens; u = source-lens separation in theta_E)
along the source-lens direction. The photometric fit fixes the timing (t0, u0, tE); what is
left is theta_E and the direction phi of the lens-source relative motion. Model for each
along-scan abscissa w:
    w = 5-parameter motion + theta_E * [sin(psi) gE(t) + cos(psi) gN(t)]
with g = u/(u^2+2) in (east, north) and u = tau * e_mu + u0 * e_perp. For fixed phi and sign of
u0 the model is linear, so phi (5 deg grid) and sign are scanned and theta_E is solved by least
squares. Significance: dchi2 against the 5-parameter fit (same jitter). Calibration: the same
fit with t0 moved to random dates far from the event gives each star's own false-alarm dchi2,
and an injected signal checks the fitter recovers theta_E.

Usage: ml_astrolens.py [dossier.parquet] [out.parquet]"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np, pandas as pd
from parallax import astrometry as A, gaia

ROOT = gaia.ROOT.parent
J2017_5_MJD = A.J2017_5_JD - 2400000.5
PHI = np.radians(np.arange(0, 360, 5))
N_NULL = 40
rng = np.random.default_rng(1)


def shift_basis(ep, t0_days, tE, u0, phi):
    tau = (ep.t_days - t0_days) / tE
    eE, eN = np.sin(phi), np.cos(phi)          # direction of relative motion (east, north)
    pE, pN = np.cos(phi), -np.sin(phi)         # perpendicular
    uE, uN = tau * eE + u0 * pE, tau * eN + u0 * pN
    k = 1.0 / (uE**2 + uN**2 + 2.0)
    return np.sin(ep.psi) * uE * k + np.cos(ep.psi) * uN * k


def scan(ep, t0_days, tE, u0, jit):
    X5 = A.design_5p(ep)
    var = ep.sigma**2 + jit**2
    chi0 = A._wls(X5, ep.w, var)[3]
    best = (-np.inf, np.nan, np.nan, np.nan, np.nan)
    for sgn in (1, -1):
        for phi in PHI:
            f = shift_basis(ep, t0_days, tE, sgn * abs(u0), phi)
            p, cov, r, chi2, _ = A._wls(np.column_stack([X5, f]), ep.w, var)
            if p[5] > 0 and chi0 - chi2 > best[0]:
                best = (chi0 - chi2, p[5], np.sqrt(cov[5, 5]), np.degrees(phi), sgn)
    return best


def main():
    src = sys.argv[1] if len(sys.argv) > 1 else str(ROOT / "data" / "ext" / "dossier.parquet")
    out = sys.argv[2] if len(sys.argv) > 2 else str(ROOT / "data" / "ext" / "astrolens.parquet")
    d = pd.read_parquet(src)
    if "tE_phys" not in d:
        ph = pd.read_parquet(ROOT / "data" / "ext" / "physical_survivors.parquet")[["source_id", "tE_phys", "u0_phys"]]
        d = d.merge(ph, on="source_id", how="left")
    rows = []
    for r in d.itertuples():
        p = gaia.epoch_path(int(r.source_id), "EPOCH_ASTROMETRY")
        if not p.exists():
            continue
        try:
            ep, _ = A.load_epochs(int(r.source_id))
        except Exception as ex:
            print(r.source_id, "load failed", ex); continue
        # a physical (no extra blend) solution when the free-blend fit is degenerate
        tE, u0 = (r.tE_phys, r.u0_phys) if (r.u0 > 2 and pd.notna(r.tE_phys)) else (r.tE, r.u0)
        u0 = max(abs(u0), 0.01)
        t0 = r.t0_mjd - J2017_5_MJD
        jit = A.fit_single(ep).jitter
        dchi2, th, th_err, phi, sgn = scan(ep, t0, tE, u0, jit)
        # null: same fit centred on dates away from the event
        span = ep.t_days.min(), ep.t_days.max()
        far = [x for x in rng.uniform(*span, 400) if abs(x - t0) > 3 * tE][:N_NULL]
        null = np.array([scan(ep, x, tE, u0, jit)[0] for x in far])
        # injection: add a known shift (theta_E = 1 mas, phi = 40 deg) at the event, refit
        own = th * shift_basis(ep, t0, tE, sgn * u0, np.radians(phi)) if np.isfinite(th) else 0.0
        inj = ep.with_w(ep.w - own + 1.0 * shift_basis(ep, t0, tE, u0, np.radians(40)))
        _, th_inj, th_inj_err, _, _ = scan(inj, t0, tE, u0, jit)
        rows.append(dict(source_id=r.source_id, G=r.phot_g_mean_mag, tE_used=tE, u0_used=u0, n_transits=len(ep), jitter=jit,
                         sigma_med=np.median(ep.sigma), dchi2=dchi2, theta_E=th, theta_E_err=th_err, phi=phi, u0_sign=sgn,
                         null_p95=np.quantile(null, .95) if len(null) else np.nan, null_max=null.max() if len(null) else np.nan,
                         p_null=(null >= dchi2).mean() if len(null) else np.nan, inj_theta=th_inj, inj_err=th_inj_err,
                         ruwe=r.ruwe, d_src_kpc=r.d_src_kpc))
        print(f"{r.source_id} G={r.phot_g_mean_mag:.1f} dchi2={dchi2:.1f} (null95 {rows[-1]['null_p95']:.1f}) "
              f"thetaE={th:.2f}+-{th_err:.2f} mas  inj 1.00 -> {th_inj:.2f}+-{th_inj_err:.2f}", flush=True)
    o = pd.DataFrame(rows); o.to_parquet(out)
    print(o.sort_values("dchi2", ascending=False).round(3).to_string(index=False))


if __name__ == "__main__":
    main()
