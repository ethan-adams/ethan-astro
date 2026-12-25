"""What is the lens? Bayesian lens mass, distance and type from a standard Milky Way model.

Monte Carlo over lenses drawn along the line of sight, weighted by the microlensing event rate,
then by the likelihood of what was measured for each event:
  always      tE (Einstein time, from the light curve)
  if present  theta_E (Gaia epoch astrometry), pi_E (annual parallax), source distance (Gaia)
  lens light  a luminous lens may not be brighter than the light seen at that spot (the
              baseline flux, minus the source share when the blend fraction is known)

Galaxy (standard, simplified; Han & Gould 2003, Batista et al. 2011 style):
  thin disk   rho ~ exp(-R/2.6 kpc - |z|/0.3 kpc), rotating 220 km/s, dispersions (30, 20, 20) km/s
  thick disk  12% of local thin-disk density, scale height 0.9 kpc, lags 40 km/s, dispersions (60, 45, 40)
  bulge       Dwek G2 bar (x0, y0, z0) = (1.59, 0.42, 0.42) kpc, angle 27 deg, isotropic 100 km/s, no rotation
  Sun         R0 = 8.2 kpc, z = 0.02 kpc, velocity (11.1, 232.2, 7.3) km/s
Mass function: Kroupa (2001) from 0.01 to 120 Msun, evolved for an old population: stars above
1 Msun become remnants (1-8 -> white dwarf 0.6; 8-20 -> neutron star 1.35; above 20 -> black hole
N(7.8, 1.2)). Brown dwarfs below 0.08.

Usage: ml_galmodel.py            (tiers A and alerted)
       ml_galmodel.py sanity     (synthetic events: typical posteriors for known cases)"""
import sys
from pathlib import Path
import numpy as np, pandas as pd

ROOT = Path(__file__).resolve().parents[2]
E = ROOT / "data" / "ext"
KAPPA = 8.144          # mas / Msun
KMS_TO_MASYR_KPC = 1 / 4.74047
R0, ZSUN = 8.2, 0.02
VSUN = np.array([11.1, 232.2 + 0.0, 7.3])  # U toward GC, V rotation, W north (total incl. circular)
N = 400_000
rng = np.random.default_rng(11)

# main-sequence absolute G vs mass (Pecaut & Mamajek dwarf table, interpolated)
MS_M = np.array([0.075, 0.1, 0.15, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0])
MS_G = np.array([17.0, 14.6, 13.0, 12.0, 10.7, 9.7, 8.7, 7.7, 6.8, 6.0, 5.2, 4.6])
WD_MG = 14.0


def kroupa_masses(n):
    """Initial masses from Kroupa 2001 (slopes 0.3, 1.3, 2.3 at breaks 0.08, 0.5) by inverse CDF on a grid."""
    m = np.logspace(-2, np.log10(120), 20000)
    a = np.where(m < 0.08, 0.3, np.where(m < 0.5, 1.3, 2.3))
    xi = m ** (-a); xi[m >= 0.08] *= 0.08 ** (-0.3) / 0.08 ** (-1.3); xi[m >= 0.5] *= (0.5 ** (-1.3) / 0.5 ** (-2.3))
    cdf = np.cumsum(xi * np.gradient(m)); cdf /= cdf[-1]
    return np.interp(rng.random(n), cdf, m)


def evolve(mi):
    m = mi.copy(); kind = np.full(len(m), "star", dtype=object)
    kind[mi < 0.08] = "brown dwarf"
    wd, ns, bh = (mi >= 1) & (mi < 8), (mi >= 8) & (mi < 20), mi >= 20
    m[wd], kind[wd] = 0.6, "white dwarf"
    m[ns], kind[ns] = 1.35, "neutron star"
    m[bh], kind[bh] = np.clip(rng.normal(7.8, 1.2, bh.sum()), 3, None), "black hole"
    return m, kind


def galactic_xyz(l, b, d):
    lr, br = np.radians(l), np.radians(b)
    x = R0 - d * np.cos(br) * np.cos(lr)        # galactocentric, Sun at +x
    y = d * np.cos(br) * np.sin(lr)
    z = ZSUN + d * np.sin(br)
    return x, y, z


def densities(x, y, z):
    R = np.hypot(x, y)
    thin = np.exp(-(R - R0) / 2.6 - np.abs(z) / 0.3)
    thick = 0.12 * np.exp(-(R - R0) / 2.6 - np.abs(z) / 0.9) * np.exp(ZSUN / 0.9)
    th = np.radians(27)
    xb, yb = x * np.cos(th) + y * np.sin(th), -x * np.sin(th) + y * np.cos(th)
    rs = np.sqrt((xb / 1.59) ** 2 + (yb / 0.42) ** 2 + (z / 0.42) ** 2)
    bulge = 1.0e2 * np.exp(-0.5 * rs ** 2)  # relative to local disk density ~ 0.05 Msun/pc^3 vs bulge ~ 5
    return thin, thick, bulge


def velocities(x, y, z, comp):
    """Galactocentric velocity (vx, vy, vz) in km/s for each sample by component."""
    n = len(x); R = np.hypot(x, y); phi = np.arctan2(y, x)
    v = np.zeros((n, 3))
    for c, (vrot, s) in {"thin": (220.0, (30, 20, 20)), "thick": (180.0, (60, 45, 40)), "bulge": (0.0, (100, 100, 100))}.items():
        k = comp == c
        if not k.any(): continue
        vr, vp, vz = rng.normal(0, s[0], k.sum()), vrot + rng.normal(0, s[1], k.sum()), rng.normal(0, s[2], k.sum())
        # rotation sense: Sun at +x moves toward +y? choose so the Sun's V is +232 along +y at phi=0
        v[k, 0] = vr * np.cos(phi[k]) - vp * np.sin(phi[k])
        v[k, 1] = vr * np.sin(phi[k]) + vp * np.cos(phi[k])
        v[k, 2] = vz
    return v


def pick_component(thin, thick, bulge):
    tot = thin + thick + bulge
    u = rng.random(len(tot)) * tot
    return np.where(u < thin, "thin", np.where(u < thin + thick, "thick", "bulge")), tot


def sky_basis(l, b):
    """Unit vectors (galactocentric frame, Sun at +x looking toward -x) for l and b directions on the sky."""
    lr, br = np.radians(l), np.radians(b)
    los = np.array([-np.cos(br) * np.cos(lr), np.cos(br) * np.sin(lr), np.sin(br)])
    el = np.array([np.sin(lr), np.cos(lr), 0.0])
    eb = np.cross(los, el); eb /= np.linalg.norm(eb)
    if eb[2] < 0: eb = -eb
    return el, eb


def simulate(l, b, d_src=None, d_src_err=None, dmax=12.0):
    """Lens and source samples for one line of sight, with event-rate weights."""
    # lens distance drawn uniform, weighted by rho * d^2 * theta_E * mu (rate), source likewise rho * d^2
    dl = rng.uniform(0.02, dmax, N)
    if d_src is not None and np.isfinite(d_src):
        ds = np.clip(rng.normal(d_src, d_src_err if np.isfinite(d_src_err) else 0.2 * d_src, N), 0.05, None)
        ws = np.ones(N)
    else:
        ds = rng.uniform(0.05, dmax, N)
        th_s, tk_s, bu_s = densities(*galactic_xyz(l, b, ds)); ws = (th_s + tk_s + bu_s) * ds ** 2
    ok = dl < ds
    xl, yl, zl = galactic_xyz(l, b, dl); xs, ys, zs = galactic_xyz(l, b, ds)
    th, tk, bu = densities(xl, yl, zl); cl, rho_l = pick_component(th, tk, bu)
    th2, tk2, bu2 = densities(xs, ys, zs); cs, _ = pick_component(th2, tk2, bu2)
    vl, vs = velocities(xl, yl, zl, cl), velocities(xs, ys, zs, cs)
    el, eb = sky_basis(l, b)
    vsun = np.array([-VSUN[0], VSUN[1], VSUN[2]])  # U toward GC is -x
    # proper motions (mas/yr) of lens and source as seen from the moving Sun
    mul = np.stack([(vl - vsun) @ el, (vl - vsun) @ eb], 1) * KMS_TO_MASYR_KPC / dl[:, None]
    mus = np.stack([(vs - vsun) @ el, (vs - vsun) @ eb], 1) * KMS_TO_MASYR_KPC / ds[:, None]
    mu = np.hypot(*(mul - mus).T)
    mi = kroupa_masses(N); m, kind = evolve(mi)
    pirel = 1 / dl - 1 / ds
    thetaE = np.sqrt(np.clip(KAPPA * m * pirel, 0, None))
    tE = np.maximum(thetaE / np.maximum(mu, 1e-3) * 365.25, 1e-6)
    piE = pirel / np.maximum(thetaE, 1e-9)
    w = np.where(ok, rho_l * dl ** 2 * thetaE * mu * ws, 0.0)
    return pd.DataFrame(dict(dl=dl, ds=ds, m=m, mi=mi, kind=kind, thetaE=thetaE, tE=tE, piE=piE, mu=mu, w=w, comp_l=cl))


def lens_mag(s, ag_src):
    """Apparent G of the lens if luminous (stars, white dwarfs); NaN for dark remnants and brown dwarfs."""
    mg = np.full(len(s), np.nan)
    st = s.kind.values == "star"; mg[st] = np.interp(s.m.values[st], MS_M, MS_G)
    mg[s.kind.values == "white dwarf"] = WD_MG
    ag = ag_src * np.clip(s.dl.values / s.ds.values, 0, 1) if np.isfinite(ag_src) else 0.7 * s.dl.values
    return mg + 5 * np.log10(s.dl.values * 100) + ag


def posterior(s, tE, tE_err, thetaE=None, thetaE_err=None, piE=None, piE_err=None, g_limit=None, ag_src=np.nan):
    w = s.w.values * np.exp(-0.5 * ((np.log(s.tE.values) - np.log(tE)) / (tE_err / tE)) ** 2)
    if thetaE is not None and np.isfinite(thetaE): w *= np.exp(-0.5 * ((s.thetaE.values - thetaE) / thetaE_err) ** 2)
    if piE is not None and np.isfinite(piE): w *= np.exp(-0.5 * ((s.piE.values - piE) / piE_err) ** 2)
    if g_limit is not None and np.isfinite(g_limit):
        gl = lens_mag(s, ag_src)
        w *= np.where(np.isnan(gl), 1.0, 1 / (1 + np.exp(-(gl - g_limit) / 0.3)))  # soft: lens fainter than limit
    w = w / w.sum()
    q = lambda v, p: float(np.interp(p, np.cumsum(w[np.argsort(v)]), np.sort(v)))
    kinds = pd.Series(w).groupby(s.kind.values).sum()
    return dict(M_med=q(s.m.values, .5), M_lo=q(s.m.values, .16), M_hi=q(s.m.values, .84),
                DL_med=q(s.dl.values, .5), DL_lo=q(s.dl.values, .16), DL_hi=q(s.dl.values, .84),
                p_star=kinds.get("star", 0), p_bd=kinds.get("brown dwarf", 0), p_wd=kinds.get("white dwarf", 0),
                p_ns=kinds.get("neutron star", 0), p_bh=kinds.get("black hole", 0), n_eff=1 / np.sum(w ** 2))


def sanity():
    print("Synthetic checks (expect: bulge tE 20 d -> M ~ 0.3; long tE ~300 d raises remnant odds):")
    s = simulate(1.0, -3.0)
    print("bulge prior tE median (d):", round(float(np.median(np.repeat(s.tE.values, 1)[np.argsort(s.w.values)][-50000:])), 1))
    for tE in (5, 20, 60, 150, 300):
        p = posterior(s, tE, 0.1 * tE)
        print(f"  bulge l=1 b=-3, tE={tE:>3} d: M {p['M_med']:.2f} ({p['M_lo']:.2f}-{p['M_hi']:.2f}) Msun, DL {p['DL_med']:.1f} kpc, "
              f"P(star) {p['p_star']:.2f} WD {p['p_wd']:.2f} NS {p['p_ns']:.2f} BH {p['p_bh']:.3f}")
    s = simulate(60.0, 1.0, d_src=5.0, d_src_err=1.0)
    for tE in (30, 100, 300):
        p = posterior(s, tE, 0.1 * tE)
        print(f"  disk l=60 b=1 Ds=5, tE={tE:>3} d: M {p['M_med']:.2f} ({p['M_lo']:.2f}-{p['M_hi']:.2f}), DL {p['DL_med']:.1f}, "
              f"P(star) {p['p_star']:.2f} WD {p['p_wd']:.2f} NS {p['p_ns']:.2f} BH {p['p_bh']:.3f}")


def main():
    t = pd.read_csv(ROOT / "data" / "ml_shortlist.csv"); t = t[t.bucket.isin(["A", "alerted"])]
    dos = pd.read_parquet(E / "dossier.parquet").set_index("source_id")
    al = pd.read_parquet(E / "astrolens.parquet").set_index("source_id")
    pf = pd.read_parquet(E / "piefit.parquet").set_index("source_id")
    gate = pd.read_parquet(E / "piefit_gate.parquet").set_index("source_id") if (E / "piefit_gate.parquet").exists() else None
    rows = []
    for r in t.itertuples():
        sid = r.source_id
        d = dos.loc[sid] if sid in dos.index else None
        ds = d.d_src_kpc if d is not None else np.nan
        dserr = (d.d_src_kpc / d.parallax_over_error if d.d_src_from == "parallax" else
                 0.5 * (d.distance_gspphot_upper - d.distance_gspphot_lower) / 1000) if d is not None and np.isfinite(ds) else np.nan
        s = simulate(r.l, r.b, ds if np.isfinite(ds) else None, dserr)
        # tE: the parallax fit's when it passes its gate, else the photometric one; 20% floor (blending degeneracy)
        # pi_E counts only when it beats its own worst null trial, an injected pi_E comes back within 30%,
        # and it is measured at 3 sigma
        g_ = gate.loc[sid] if gate is not None and sid in gate.index else None
        use_pie = (g_ is not None and g_.dchi2_par > g_.null_dchi2_max and abs(g_.inj_piE_med / g_.inj_piE_true - 1) < 0.3
                   and pf.loc[sid].piE / pf.loc[sid].piE_err > 3)
        # tE: parallax fit when pi_E is measured, else the joint no-parallax fit of every survey (blending per
        # dataset); Gaia-only events keep a wide error because source blending and tE trade off
        # Blending and tE trade off, so bracket tE: the no-blend fit (fs = 1, shortest) and the joint fit with
        # free blending per dataset (longest, capped at 1000 d), and spread the likelihood over the bracket.
        f_ = pf.loc[sid]
        lo = r.tE_phys if pd.notna(r.tE_phys) else r.tE
        hi = min(f_.tE if use_pie else f_.tE_nopar, 1000.0)
        lo, hi = min(lo, hi), max(lo, hi)
        tE = float(np.sqrt(lo * hi))
        tE_frac = max(0.2, 0.5 * np.log(hi / lo)) + (0.0 if f_.n_sets > 1 else 0.3)
        tE_robust = hi / lo < 1.5
        th = al.loc[sid] if sid in al.index else None
        # every astrometric measurement is used, detected or not: a small theta_E with a small error rules out
        # nearby massive lenses. Divided by 1.25, the bias found against Gaia's own theta_E values.
        # Skipped when the source fraction is below 0.2: theta_E then scales as ~1/fs and fs is poorly known.
        th_ok = (th is not None and np.isfinite(th.theta_E) and np.isfinite(th.theta_E_err) and th.theta_E_err < 3
                 and (th.get("fs_used", 1.0) >= 0.2 or (pf.loc[sid].n_sets > 1 and th.get("fs_used", 1.0) >= 0.1)))
        p = posterior(s, tE, tE_frac * tE,
                      thetaE=th.theta_E / 1.25 if th_ok else None, thetaE_err=th.theta_E_err if th_ok else None,
                      piE=pf.loc[sid].piE if use_pie else None, piE_err=pf.loc[sid].piE_err if use_pie else None,
                      g_limit=r.phot_g_mean_mag, ag_src=d.ag if d is not None else np.nan)
        rows.append(dict(source_id=sid, bucket=r.bucket, l=r.l, b=r.b, G=r.phot_g_mean_mag, tE=tE, tE_lo=lo, tE_hi=hi, tE_robust=tE_robust, d_src=ds,
                         thetaE_used=th.theta_E / 1.25 if th_ok else np.nan, piE_used=pf.loc[sid].piE if use_pie else np.nan, **p))
        x = rows[-1]
        print(f"{sid} tE={tE:.0f} Ds={ds:.1f} thE={x['thetaE_used']:.2f} piE={x['piE_used']:.2f}: M {p['M_med']:.2f} "
              f"({p['M_lo']:.2f}-{p['M_hi']:.2f}) DL {p['DL_med']:.1f} | star {p['p_star']:.2f} BD {p['p_bd']:.2f} WD {p['p_wd']:.2f} "
              f"NS {p['p_ns']:.2f} BH {p['p_bh']:.3f}", flush=True)
    o = pd.DataFrame(rows); o.to_parquet(E / "galmodel.parquet")


if __name__ == "__main__":
    sanity() if len(sys.argv) > 1 and sys.argv[1] == "sanity" else main()
