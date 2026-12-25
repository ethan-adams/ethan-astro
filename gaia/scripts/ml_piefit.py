"""Microlens parallax: Earth's orbit warps a long event's light curve. Fitting that warp gives
the parallax vector pi_E = (pi_EN, pi_EE), which ties the lens mass to its distance:
    M = theta_E / (kappa * pi_E),   pi_rel = theta_E * pi_E,   kappa = 8.144 mas / Msun

Model (Gould 2004 geocentric frame): with the Sun's projected position q(t) (AU, north/east)
and dq = q(t) - q(t0) - (t - t0) q'(t0),
    tau  = (t - t0)/tE + pi_E . dq
    beta = u0 + pi_E x dq
Every dataset (Gaia G; each ZTF band and field id; each ASAS-SN band) has its own source and
blend flux, solved linearly. Errors in each dataset are rescaled so its chi2/dof = 1 in the
no-parallax fit. Gaia observes from L2 (1.01 AU); treated as Earth.

Usage: ml_piefit.py candidates     (fits tiers A and alerted from data/ml_shortlist.csv)
       ml_piefit.py known [N]      (Gaia's own events with pi_E S/N > 3, Gaia G only: a gate)"""
import sys
from pathlib import Path
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent)); sys.path.insert(0, str(HERE))
import numpy as np, pandas as pd
from scipy.optimize import least_squares
from parallax import gaia, microlens

ROOT = gaia.ROOT.parent
DATA = ROOT / "data"


def sun_projection(ra, dec, mjd):
    """Sun's position relative to Earth projected on the sky at (ra, dec): north and east, AU."""
    from astropy.coordinates import get_body_barycentric
    from astropy.time import Time
    e = get_body_barycentric("earth", Time(mjd, format="mjd", scale="tdb")).xyz.to("au").value  # (3, n)
    a, d = np.radians(ra), np.radians(dec)
    east = np.array([-np.sin(a), np.cos(a), 0.0])
    north = np.array([-np.sin(d) * np.cos(a), -np.sin(d) * np.sin(a), np.cos(d)])
    s = -e  # Sun relative to Earth (barycentre ~ Sun)
    return north @ s, east @ s


class Event:
    def __init__(self, ra, dec, sets, t0_ref):
        self.sets = sets  # list of (name, t, f, e)
        self.t0_ref = t0_ref
        tt = np.concatenate([s[1] for s in sets])
        grid = np.linspace(tt.min() - 5, tt.max() + 5, 4000)
        qn, qe = sun_projection(ra, dec, grid)
        h = 1.0
        qn0, qe0 = np.interp([t0_ref - h, t0_ref, t0_ref + h], grid, qn), np.interp([t0_ref - h, t0_ref, t0_ref + h], grid, qe)
        dn, de = (qn0[2] - qn0[0]) / (2 * h), (qe0[2] - qe0[0]) / (2 * h)
        self.dq = []
        for _, t, _, _ in sets:
            self.dq.append((np.interp(t, grid, qn) - qn0[1] - (t - t0_ref) * dn, np.interp(t, grid, qe) - qe0[1] - (t - t0_ref) * de))

    def resid(self, p, parallax=True, scale=None):
        t0, u0, ltE, pn, pe = p if parallax else (*p, 0.0, 0.0)
        tE = np.exp(ltE)
        out = []
        for k, ((_, t, f, e), (qn, qe)) in enumerate(zip(self.sets, self.dq)):
            tau = (t - t0) / tE + pn * qn + pe * qe
            beta = u0 + pn * qe - pe * qn
            A = microlens.magnification(np.hypot(tau, beta))
            w = 1.0 / (e * (scale[k] if scale is not None else 1.0))
            X = np.column_stack([A, np.ones_like(A)]) * w[:, None]
            try:
                c, *_ = np.linalg.lstsq(X, f * w, rcond=None)
            except np.linalg.LinAlgError:
                c = np.array([np.median(f), 0.0])
            out.append((f - (c[0] * A + c[1])) * w)
        return np.concatenate(out)


def fit(ev, t0, u0, tE):
    best0 = None
    for su in (1, -1):
        x0 = [t0, su * min(max(abs(u0), 0.05), 2.9), np.clip(np.log(tE), 0.1, 7.9)]
        r = least_squares(lambda p: ev.resid(p, False), x0, bounds=([t0 - 500, -3, 0], [t0 + 500, 3, 8]), method="trf")
        if best0 is None or r.cost < best0.cost: best0 = r
    # rescale each dataset to chi2/dof = 1 at the no-parallax solution
    res = ev.resid(best0.x, False); i = 0; scale = []
    for (_, t, _, _) in ev.sets:
        n = len(t); scale.append(max(np.sqrt(np.sum(res[i:i + n] ** 2) / max(n - 2, 1)), 1.0)); i += n
    chi0 = np.sum(ev.resid(best0.x, False, scale) ** 2)
    best = None
    for su in (1, -1):
        for pn0, pe0 in [(0, 0), (0.3, 0), (0, 0.3), (-0.3, 0), (0, -0.3), (1, 1), (-1, 1)]:
            x0 = [best0.x[0], su * max(abs(best0.x[1]), 1e-3), best0.x[2], pn0, pe0]
            r = least_squares(lambda p: ev.resid(p, True, scale), x0, method="trf",
                              bounds=([best0.x[0] - 500, -3, 0, -5, -5], [best0.x[0] + 500, 3, 8, 5, 5]))
            if best is None or r.cost < best.cost: best = r
    J = best.jac
    try:
        cov = np.linalg.inv(J.T @ J)
    except np.linalg.LinAlgError:
        cov = np.full((5, 5), np.nan)
    chi1 = 2 * best.cost
    t0f, u0f, ltE, pn, pe = best.x
    sn, se = np.sqrt(np.abs(np.diag(cov)))[3:5]
    return dict(t0=t0f, u0=u0f, tE=np.exp(ltE), piEN=pn, piEE=pe, piEN_err=sn, piEE_err=se, piE=np.hypot(pn, pe),
                piE_err=np.hypot(pn * sn, pe * se) / max(np.hypot(pn, pe), 1e-9), dchi2_par=chi0 - chi1,
                n=sum(len(s[1]) for s in ev.sets), sets=",".join(s[0] for s in ev.sets))


def gaia_set(lc):
    t, f, e = lc["g"]
    return ("gaia_G", t + 55197.0, f, e)


def candidate_sets(r, file):
    import ext_ztf, ext_asassn
    stem = file.replace("data/", "").replace("/", "__").replace(".parquet", "")
    lc = pd.read_parquet(DATA / "ml_scan" / f"{stem}.lc.parquet"); s = lc[lc.source_id == r.source_id]
    sets = [gaia_set(microlens.clean(microlens.from_columns({c: s[c].to_numpy(float) for c in s.columns if c != "source_id"})))]
    z = ext_ztf.load(r.source_id, r.ra, r.dec)
    if z is not None and len(z):
        for (b, oid), d in z.groupby(["filtercode", "oid"]):
            if len(d) < 20 or np.median(d.mag) < 12.5: continue
            f = 10 ** (-0.4 * (d.mag.to_numpy() - 20)); e = f * 0.921 * d.magerr.to_numpy()
            sets.append((f"ztf_{b}_{oid}", d.mjd.to_numpy(float), f, e))
    pth = DATA / "ext" / "asassn" / str(r.source_id) / "lc.csv"
    if pth.exists():
        try:
            a = ext_asassn.read_lc(pth); a = a[(a.quality == 0) & (a.flux > 0)]
            for b, d in a.groupby("band"):
                if len(d) < 20: continue
                sets.append((f"asassn_{b}", d.mjd.to_numpy(float), d.flux.to_numpy(float), d.flux_err.to_numpy(float)))
        except Exception:
            pass
    return sets


def run_known(n):
    k = pd.read_parquet(gaia.ROOT / "data" / "ml_known.parquet")
    pe = np.hypot(k.paczynski2_parallax_north, k.paczynski2_parallax_east)
    pe_err = np.hypot(k.paczynski2_parallax_north_error, k.paczynski2_parallax_east_error)
    k = k.assign(piE_gaia=pe, piE_gaia_err=pe_err)[pe / pe_err > 3].sort_values("piE_gaia_err").head(n)
    rows = []
    for r in k.itertuples():
        p = gaia.epoch_path(int(r.source_id), "EPOCH_PHOTOMETRY")
        if not p.exists(): continue
        lc = microlens.clean(microlens.load_votable(p))
        ev = Event(r.ra, r.dec, [gaia_set(lc)], r.paczynski0_tmax + 55197.0)
        o = fit(ev, r.paczynski0_tmax + 55197.0, r.paczynski0_u0, r.paczynski0_te)
        rows.append(dict(source_id=r.source_id, piE_gaia=r.piE_gaia, piE_gaia_err=r.piE_gaia_err,
                         piEN_gaia=r.paczynski2_parallax_north, piEE_gaia=r.paczynski2_parallax_east, **o))
        print(f"{r.source_id}: Gaia piE {r.piE_gaia:.3f}+-{r.piE_gaia_err:.3f}  ours {o['piE']:.3f}+-{o['piE_err']:.3f}  "
              f"(N {o['piEN']:.2f} vs {r.paczynski2_parallax_north:.2f}, E {o['piEE']:.2f} vs {r.paczynski2_parallax_east:.2f})", flush=True)
    d = pd.DataFrame(rows); d.to_parquet(gaia.ROOT / "results" / "ml_piefit_known.parquet")
    ratio = d.piE / d.piE_gaia
    print(f"\nratio ours/Gaia: median {ratio.median():.2f}, within 30%: {(np.abs(ratio - 1) < .3).mean():.2f} of {len(d)}")


def run_candidates():
    t = pd.read_csv(DATA / "ml_shortlist.csv"); t = t[t.bucket.isin(["A", "alerted"])]
    v = pd.read_parquet(DATA / "ml_vet_sofar.parquet")[["source_id", "file"]]
    t = t.merge(v, on="source_id", how="left")
    rows = []
    for r in t.itertuples():
        sets = candidate_sets(r, r.file)
        tE, u0 = (r.tE_phys, r.u0_phys) if r.u0 > 2 and pd.notna(r.tE_phys) else (r.tE, r.u0)
        ev = Event(r.ra, r.dec, sets, r.t0_mjd)
        try:
            o = fit(ev, r.t0_mjd, u0, tE)
        except Exception as ex:
            print(r.source_id, "fit failed", ex); continue
        rows.append(dict(source_id=r.source_id, bucket=r.bucket, G=r.phot_g_mean_mag, n_sets=len(sets), **o))
        print(f"{r.source_id} {r.bucket} tE={o['tE']:.0f} piE={o['piE']:.3f}+-{o['piE_err']:.3f} dchi2={o['dchi2_par']:.1f} sets={len(sets)}", flush=True)
    d = pd.DataFrame(rows); d.to_parquet(DATA / "ext" / "piefit.parquet")
    print(d.sort_values("dchi2_par", ascending=False).round(3).to_string(index=False))


if __name__ == "__main__":
    if sys.argv[1] == "known":
        run_known(int(sys.argv[2]) if len(sys.argv) > 2 else 40)
    else:
        run_candidates()
