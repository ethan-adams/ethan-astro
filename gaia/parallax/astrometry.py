"""Independent fits to Gaia DR4 epoch astrometry: single star and single Keplerian orbit.

The along-scan (AL) abscissa model is DR4 documentation Eq. 4.144 (see
docs/methods/epoch-astrometry.md for sources and conventions):

    w = s*da + c*dd + (pf + s*t*pmra + c*t*pmdec) ... (5-parameter part)
        + X(E)*(c*A + s*B) + Y(E)*(c*F + s*G)          (Thiele-Innes orbit)

with s = sin(psi), c = cos(psi), psi = scan_pos_angle (position angle of +w, from North
through East), pf = parallax_factor_al, t = barycentric time in Julian years from J2017.5,
X = cos E - e, Y = sqrt(1-e^2) sin E, and E the eccentric anomaly of mean anomaly
M = 2*pi*(t - T)/P. The orbit is the photocentre orbit; A, B, F, G are in mas.

Data flow:
    load_ccd_table(source_id)  -> tidy per-CCD DataFrame (one row per CCD crossing)
    select(df, mode)           -> CCD rows kept ('agis' = used_by_agis_al, 'nss' = DR4 NSS recipe)
    bin_transits(df)           -> one row per transit (weighted mean, as DR4 NSS did)
    to_epochs(df)              -> Epochs arrays for the fitters
    fit_single(ep)             -> 5-parameter fit with a fitted jitter term
    fit_orbit(ep)              -> grid over (P, e, T) + nonlinear refinement + full covariance

All times are TCB. Angles in the public API are degrees; internally radians.
"""
from __future__ import annotations

import warnings
from dataclasses import dataclass, field, replace
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import least_squares, minimize_scalar

from parallax import gaia

J2010_JD = 2455197.5  # origin of obs_time_tcb (ns), TCB
J2017_5_JD = 2457936.875  # DR4 reference epoch, TCB
DAY_NS = 86400e9
YEAR_D = 365.25
NSS_TIME_CUT_NS = 154999999999813535  # DR4 NSS 'TransitObmtFilter' (29 Nov 2014)
A_U = 4.740470446  # km/s per (au/yr)
MAS = np.pi / 180 / 3600e3
PARAMS5 = ["dra", "ddec", "parallax", "pmra", "pmdec"]
PARAMS_TI = ["A", "B", "F", "G"]


# ---------------------------------------------------------------------------------------
# Loading and selection
# ---------------------------------------------------------------------------------------


def _arr(x, n):
    a = np.ma.filled(np.ma.asarray(x, dtype=float), np.nan)
    if a.size < n:  # row-4 transits have 9 entries in some arrays
        a = np.concatenate([a, np.full(n - a.size, np.nan)])
    return a


def load_ccd_table(source: int | str | Path) -> tuple[pd.DataFrame, dict]:
    """Expand one source's DR4 epoch_astrometry VOTable into a tidy per-CCD table.

    Each transit row holds 10-element arrays: index 0 is the sky mapper (SM) CCD and
    1..9 are AF1..AF9. Returns (df, meta) where meta has source_id, ra0, dec0 (deg).
    """
    path = Path(source) if isinstance(source, (str, Path)) and Path(str(source)).exists() else gaia.epoch_path(int(source))
    if not path.exists():
        path = gaia.epoch([int(source)])[int(source)]
    t, params = gaia.read_epoch(path)
    meta = {
        "source_id": int(params["source_id"]),
        "ra0": float(params["ra0"]),
        "dec0": float(params["dec0"]),
        "path": str(path),
    }
    rows = []
    for j, r in enumerate(t):
        n = 10
        tt = np.ma.filled(np.ma.asarray(r["obs_time_tcb"], dtype=np.int64), -1)
        if tt.size < n:
            tt = np.concatenate([tt, np.full(n - tt.size, -1, dtype=np.int64)])
        used = np.ma.filled(np.ma.asarray(r["used_by_agis_al"], dtype=bool), False)
        if used.size < n:
            used = np.concatenate([used, np.zeros(n - used.size, bool)])
        flags = np.ma.filled(np.ma.asarray(r["ccd_proc_flags"], dtype=np.int64), -1)
        if flags.size < n:
            flags = np.concatenate([flags, np.full(n - flags.size, -1, dtype=np.int64)])
        d = pd.DataFrame(
            {
                "transit": j,
                "transit_id": int(r["transit_id"]),
                "ccd": np.arange(n),
                "obs_time_tcb": tt,
                "scan_pos_angle": _arr(r["scan_pos_angle"], n),
                "centroid_pos_al": _arr(r["centroid_pos_al"], n),
                "centroid_pos_error_al": _arr(r["centroid_pos_error_al"], n),
                "colour_factor_al": _arr(r["colour_factor_al"], n),
                "used_by_agis_al": used,
                "ccd_proc_flags": flags,
            }
        )
        for col in [
            "obs_time_bary_corr",
            "parallax_factor_al",
            "agis_source_excess_noise",
            "nu_eff_used_in_astrometry",
            "g_mag",
            "g_class",
            "blended",
            "multipeak",
        ]:
            v = r[col]
            d[col] = np.nan if np.ma.is_masked(v) else v
        rows.append(d)
    with warnings.catch_warnings():  # all-NaN columns in some transits are expected
        warnings.simplefilter("ignore", FutureWarning)
        df = pd.concat(rows, ignore_index=True)
    df = df[df.obs_time_tcb > 0].reset_index(drop=True)
    # Barycentric time t_B = obs_time_tcb + obs_time_bary_corr (DR4 Eq. 4.144 / Sect. 4.5.1),
    # expressed in days and Julian years from J2017.5.
    tb_days = (df.obs_time_tcb.to_numpy(np.float64) + df.obs_time_bary_corr.to_numpy()) / DAY_NS
    df["t_days"] = tb_days + (J2010_JD - J2017_5_JD)
    df["t_yr"] = df.t_days / YEAR_D
    return df, meta


def select(df: pd.DataFrame, mode: str = "agis") -> pd.DataFrame:
    """Keep the CCD observations a fit should use.

    mode='agis': AF CCDs flagged used_by_agis_al (the rows AGIS-DR4 itself used).
    mode='nss' : the reproducible parts of the DR4 NSS pre-processing recipe (Sect. 11.1.3.1):
                 AF only, finite values, not blended, after the Nov-2014 time cut,
                 ccd_proc_flags in {0, 8192}, then per-transit 3-sigma MAD clipping with at
                 least 5 CCDs before and after (done in bin_transits).
    """
    ok = (df.ccd >= 1) & np.isfinite(df[["centroid_pos_al", "centroid_pos_error_al", "scan_pos_angle", "parallax_factor_al", "t_days"]]).all(axis=1)
    ok &= df.centroid_pos_error_al > 0
    ok &= df.centroid_pos_al.abs() < 1e6  # DR4 docs: a few centroids are wildly off-window
    if mode not in ("agis", "nss", "nss+agis"):
        raise ValueError(mode)
    if mode in ("agis", "nss+agis"):
        ok &= df.used_by_agis_al
    if mode in ("nss", "nss+agis"):
        ok &= df.blended.fillna(False).astype(bool) == False  # noqa: E712
        ok &= df.obs_time_tcb > NSS_TIME_CUT_NS
        ok &= df.ccd_proc_flags.isin([0, 8192])
        # Calibration Faint Star transits are rejected. Docs: "(to reproduce: g_class > 1 or
        # g_mag <= 13.3)" is the KEEP rule. DR4 window classes run 0-3 (0/1 bright 2-D windows,
        # 2 for G~13-16, 3 fainter), so this drops faint stars observed with bright windows.
        ok &= (df.g_class > 1) | (df.g_mag <= 13.3)
    out = df[ok].copy()
    out.attrs["mode"] = mode
    return out


def _mad_clip(g: pd.DataFrame) -> pd.DataFrame:
    if len(g) < 5:
        return g.iloc[0:0]
    med = g.centroid_pos_al.median()
    sig = 1.4826 * (g.centroid_pos_al - med).abs().median()
    if sig > 0:
        g = g[(g.centroid_pos_al - med).abs() <= 3 * sig]
    return g if len(g) >= 5 else g.iloc[0:0]


def bin_transits(df: pd.DataFrame, *, clip: bool | None = None, tuwe: bool | None = None) -> pd.DataFrame:
    """Collapse CCD rows into one weighted-mean position per transit (DR4 NSS Sect. 11.1.3.1 step 6).

    w_bar = sum(w_i x_i)/W, sigma = 1/sqrt(W), t_bar = weighted mean time, psi = atan2 of
    weighted mean sin/cos. For mode 'nss' (default from df.attrs) also applies the 3-sigma
    MAD clip and the TUWE inflation (Sect. 11.1.3.2; applied when TUWE > 1.1).
    Columns kept: transit, t_days, t_yr, psi_deg, pf, w, sigma, n_ccd, chi2_within.
    """
    nss = df.attrs.get("mode", "").startswith("nss")
    clip = nss if clip is None else clip
    tuwe = nss if tuwe is None else tuwe
    if clip:
        keep = df.groupby("transit", group_keys=False)[df.columns.tolist()].apply(_mad_clip).index
        df = df.loc[keep]
    wt = 1.0 / df.centroid_pos_error_al**2
    d = df.assign(wt=wt, wx=wt * df.centroid_pos_al, wtt=wt * df.t_days,
                  ws=wt * np.sin(np.radians(df.scan_pos_angle)), wc=wt * np.cos(np.radians(df.scan_pos_angle)))
    g = d.groupby("transit")
    out = pd.DataFrame(
        {
            "W": g.wt.sum(),
            "w": g.wx.sum() / g.wt.sum(),
            "t_days": g.wtt.sum() / g.wt.sum(),
            "psi_deg": np.degrees(np.arctan2(g.ws.sum(), g.wc.sum())),
            "pf": g.parallax_factor_al.first(),
            "n_ccd": g.size(),
        }
    )
    out["sigma"] = 1.0 / np.sqrt(out.W)
    out["t_yr"] = out.t_days / YEAR_D
    # Within-transit normalized residuals: TUWE (robust, MAD-based, with sqrt(N/(N-1))).
    m = d.merge(out[["w"]].rename(columns={"w": "wbar"}), left_on="transit", right_index=True)
    nn = m.groupby("transit").transit.transform("size")
    tij = (m.centroid_pos_al - m.wbar) / m.centroid_pos_error_al * np.sqrt(nn / (nn - 1).clip(lower=1))
    out["chi2_within"] = (((m.centroid_pos_al - m.wbar) / m.centroid_pos_error_al) ** 2).groupby(m.transit).sum()
    tuwe_val = float(1.4826 * np.median(np.abs(tij))) if len(tij) else np.nan
    out.attrs["tuwe"] = tuwe_val
    if tuwe and tuwe_val > 1.1:
        out["sigma"] *= tuwe_val
    if nss:  # TransitTooCloseObmtFilter: drop both transits of a pair closer than FoV separation - 0.1 h
        tt = out.t_days.to_numpy()
        o = np.argsort(tt)
        gap = np.diff(tt[o]) * 24.0
        bad = np.zeros(len(tt), bool)
        close = gap < (106.5 / 360 * 6.0 - 0.1)
        bad[o[:-1][close]] = True
        bad[o[1:][close]] = True
        out = out[~bad]
    return out.drop(columns="W").reset_index()


@dataclass
class Epochs:
    """Arrays a fitter needs. t_days / t_yr are barycentric, relative to J2017.5."""

    t_days: np.ndarray
    psi: np.ndarray  # radians
    pf: np.ndarray
    w: np.ndarray  # mas
    sigma: np.ndarray  # mas
    meta: dict = field(default_factory=dict)

    @property
    def t_yr(self) -> np.ndarray:
        return self.t_days / YEAR_D

    def __len__(self) -> int:
        return len(self.w)

    def with_w(self, w: np.ndarray) -> "Epochs":
        return replace(self, w=np.asarray(w, float))


def to_epochs(df: pd.DataFrame, meta: dict | None = None, *, extra_noise: float = 0.0) -> Epochs:
    """Turn a per-CCD (select) or per-transit (bin_transits) table into Epochs."""
    if "psi_deg" in df:
        psi, sig, w = np.radians(df.psi_deg.to_numpy()), df.sigma.to_numpy(), df.w.to_numpy()
        pf = df.pf.to_numpy()
    else:
        psi, sig, w = np.radians(df.scan_pos_angle.to_numpy()), df.centroid_pos_error_al.to_numpy(), df.centroid_pos_al.to_numpy()
        pf = df.parallax_factor_al.to_numpy()
    sig = np.sqrt(sig**2 + extra_noise**2)
    return Epochs(df.t_days.to_numpy(float), psi, pf.astype(float), w.astype(float), sig.astype(float), dict(meta or {}))


def load_epochs(source_id: int, mode: str = "agis", binned: bool = True) -> tuple[Epochs, pd.DataFrame]:
    """Convenience: load -> select -> (bin) -> Epochs. Returns (epochs, table used)."""
    df, meta = load_ccd_table(source_id)
    sel = select(df, mode)
    tab = bin_transits(sel) if binned else sel
    meta = dict(meta, mode=mode, binned=binned, tuwe=tab.attrs.get("tuwe"))
    return to_epochs(tab, meta), tab


def radial_proper_motion(rv_kms: float, parallax_mas: float) -> float:
    """mu_r in 1/yr (DR4 NSS Eq. 11.1): rv * parallax(rad) / A_u."""
    if not np.isfinite(rv_kms) or not np.isfinite(parallax_mas):
        return 0.0
    return rv_kms * parallax_mas * MAS / A_U


# ---------------------------------------------------------------------------------------
# Models
# ---------------------------------------------------------------------------------------


def design_5p(ep: Epochs, mu_r: float = 0.0) -> np.ndarray:
    """Columns d w / d (dra*, ddec, parallax, pmra*, pmdec). Perspective acceleration (NSS Eq.
    11.2) enters as a factor (1 - mu_r t) on the parallax and proper-motion partials."""
    s, c, t = np.sin(ep.psi), np.cos(ep.psi), ep.t_yr
    k = 1.0 - mu_r * t
    return np.column_stack([s, c, ep.pf * k, s * t * k, c * t * k])


def kepler_E(M: np.ndarray, e: np.ndarray | float) -> np.ndarray:
    """Solve Kepler's equation E - e sin E = M (vectorised Newton, e < 1)."""
    M = np.asarray(M, float)
    e = np.asarray(e, float)
    E = M + 0.85 * e * np.sign(np.sin(M))  # Danby's starting value: robust for all e < 1
    for _ in range(50):  # Halley iterations
        se, ce = np.sin(E), np.cos(E)
        f = E - e * se - M
        f1 = 1 - e * ce
        f2 = e * se
        dE = f / (f1 - 0.5 * f * f2 / f1)
        E = E - dE
        if np.all(np.abs(dE) < 1e-13):
            break
    return E


def xy_elliptic(t_days: np.ndarray, P: float, e: float, T: float) -> tuple[np.ndarray, np.ndarray]:
    """Elliptical rectangular coordinates X = cos E - e, Y = sqrt(1-e^2) sin E.
    T is the periastron time in days relative to J2017.5 (same zero as t_days)."""
    M = 2 * np.pi * (t_days - T) / P
    E = kepler_E(np.mod(M, 2 * np.pi), e)
    return np.cos(E) - e, np.sqrt(1 - e**2) * np.sin(E)


def design_orbit(ep: Epochs, P: float, e: float, T: float) -> np.ndarray:
    """Columns d w / d (A, B, F, G): w_orb = X (c A + s B) + Y (c F + s G)."""
    X, Y = xy_elliptic(ep.t_days, P, e, T)
    s, c = np.sin(ep.psi), np.cos(ep.psi)
    return np.column_stack([c * X, s * X, c * Y, s * Y])


def orbit_offsets(t_days, P, e, T, A, B, F, G):
    """Photocentre offset on the sky (dra*, ddec) in mas: dra* = B X + G Y, ddec = A X + F Y."""
    X, Y = xy_elliptic(np.asarray(t_days, float), P, e, T)
    return B * X + G * Y, A * X + F * Y


def campbell_to_ti(a0, inc_deg, omega_deg, Omega_deg):
    """Thiele-Innes constants from Campbell elements (DR3/DR4 NSS convention)."""
    i, w, O = np.radians(inc_deg), np.radians(omega_deg), np.radians(Omega_deg)
    A = a0 * (np.cos(w) * np.cos(O) - np.sin(w) * np.sin(O) * np.cos(i))
    B = a0 * (np.cos(w) * np.sin(O) + np.sin(w) * np.cos(O) * np.cos(i))
    F = -a0 * (np.sin(w) * np.cos(O) + np.cos(w) * np.sin(O) * np.cos(i))
    G = -a0 * (np.sin(w) * np.sin(O) - np.cos(w) * np.cos(O) * np.cos(i))
    return A, B, F, G


def ti_to_campbell(A, B, F, G):
    """Campbell elements (a0 [mas], inc, omega, Omega [deg]) from Thiele-Innes constants.

    a0 from u = (A^2+B^2+F^2+G^2)/2, v = AG - BF, a0 = sqrt(u + sqrt((u+v)(u-v))).
    Omega is returned in [0, 180) with omega adjusted to match (the usual ambiguity).
    """
    A, B, F, G = (np.asarray(x, float) for x in (A, B, F, G))
    u = (A**2 + B**2 + F**2 + G**2) / 2
    v = A * G - B * F
    a0 = np.sqrt(u + np.sqrt(np.clip((u + v) * (u - v), 0, None)))
    wpO = np.arctan2(B - F, A + G)
    wmO = np.arctan2(-B - F, A - G)
    w = (wpO + wmO) / 2
    O = (wpO - wmO) / 2
    flip = O < 0  # O is in (-pi, pi); move it to [0, pi) and shift omega with it
    O = np.where(flip, O + np.pi, O)
    w = np.where(flip, w + np.pi, w)
    # (A-G)^2+(B+F)^2 = a0^2 (1-cos i)^2 and (A+G)^2+(B-F)^2 = a0^2 (1+cos i)^2,
    # so their ratio is tan^4(i/2).
    inc = 2 * np.arctan((((A - G) ** 2 + (B + F) ** 2) / ((A + G) ** 2 + (B - F) ** 2)) ** 0.25)
    return a0, np.degrees(inc), np.degrees(np.mod(w, 2 * np.pi)), np.degrees(O)


def wrap_T(T: float, P: float) -> float:
    """Periastron time folded into [-P/2, P/2) around J2017.5, as DR4 publishes it."""
    return (T + P / 2) % P - P / 2


# ---------------------------------------------------------------------------------------
# Weighted least squares with a fitted jitter term
# ---------------------------------------------------------------------------------------


def _wls(X: np.ndarray, y: np.ndarray, var: np.ndarray):
    w = 1.0 / var
    A = X.T @ (X * w[:, None])
    b = X.T @ (w * y)
    cov = np.linalg.inv(A)
    p = cov @ b
    r = y - X @ p
    return p, cov, r, float(np.sum(w * r**2)), A


def _lnl(r, var):
    return float(-0.5 * np.sum(r**2 / var + np.log(2 * np.pi * var)))


def fit_linear(X: np.ndarray, y: np.ndarray, sigma: np.ndarray, jitter: str | float | None = "reml"):
    """Weighted LS of y on X with variance sigma^2 + s^2.

    jitter: None/0 -> s = 0; float -> fixed s; 'ml' -> s maximizes the profile likelihood;
    'reml' -> s maximizes the restricted likelihood (adds 0.5 log det(X^T W X), which removes
    the ~k/n downward bias of the ML jitter estimate).
    Returns dict(p, cov, resid, chi2, jitter, lnl).
    """
    sigma = np.asarray(sigma, float)
    if jitter is None or isinstance(jitter, (int, float)):
        s = float(jitter or 0.0)
    else:
        def obj(ls):
            s2 = np.exp(2 * ls)
            var = sigma**2 + s2
            p, cov, r, chi2, A = _wls(X, y, var)
            val = -_lnl(r, var)
            if jitter == "reml":
                val += 0.5 * np.linalg.slogdet(A)[1]
            return val

        lo = np.log(1e-4 * np.median(sigma))
        hi = np.log(50 * (np.std(y) + np.median(sigma)))
        res = minimize_scalar(obj, bounds=(lo, hi), method="bounded", options={"xatol": 1e-4})
        s = float(np.exp(res.x))
        # Compare with s = 0 (the bounded search cannot reach exactly zero).
        if obj(lo) <= res.fun:
            s = 0.0
    var = sigma**2 + s**2
    p, cov, r, chi2, _ = _wls(X, y, var)
    return {"p": p, "cov": cov, "resid": r, "chi2": chi2, "jitter": s, "lnl": _lnl(r, var), "var": var}


@dataclass
class SingleFit:
    params: dict
    errors: dict
    cov: np.ndarray
    chi2: float
    n: int
    jitter: float
    lnl: float
    resid: np.ndarray
    mu_r: float = 0.0

    @property
    def k(self) -> int:
        return 5

    @property
    def uwe(self) -> float:
        return float(np.sqrt(self.chi2 / max(self.n - self.k, 1)))


def fit_single(ep: Epochs, *, jitter: str | float | None = "reml", mu_r: float = 0.0) -> SingleFit:
    """Five-parameter (position offset, parallax, proper motion) fit."""
    X = design_5p(ep, mu_r)
    f = fit_linear(X, ep.w, ep.sigma, jitter)
    err = np.sqrt(np.diag(f["cov"]))
    return SingleFit(dict(zip(PARAMS5, f["p"])), dict(zip(PARAMS5, err)), f["cov"], f["chi2"], len(ep),
                     f["jitter"], f["lnl"], f["resid"], mu_r)


# ---------------------------------------------------------------------------------------
# Orbit search
# ---------------------------------------------------------------------------------------


def frequency_grid(t_days: np.ndarray, pmin: float, pmax: float, oversample: float = 5.0) -> np.ndarray:
    """Periods (days) on a uniform frequency grid with step 1/(oversample * baseline)."""
    span = np.ptp(t_days)
    df = 1.0 / (oversample * span)
    f = np.arange(1.0 / pmax, 1.0 / pmin + df, df)
    return np.sort(1.0 / f)


def _combos(eccs, nphase):
    out = []
    for e in eccs:
        if e == 0:
            out.append((0.0, 0.0))
        else:
            out += [(float(e), k / nphase) for k in range(nphase)]
    return out


def orbit_grid_chi2(ep: Epochs, periods: np.ndarray, *, eccs=(0.0, 0.2, 0.4, 0.6, 0.8), nphase: int = 8,
                    var: np.ndarray | None = None, mu_r: float = 0.0, chunk: int = 4000):
    """chi2 of the best linear (5 astrometric + A,B,F,G) fit at every grid point (P, e, phase).

    T = phase * P. Uses a fixed variance vector (default sigma^2). Vectorised over the grid.
    Returns (chi2 [nP, ncombo], combos list of (e, phase)).
    """
    var = ep.sigma**2 if var is None else var
    sw = 1.0 / np.sqrt(var)
    X5 = design_5p(ep, mu_r) * sw[:, None]
    yw = ep.w * sw
    s, c = np.sin(ep.psi) * sw, np.cos(ep.psi) * sw
    combos = _combos(eccs, nphase)
    PP, CC = np.meshgrid(np.arange(len(periods)), np.arange(len(combos)), indexing="ij")
    PP, CC = PP.ravel(), CC.ravel()
    ecc = np.array([combos[k][0] for k in CC])
    pha = np.array([combos[k][1] for k in CC])
    P = periods[PP]
    out = np.empty(len(PP))
    yy = yw @ yw
    for i in range(0, len(PP), chunk):
        sl = slice(i, i + chunk)
        M = 2 * np.pi * (ep.t_days[None, :] / P[sl, None] - pha[sl, None])
        e = ecc[sl, None]
        E = kepler_E(np.mod(M, 2 * np.pi), e)
        Xk, Yk = np.cos(E) - e, np.sqrt(1 - e**2) * np.sin(E)
        Z = np.concatenate([np.broadcast_to(X5, (Xk.shape[0],) + X5.shape),
                            np.stack([c * Xk, s * Xk, c * Yk, s * Yk], axis=-1)], axis=-1)
        A = np.einsum("gni,gnj->gij", Z, Z)
        b = np.einsum("gni,n->gi", Z, yw)
        try:
            sol = np.linalg.solve(A, b[..., None])[..., 0]
        except np.linalg.LinAlgError:
            sol = np.array([np.linalg.lstsq(a, bb, rcond=None)[0] for a, bb in zip(A, b)])
        out[sl] = yy - np.einsum("gi,gi->g", b, sol)
    return out.reshape(len(periods), len(combos)), combos


@dataclass
class OrbitFit:
    params: dict  # dra, ddec, parallax, pmra, pmdec, A, B, F, G, P, e, T (+ derived)
    errors: dict
    cov: np.ndarray
    names: list
    chi2: float
    n: int
    jitter: float
    lnl: float
    resid: np.ndarray
    single: SingleFit
    periods: np.ndarray | None = None
    periodogram: np.ndarray | None = None  # chi2_single(var) - min chi2 over (e, phase) at each P
    candidates: list | None = None
    mu_r: float = 0.0

    @property
    def dlnl2(self) -> float:
        """Detection statistic: 2 (lnL_orbit - lnL_single), each with its own fitted jitter."""
        return 2.0 * (self.lnl - self.single.lnl)


def _model_orbit_full(ep, theta, mu_r):
    """Full model for theta = [5 astro, A, B, F, G, P, e, T]."""
    X5 = design_5p(ep, mu_r)
    Xo = design_orbit(ep, theta[9], theta[10], theta[11])
    return X5 @ theta[:5] + Xo @ theta[5:9]


def _varpro(ep, P, e, T, var, mu_r):
    X = np.column_stack([design_5p(ep, mu_r), design_orbit(ep, P, e, T)])
    p, cov, r, chi2, _ = _wls(X, ep.w, var)
    return p, r, chi2


def _refine(ep, P0, e0, T0, var, mu_r, pbounds):
    """Nonlinear least squares over (log P, e, T/P) with the 9 linear parameters projected out."""
    sw = 1.0 / np.sqrt(var)

    def res(q):
        P = np.exp(q[0])
        return _varpro(ep, P, q[1], q[2] * P, var, mu_r)[1] * sw

    lo = [np.log(pbounds[0]), 0.0, -np.inf]
    hi = [np.log(pbounds[1]), 0.97, np.inf]
    q0 = [np.clip(np.log(P0), lo[0] + 1e-9, hi[0] - 1e-9), min(max(e0, 1e-3), 0.95), T0 / P0]
    sol = least_squares(res, q0, bounds=(lo, hi), x_scale=[1e-3, 0.05, 0.02], xtol=1e-10, ftol=1e-10, max_nfev=400)
    P = float(np.exp(sol.x[0]))
    return P, float(sol.x[1]), float(sol.x[2] * P)


def _full_cov(ep, theta, var, mu_r):
    """Covariance of all 12 parameters from the Jacobian of the whitened residuals."""
    sw = 1.0 / np.sqrt(var)
    J = np.empty((len(ep), 12))
    J[:, :5] = design_5p(ep, mu_r) * sw[:, None]
    J[:, 5:9] = design_orbit(ep, theta[9], theta[10], theta[11]) * sw[:, None]
    for k, h in zip((9, 10, 11), (theta[9] * 1e-6, 1e-6, theta[9] * 1e-6)):
        tp, tm = theta.copy(), theta.copy()
        tp[k] += h
        tm[k] -= h
        if k == 10:
            tm[k] = max(tm[k], 0.0)
            h2 = tp[k] - tm[k]
        else:
            h2 = 2 * h
        J[:, k] = (_model_orbit_full(ep, tp, mu_r) - _model_orbit_full(ep, tm, mu_r)) * sw / h2
    JTJ = J.T @ J
    try:
        return np.linalg.inv(JTJ)
    except np.linalg.LinAlgError:
        return np.linalg.pinv(JTJ)


def _derived(theta, cov, n_mc=4000, rng=None):
    """a0, inclination, omega, Omega with Monte-Carlo errors from the TI covariance."""
    rng = np.random.default_rng(0) if rng is None else rng
    a0, inc, om, Om = ti_to_campbell(*theta[5:9])
    sub = cov[5:9, 5:9]
    # Linear propagation (what a published covariance gives; matches Gaia's a0 errors) ...
    g = np.zeros(4)
    for k in range(4):
        h = np.zeros(4)
        h[k] = 1e-7
        g[k] = (ti_to_campbell(*(theta[5:9] + h))[0] - ti_to_campbell(*(theta[5:9] - h))[0]) / 2e-7
    a0_lin = float(np.sqrt(max(g @ sub @ g, 0.0)))
    # ... and Monte Carlo, which is wider for weak orbits where a0 is non-Gaussian.
    try:
        draws = rng.multivariate_normal(theta[5:9], sub, size=n_mc, check_valid="ignore")
        d = ti_to_campbell(*draws.T)
        err = {"a0": float(np.std(d[0])), "a0_lin": a0_lin, "inc": float(np.std(d[1]))}
    except Exception:
        err = {"a0": np.nan, "a0_lin": a0_lin, "inc": np.nan}
    return {"a0": float(a0), "inc": float(inc), "omega": float(om), "Omega": float(Om)}, err


def _peaks(curve: np.ndarray, k: int) -> list[int]:
    """Indices of the k largest local maxima of a 1-D curve."""
    c = curve
    loc = np.where((c >= np.roll(c, 1)) & (c >= np.roll(c, -1)))[0]
    if len(loc) == 0:
        loc = np.array([int(np.argmax(c))])
    return list(loc[np.argsort(c[loc])[::-1][:k]])


def fit_orbit(ep: Epochs, *, pmin: float = 10.0, pmax: float = 4000.0, periods: np.ndarray | None = None,
              eccs=(0.0, 0.2, 0.4, 0.6, 0.8), nphase: int = 8, oversample: float = 5.0, n_candidates: int = 5,
              jitter: str | float | None = "reml", mu_r: float = 0.0, passes: int = 2) -> OrbitFit:
    """Single-Keplerian photocentre orbit + 5 astrometric parameters.

    1. 5-parameter fit (with jitter) -> starting noise level.
    2. Grid over (P, e, T) with the linear parameters solved exactly at every point.
    3. Nonlinear refinement of the best n_candidates distinct periods; keep the lowest chi2.
    4. Re-estimate the jitter for the orbit model; repeat 2-3 (passes times).
    5. Covariance of all 12 parameters from the Jacobian; a0/inclination errors by Monte Carlo.
    Periodogram: delta-chi2 (5-param minus orbit, best over e and phase) at each grid period,
    from the last pass.
    """
    single = fit_single(ep, jitter=jitter, mu_r=mu_r)
    if periods is None:
        periods = frequency_grid(ep.t_days, pmin, pmax, oversample)
    pb = (periods.min() / 1.2, periods.max() * 1.2)
    s = single.jitter
    best = None
    for _ in range(max(passes, 1)):
        var = ep.sigma**2 + s**2
        chi2g, combos = orbit_grid_chi2(ep, periods, eccs=eccs, nphase=nphase, var=var, mu_r=mu_r)
        chi2_5 = fit_linear(design_5p(ep, mu_r), ep.w, ep.sigma, s)["chi2"]
        pgram = chi2_5 - chi2g.min(axis=1)
        cands = []
        for ip in _peaks(pgram, n_candidates):
            kc = int(np.argmin(chi2g[ip]))
            e0, ph0 = combos[kc]
            P, e, T = _refine(ep, periods[ip], e0, ph0 * periods[ip], var, mu_r, pb)
            chi2 = _varpro(ep, P, e, T, var, mu_r)[2]
            cands.append((chi2, P, e, T, periods[ip]))
        cands.sort()
        _, P, e, T, _ = cands[0]
        X = np.column_stack([design_5p(ep, mu_r), design_orbit(ep, P, e, T)])
        f = fit_linear(X, ep.w, ep.sigma, jitter)
        best = (P, e, T, f, cands, pgram)
        if isinstance(jitter, str):
            s = f["jitter"]
        else:
            break
    P, e, T, f, cands, pgram = best
    theta = np.concatenate([f["p"], [P, e, T]])
    var = f["var"]
    cov = _full_cov(ep, theta, var, mu_r)
    names = PARAMS5 + PARAMS_TI + ["P", "e", "T"]
    err = np.sqrt(np.clip(np.diag(cov), 0, None))
    params = dict(zip(names, theta))
    params["T"] = wrap_T(T, P)
    errors = dict(zip(names, err))
    der, derr = _derived(theta, cov)
    params.update(der)
    errors.update(derr)
    return OrbitFit(params, errors, cov, names, f["chi2"], len(ep), f["jitter"], f["lnl"], f["resid"], single,
                    periods, pgram, [(c[1], c[2], wrap_T(c[3], c[1]), c[0]) for c in cands], mu_r)


# ---------------------------------------------------------------------------------------
# Simulation (for tests and injection-recovery)
# ---------------------------------------------------------------------------------------


def model_w(ep: Epochs, astro: dict, orbit: dict | None = None, mu_r: float = 0.0) -> np.ndarray:
    """Noise-free abscissa for 5 astrometric parameters (+ optional orbit dict with
    P, e, T and either A,B,F,G or a0, inc, omega, Omega)."""
    w = design_5p(ep, mu_r) @ np.array([astro.get(k, 0.0) for k in PARAMS5])
    if orbit:
        if "A" in orbit:
            ti = [orbit[k] for k in PARAMS_TI]
        else:
            ti = campbell_to_ti(orbit["a0"], orbit["inc"], orbit["omega"], orbit["Omega"])
        w = w + design_orbit(ep, orbit["P"], orbit["e"], orbit["T"]) @ np.array(ti)
    return w


def synthetic_epochs(n: int = 110, span_days: float = 1900.0, sigma: float = 0.1, seed: int = 0) -> Epochs:
    """Gaia-like sampling: transits in visibility clumps, random scan angles, and parallax
    factors from a circular Earth orbit projected on the scan direction."""
    rng = np.random.default_rng(seed)
    centers = np.sort(rng.uniform(-span_days / 2, span_days / 2, n // 6 + 1))
    t = np.sort((centers[rng.integers(0, len(centers), n)] + rng.normal(0, 2.0, n)))
    psi = rng.uniform(0, 2 * np.pi, n)
    lam = 2 * np.pi * t / YEAR_D
    pf = np.sin(psi) * np.cos(lam) * -1.0 + np.cos(psi) * np.sin(lam) * 0.5
    return Epochs(t, psi, pf, np.zeros(n), np.full(n, sigma), {"synthetic": True})
