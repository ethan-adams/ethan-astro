"""Point-source point-lens (Paczynski) microlensing fits to Gaia epoch photometry.

Model, per band b (G, BP, RP), with shared event parameters (t0, u0, tE):

    F_b(t) = Fs_b * A(u(t)) + Fb_b,   u(t) = sqrt(u0^2 + ((t - t0) / tE)^2),
    A(u) = (u^2 + 2) / (u * sqrt(u^2 + 4)).

Microlensing is achromatic, so one (t0, u0, tE) must fit every band; only the source and
blend fluxes differ per band. Given (t0, u0, tE) the fluxes are linear, so they are solved
exactly by weighted least squares and only three parameters are searched. The search is a
fixed grid followed by a bounded least-squares polish: no random starts, so a fit is
reproducible bit for bit.

Times are Gaia time, BJD - 2455197.5 (days), as in the archive.
"""
from __future__ import annotations

import numpy as np
from scipy.optimize import least_squares

BANDS = ("g", "bp", "rp")


def magnification(u):
    u = np.abs(u)
    return (u * u + 2) / (u * np.sqrt(u * u + 4))


def load_votable(path) -> dict:
    """Light curve from a DataLink EPOCH_PHOTOMETRY VOTable: {band: (t, f, e)} in e-/s."""
    from astropy.io.votable import parse
    tb = parse(str(path)).get_first_table().to_table()
    return from_columns({c: np.asarray(tb[c].filled(np.nan) if hasattr(tb[c], "filled") else tb[c], float)
                         for c in tb.colnames if c.endswith(("_obs_time", "_flux", "_flux_error"))})


def from_columns(cols: dict) -> dict:
    out = {}
    for b in BANDS:
        t, f, e = (np.asarray(cols[f"{b}_{k}"], float) for k in ("obs_time", "flux", "flux_error"))
        ok = np.isfinite(t) & np.isfinite(f) & np.isfinite(e) & (e > 0) & (f > 0)
        o = np.argsort(t[ok])
        out[b] = (t[ok][o], f[ok][o], e[ok][o])
    return out


BLEND = True  # module switch: False forces Fb = 0 (no blended light), as in Gaia's level-0 fit


def clean(lc, clip_xp=5.0, clip_g=np.inf):
    """Rescale errors and drop wild outliers, per band.

    Gaia's per-transit flux errors understate the real scatter (by several times for bright
    or crowded stars), so each band's errors are multiplied by the robust scatter of
    (flux - median) / error. Then single points far from their neighbours are dropped:
    BP and RP have bright spikes in crowded fields; G is cut only at a much higher level so
    a real event peak survives: by default G is not clipped at all, since a sharp peak can rest on one pair of transits.
    """
    out = {}
    for b in BANDS:
        t, f, e = lc[b]
        if len(t) < 5:
            out[b] = (t, f, e)
            continue
        z = (f - np.median(f)) / e
        k = 1.4826 * np.median(np.abs(z - np.median(z)))
        e = e * max(k, 1.0)
        # compare each point with the median of the 4 nearest in time (excluding itself)
        keep = np.ones(len(t), bool)
        for i in range(len(t)):
            j = np.argsort(np.abs(t - t[i]))[1:5]
            if abs(f[i] - np.median(f[j])) > (clip_xp if b != "g" else clip_g) * np.hypot(e[i], np.median(e[j])):
                keep[i] = False
        out[b] = (t[keep], f[keep], e[keep])
    return out


def _linear(A, f, e):
    """Best (Fs, Fb) for flux f = Fs*A + Fb (or Fb = 0 when BLEND is off), and the chi-square."""
    w = 1 / e**2
    if not BLEND:
        Fs = (w * A * f).sum() / (w * A * A).sum()
        return Fs, 0.0, float((w * (f - Fs * A) ** 2).sum())
    S, Sa, Saa = w.sum(), (w * A).sum(), (w * A * A).sum()
    Sf, Saf = (w * f).sum(), (w * A * f).sum()
    det = S * Saa - Sa * Sa
    if det <= 0:
        return np.nan, np.nan, np.inf
    Fs = (S * Saf - Sa * Sf) / det
    Fb = (Saa * Sf - Sa * Saf) / det
    return Fs, Fb, float((w * (f - Fs * A - Fb) ** 2).sum())


def chi2_constant(lc, bands=BANDS):
    tot = 0.0
    for b in bands:
        t, f, e = lc[b]
        if len(t) < 2:
            continue
        w = 1 / e**2
        tot += float((w * (f - (w * f).sum() / w.sum()) ** 2).sum())
    return tot


def chi2_event(params, lc, bands=BANDS, need_positive=True):
    t0, u0, tE = params
    tot, fl = 0.0, {}
    for b in bands:
        t, f, e = lc[b]
        if len(t) < 3:
            continue
        A = magnification(np.hypot(u0, (t - t0) / tE))
        Fs, Fb, c = _linear(A, f, e)
        if need_positive and not (Fs > 0):
            c = np.inf
        tot += c
        fl[b] = (Fs, Fb)
    return tot, fl


def _resid(p, lc, bands):
    t0, lu0, ltE = p
    out = []
    for b in bands:
        t, f, e = lc[b]
        if len(t) < 3:
            continue
        A = magnification(np.hypot(10**lu0, (t - t0) / 10**ltE))
        Fs, Fb, _ = _linear(A, f, e)
        if not (np.isfinite(Fs) and np.isfinite(Fb)):
            w = 1 / e**2
            Fs, Fb = 0.0, (w * f).sum() / w.sum()
        out.append((f - Fs * A - Fb) / e)
    r = np.concatenate(out)
    return np.where(np.isfinite(r), r, 1e6)


def fit(lc, bands=BANDS, t0_grid=None, tE_grid=None, u0_grid=None) -> dict:
    """Grid search over (t0, u0, tE), then a least-squares polish of the best grid point."""
    t, f, e = lc["g"]
    if len(t) < 10:
        return dict(ok=False)
    if t0_grid is None:
        # candidate peak times: around the brightest G points, plus a coarse sweep
        top = t[np.argsort(f)[-5:]]
        t0_grid = np.unique(np.concatenate([top + d for d in (-20, -5, 0, 5, 20)] +
                                           [np.linspace(t.min(), t.max(), 60)]))
    tE_grid = np.geomspace(1, 1000, 25) if tE_grid is None else tE_grid
    u0_grid = np.array([0.01, 0.05, 0.1, 0.2, 0.4, 0.7, 1.0, 1.5]) if u0_grid is None else u0_grid
    best = (np.inf, None)
    for t0 in t0_grid:
        for tE in tE_grid:
            for u0 in u0_grid:
                c, _ = chi2_event((t0, u0, tE), lc, bands)
                if c < best[0]:
                    best = (c, (t0, u0, tE))
    if best[1] is None:  # no grid point gave a valid (positive source flux) fit
        return dict(ok=False)
    t0, u0, tE = best[1]
    span = t.max() - t.min()
    r = least_squares(_resid, x0=[t0, np.log10(u0), np.log10(tE)], args=(lc, bands),
                      bounds=([t.min() - span, -4, -0.5], [t.max() + span, 1.5, 4]), method="trf")
    t0, u0, tE = r.x[0], 10 ** r.x[1], 10 ** r.x[2]
    c, fl = chi2_event((t0, u0, tE), lc, bands, need_positive=False)
    n = sum(len(lc[b][0]) for b in bands)
    k = 3 + 2 * len(fl)
    c0 = chi2_constant(lc, bands)
    fs = {b: fl[b][0] / (fl[b][0] + fl[b][1]) for b in fl}
    return dict(ok=True, t0=float(t0), u0=float(u0), tE=float(tE), chi2=float(c), chi2_dof=float(c / max(n - k, 1)),
                chi2_const=float(c0), dchi2=float(c0 - c), n=int(n), fs=fs,
                fluxes={b: [float(v) for v in fl[b]] for b in fl})


def coverage(lc, t0, tE, band="g"):
    """How many G points sit on the rise, near the peak and on the fall (within 2 tE)."""
    t = lc[band][0]
    x = (t - t0) / tE
    return dict(rise=int(((x > -2) & (x < -0.3)).sum()), peak=int((np.abs(x) <= 0.3).sum()),
                fall=int(((x > 0.3) & (x < 2)).sum()))
