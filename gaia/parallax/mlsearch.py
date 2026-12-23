"""Fast first-pass microlensing search over Gaia DR4 G-band light curves, many stars at once.

A microlensing event is one smooth, single brightening on an otherwise flat light curve,
and it never dims. The first pass measures that shape for every star with cheap, fully
vectorised statistics, so a 3.75-million-row bulk file is screened in seconds:

  z            each point's brightness above the star's median, in units of its own scatter
               (errors are rescaled per star by the robust scatter of z, since Gaia's raw
               per-transit errors understate it)
  n_up         points brighter than Z_UP
  n_up_main    bright points in the main brightening: bright points are grouped in time
               (a gap over GAP days starts a new group) and the group with the largest summed z
               is kept
  n_up_days    distinct days among them (the two fields of view see a star 106 min apart,
               so one bright pair is one moment, not two)
  main_span    time from the first to the last bright point of the main brightening
  frac_in      among points inside that span, the fraction raised above Z_IN: an event keeps
               the star bright between its first and last bright point
  n_down       points fainter than -Z_DOWN (an event has none)
  n_out        bright points outside the main brightening (variables have many)
  peak_z       the largest z

Stars that pass go on to the full Paczynski fit in microlens.py.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

Z_UP = 3.0
Z_IN = 1.0
Z_DOWN = 4.0
MIN_POINTS = 20
GAP = 150.0  # days between bright points that still belong to one brightening


def features(sid, t, f, e) -> pd.DataFrame:
    """Per-star features from long-format arrays (one row per G transit)."""
    ok = np.isfinite(t) & np.isfinite(f) & np.isfinite(e) & (e > 0) & (f > 0)
    sid, t, f, e = sid[ok], t[ok], f[ok], e[ok]
    o = np.lexsort((t, sid))
    sid, t, f, e = sid[o], t[o], f[o], e[o]
    starts = np.flatnonzero(np.r_[True, sid[1:] != sid[:-1]])
    n = np.diff(np.r_[starts, len(sid)])
    grp = np.repeat(np.arange(len(starts)), n)
    df = pd.DataFrame(dict(g=grp, f=f))
    med = df.groupby("g").f.median().to_numpy()
    z0 = (f - med[grp]) / e
    zs = pd.Series(z0).groupby(grp)
    zmed = zs.median().to_numpy()
    mad = (pd.Series(np.abs(z0 - zmed[grp])).groupby(grp).median().to_numpy()) * 1.4826
    k = np.maximum(mad, 1.0)
    z = (z0 - zmed[grp]) / k[grp]

    up = z > Z_UP
    peak_idx = pd.Series(np.where(np.isfinite(z), z, -np.inf)).groupby(grp).idxmax().to_numpy()
    peak_z = z[peak_idx]
    # cluster the bright points in time: a new cluster starts at a new star or after a gap
    # longer than GAP days between bright points (fainter points in between are allowed)
    ib = np.flatnonzero(up)
    newc = np.r_[True, (grp[ib][1:] != grp[ib][:-1]) | (np.diff(t[ib]) > GAP)] if len(ib) else np.array([], bool)
    cl = np.full(len(t), -1)
    cl[ib] = np.cumsum(newc) - 1
    # main cluster: the one with the largest summed z (a lone spike loses to a real bump)
    main_cl = np.full(len(starts), -2)
    if len(ib):
        ncl = int(cl[ib].max()) + 1
        csum = np.bincount(cl[ib], weights=z[ib], minlength=ncl)
        cgrp = np.zeros(ncl, int); cgrp[cl[ib]] = grp[ib]
        best = pd.Series(csum).groupby(cgrp).idxmax()
        main_cl[best.index.to_numpy()] = best.to_numpy()
    in_main = up & (cl == main_cl[grp])
    t_lo = pd.Series(np.where(in_main, t, np.inf)).groupby(grp).min().to_numpy()
    t_hi = pd.Series(np.where(in_main, t, -np.inf)).groupby(grp).max().to_numpy()
    inside = (t >= t_lo[grp]) & (t <= t_hi[grp])
    raised = z > Z_IN
    agg = pd.DataFrame(dict(g=grp, up=up, up_main=in_main, inside=inside, raised_in=raised & inside,
                            down=z < -Z_DOWN, up_out=up & ~in_main,
                            day=np.where(in_main, np.floor(t), np.nan)))
    G = agg.groupby("g")
    out = pd.DataFrame(dict(
        source_id=sid[starts], n=n, median_flux=med, err_scale=k, peak_z=peak_z, t_peak=t[peak_idx],
        n_up=G.up.sum().to_numpy(), n_up_main=G.up_main.sum().to_numpy(),
        n_up_days=G.day.nunique().to_numpy(),
        main_span=np.where(np.isfinite(t_hi - t_lo), t_hi - t_lo, 0), n_inside=G.inside.sum().to_numpy(),
        n_raised_in=G.raised_in.sum().to_numpy(),
        n_down=G.down.sum().to_numpy(), n_out=G.up_out.sum().to_numpy()))
    out["frac_in"] = out.n_raised_in / np.maximum(out.n_inside, 1)
    return out


# Cuts, fixed before the full search (tuned on the "tune" half of Gaia's own events only)
CUTS = dict(min_n=MIN_POINTS, min_up_main=3, min_up_days=2, max_down=2, max_out=2, min_peak_z=5.0,
            max_span=1500.0)


def select(feat: pd.DataFrame, cuts=CUTS) -> pd.Series:
    c = cuts
    return ((feat.n >= c["min_n"]) & (feat.n_up_main >= c["min_up_main"]) & (feat.n_up_days >= c["min_up_days"])
            & (feat.n_down <= c["max_down"]) & (feat.n_out <= c["max_out"]) & (feat.peak_z >= c["min_peak_z"])
            & (feat.main_span <= c["max_span"]))


# Second, still cheap, cut: a clean, mostly raised bump with no other bright spells.
# Only these stars get the Paczynski fit (fitting every first-pass survivor is too slow in
# crowded fields). Tuned on the 40-file pilot (files holding tune-half official events).
CHEAP = dict(min_frac_in=0.8, min_up_main=4, max_out=1)


def cheap(feat: pd.DataFrame, c=CHEAP) -> pd.Series:
    return (feat.frac_in >= c["min_frac_in"]) & (feat.n_up_main >= c["min_up_main"]) & (feat.n_out <= c["max_out"])


# Final cut on the fit: length 5 to 1000 days, much better than a flat line (delta chi2
# over 1000), a decent fit, at least 0.1 mag of brightening, and confirmed in BP or RP
# (microlensing brightens every colour together). Tried and dropped: limits on the blend
# fraction (weak real events fit with the same odd blending as junk, so signal strength,
# not blending, separates them) and points required on both rise and fall (Gaia's sparse
# sampling often catches one side only). Chosen on the tune half and the 40-file pilot:
# 44% of tune-half official events kept, 6 unknown survivors in the pilot. Test half: 40%.
FINAL = dict(max_tE=1000.0, min_fs=-np.inf, max_fs=np.inf, max_u0=np.inf, min_tE=5.0, min_rise=0, min_fall=0, min_dchi2=1000.0, max_chi2_dof=3.0, min_amp_mag=0.1, min_dchi2_xp=9.0)


def amplitude_mag(u0, fs):
    return 2.5 * np.log10(fs * magnification_u(u0) + 1 - fs)


def magnification_u(u):
    u = np.abs(u)
    return (u * u + 2) / (u * np.sqrt(u * u + 4))


def final(c: pd.DataFrame, f=FINAL) -> pd.Series:
    with np.errstate(invalid="ignore", divide="ignore"):
        amp = amplitude_mag(c.u0.to_numpy(float), c.fs_g.to_numpy(float))
    physical = ((c.tE < f["max_tE"]) & (c.fs_g >= f["min_fs"]) & (c.fs_g <= f["max_fs"]) & (c.u0 <= f["max_u0"])
                & (c.u0 > 0))
    return (cheap(c) & physical & (c.tE > f["min_tE"]) & (c.cov_rise >= f["min_rise"]) & (c.cov_fall >= f["min_fall"])
            & (c.dchi2 > f["min_dchi2"]) & (c.chi2_dof < f["max_chi2_dof"]) & (amp >= f["min_amp_mag"])
            & ((c.dchi2_bp > f["min_dchi2_xp"]) | (c.dchi2_rp > f["min_dchi2_xp"])))


def coincidence_veto(c: pd.DataFrame, others: pd.DataFrame | None = None, radius_ids=2**35 * 4096, dt=100.0,
                     max_group=2) -> np.ndarray:
    """Boolean array (in c's row order): True where a candidate peaks within dt days of
    max_group or more other bright-bump stars close on the sky.

    Gaia source_id carries the HEALPix level-12 pixel in its top bits (source_id // 2**35);
    ids that differ by under radius_ids are neighbours (4096 level-12 pixels is a patch
    about 1 degree across). Real events are independent; a shared artifact in one patch
    makes many neighbours "brighten" together. `others` is the pool to compare against
    (default: c itself), e.g. every star with a strong single bump.
    """
    pool = c if others is None else others
    o = np.argsort(pool.source_id.to_numpy(np.int64))
    psid, pt0 = pool.source_id.to_numpy(np.int64)[o], pool.t0.to_numpy(float)[o]
    sid, t0 = c.source_id.to_numpy(np.int64), c.t0.to_numpy(float)
    veto = np.zeros(len(c), bool)
    for i in range(len(c)):
        lo, hi = np.searchsorted(psid, sid[i] - radius_ids), np.searchsorted(psid, sid[i] + radius_ids)
        near = (np.abs(pt0[lo:hi] - t0[i]) < dt) & (psid[lo:hi] != sid[i])
        veto[i] = near.sum() >= max_group
    return veto


def from_votables(paths: dict) -> pd.DataFrame:
    """Features for stars whose light curves came from DataLink VOTables ({source_id: path})."""
    from .microlens import load_votable
    S, T, F, E = [], [], [], []
    for sid, p in paths.items():
        t, f, e = load_votable(p)["g"]
        S.append(np.full(len(t), int(sid), np.int64)); T.append(t); F.append(f); E.append(e)
    return features(np.concatenate(S), np.concatenate(T), np.concatenate(F), np.concatenate(E))
