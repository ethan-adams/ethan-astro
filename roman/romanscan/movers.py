"""Find moving objects (asteroids) in Roman single exposures, deterministically.

1. Detect sources in every detector image of every exposure (level 2 calibrated images are
   ramp-fitted, so most cosmic rays are already gone), with the pipeline's own error array.
   Detector images are grouped into exposures by their exposure id.
2. Stationary sources: any detection with a counterpart within STATIC_MATCH arcsec in another
   exposure that covers the same spot is a star or galaxy, and is dropped.
3. Tracks: seed with pairs of remaining detections from two exposures at least MIN_SEED_DT
   apart and slower than MAX_RATE. Predict the position in every other exposure; a track
   needs hits within LINK_TOL in at least MIN_HITS exposures, and the position residuals
   of a straight-line, constant-speed fit must stay under LINK_TOL.
4. Trails: in a 60 s exposure a main-belt asteroid moves several pixels, so a real detection
   is stretched along the direction of motion. Each track reports how many of its detections
   are elongated and aligned with the motion; that is the independent check on a track.

    uv run python -m romanscan.movers data/roman/l2/gc_61325_F106.json
"""
import json
import os
import re
import sys
from collections import defaultdict

import numpy as np
from scipy.spatial import cKDTree

DET_SIGMA = 4.0
MIN_AREA = 5
STATIC_MATCH = 0.25    # arcsec
MAX_RATE = 150.0       # arcsec per hour
MIN_SEED_DT = 1 / 1440   # days; exposures in a visit are only 1.7 min apart
LINK_TOL = 0.3         # arcsec
MIN_HITS = 3
FLUX_RATIO_MAX = 4.0


def load_exposure(path):
    import asdf
    af = asdf.open(path, lazy_load=False)
    r = af.tree["roman"]
    out = dict(data=np.asarray(r["data"], dtype=np.float32), err=np.asarray(r["err"], dtype=np.float32),
               dq=np.asarray(r["dq"]), wcs=r["meta"]["wcs"],
               filter=str(r["meta"]["instrument"]["optical_element"]),
               detector=str(r["meta"]["instrument"]["detector"]),
               t=0.5 * (float(r["meta"]["exposure"]["start_time"].mjd) + float(r["meta"]["exposure"]["end_time"].mjd)))
    af.close()
    return out


def detect(data, err, dq):
    import sep
    bad = (dq != 0) | ~np.isfinite(data) | ~np.isfinite(err) | (err <= 0)
    d = np.where(bad, 0, data).astype(np.float64)
    e = np.where(bad, np.inf, err).astype(np.float64)
    bkg = sep.Background(d, mask=bad, bw=64, bh=64)
    sub = d - bkg.back()
    sep.set_extract_pixstack(10_000_000)
    sep.set_sub_object_limit(8192)
    obj = sep.extract(sub, DET_SIGMA, err=e, mask=bad, minarea=MIN_AREA, deblend_cont=0.005)
    flux, ferr, _ = sep.sum_circle(sub, obj["x"], obj["y"], 3.0, err=e, mask=bad)
    return obj, flux, ferr


def sky_pa(w, x, y, theta):
    """Sky position angle (deg E of N, mod 180) of a pixel-frame angle at (x, y)."""
    ra0, dec0 = w(x, y)
    ra1, dec1 = w(x + np.cos(theta), y + np.sin(theta))
    dra = (np.asarray(ra1) - np.asarray(ra0)) * np.cos(np.radians(dec0))
    return np.degrees(np.arctan2(dra, np.asarray(dec1) - np.asarray(dec0))) % 180


def exposure_key(obs_id):
    m = re.match(r"(r\d+_\d+)_wfi\d+", obs_id)
    return m.group(1) if m else obs_id


def build_catalogs(set_path, cache=True):
    out_path = os.path.splitext(set_path)[0] + "_dets.npz"
    exp = json.load(open(set_path))
    folder = os.path.dirname(set_path)
    if cache and os.path.exists(out_path):
        z = np.load(out_path, allow_pickle=True)
        return z["dets"].item(), exp
    groups = defaultdict(list)
    for e in exp:
        groups[exposure_key(e["obs_id"])].append(e)
    dets = {}
    for key, members in sorted(groups.items()):
        cols = defaultdict(list)
        foot = []
        for e in members:
            p = os.path.join(folder, e["obs_id"] + "_cal.asdf")
            if not os.path.exists(p):
                continue
            x = load_exposure(p)
            obj, flux, ferr = detect(x["data"], x["err"], x["dq"])
            ra, dec = x["wcs"](obj["x"], obj["y"])
            cols["ra"].append(np.asarray(ra)); cols["dec"].append(np.asarray(dec))
            cols["flux"].append(flux); cols["snr"].append(flux / np.maximum(ferr, 1e-9))
            cols["elong"].append(obj["a"] / np.maximum(obj["b"], 1e-3))
            cols["pa"].append(sky_pa(x["wcs"], obj["x"], obj["y"], obj["theta"]))
            cols["det"].append(np.full(len(obj), e["obs_id"], dtype=object))
            foot.append(e["s_region"])
            t, filt = x["t"], x["filter"]
            print(f"  {e['obs_id']}: {len(obj)} detections", flush=True)
        if not foot:
            continue
        dets[key] = dict({k: np.concatenate(v) for k, v in cols.items()}, t=t, filter=filt, footprints=foot)
    np.savez(out_path, dets=np.array(dets, dtype=object))
    return dets, exp


def tangent(ra, dec, ra0, dec0):
    ra, dec, ra0, dec0 = map(np.radians, (ra, dec, ra0, dec0))
    cosc = np.sin(dec0) * np.sin(dec) + np.cos(dec0) * np.cos(dec) * np.cos(ra - ra0)
    x = np.cos(dec) * np.sin(ra - ra0) / cosc
    y = (np.cos(dec0) * np.sin(dec) - np.sin(dec0) * np.cos(dec) * np.cos(ra - ra0)) / cosc
    return np.degrees(x) * 3600, np.degrees(y) * 3600


def _paths(footprints, ra0, dec0):
    from matplotlib.path import Path
    out = []
    for f in footprints:
        v = np.array([float(t) for t in f.replace("POLYGON", "").replace("ICRS", "").split()]).reshape(-1, 2)
        out.append(Path(np.c_[tangent(v[:, 0], v[:, 1], ra0, dec0)]))
    return out


def covered(paths, xy):
    m = np.zeros(len(xy), bool)
    for p in paths:
        m |= p.contains_points(xy)
    return m


def find_tracks(dets, static=True, min_hits=MIN_HITS):
    for k, d in dets.items():  # detections the WCS cannot place (detector edges) are dropped
        ok = np.isfinite(d["ra"]) & np.isfinite(d["dec"])
        for c in ("ra", "dec", "flux", "snr", "elong", "pa", "det"):
            d[c] = d[c][ok]
    keys = sorted(dets, key=lambda k: dets[k]["t"])
    ra0 = float(np.median(np.concatenate([dets[k]["ra"] for k in keys])))
    dec0 = float(np.median(np.concatenate([dets[k]["dec"] for k in keys])))
    E = []
    for k in keys:
        d = dets[k]
        xy = np.c_[tangent(d["ra"], d["dec"], ra0, dec0)]
        E.append(dict(key=k, t=d["t"], xy=xy, tree=cKDTree(xy), paths=_paths(d["footprints"], ra0, dec0), d=d))
    # stationary removal
    for i, e in enumerate(E):
        static_mask = np.zeros(len(e["xy"]), bool)
        for j, f in enumerate(E):
            if i == j or not static:
                continue
            cov = covered(f["paths"], e["xy"])
            dist, _ = f["tree"].query(e["xy"], distance_upper_bound=STATIC_MATCH)
            static_mask |= cov & np.isfinite(dist)
        e["mov"] = np.nonzero(~static_mask)[0]
        e["mtree"] = cKDTree(e["xy"][e["mov"]]) if len(e["mov"]) else None
        print(f"{e['key']}: {len(e['xy'])} detections, {len(e['mov'])} not stationary", flush=True)
    tracks, seen = [], set()
    for i in range(len(E)):
        for j in range(i + 1, len(E)):
            A, B = E[i], E[j]
            dt = B["t"] - A["t"]
            if dt < MIN_SEED_DT or A["mtree"] is None or B["mtree"] is None:
                continue
            rmax = MAX_RATE * dt * 24
            nb = B["mtree"].query_ball_point(A["xy"][A["mov"]], rmax)
            ia_all = np.repeat(A["mov"], [len(x) for x in nb])
            if len(ia_all) == 0:
                continue
            ib_all = B["mov"][np.concatenate([np.asarray(x, int) for x in nb])]
            P0 = A["xy"][ia_all]
            V = (B["xy"][ib_all] - P0) / dt
            nhit = np.full(len(P0), 2)
            match = {}
            for k, C in enumerate(E):
                if k in (i, j) or C["mtree"] is None:
                    continue
                pred = P0 + V * (C["t"] - A["t"])
                dd, ic = C["mtree"].query(pred, distance_upper_bound=LINK_TOL)
                ok = np.isfinite(dd)
                if ok.any():
                    ok[ok] = covered(C["paths"], pred[ok])
                m = np.full(len(P0), -1)
                m[ok] = C["mov"][ic[ok]]
                match[k] = m
                nhit += ok
            cand = nhit >= min_hits
            if min_hits < 3:
                # two-detection candidates must be trailed along their own motion at both ends
                mpa = np.degrees(np.arctan2(V[:, 0], V[:, 1])) % 180
                def _ok(E_, idx):
                    el = E_["d"]["elong"][idx]
                    d = np.abs(((E_["d"]["pa"][idx] - mpa) + 90) % 180 - 90)
                    return (el >= 1.5) & (d <= 25)
                cand &= (nhit >= 3) | (_ok(A, ia_all) & _ok(B, ib_all))
            for n in np.nonzero(cand)[0]:
                hits = [(i, int(ia_all[n])), (j, int(ib_all[n]))] + [(k, int(m[n])) for k, m in match.items() if m[n] >= 0]
                n_cov = 2 + sum(1 for k, C in enumerate(E) if k not in (i, j) and
                                covered(C["paths"], (P0[n] + V[n] * (C["t"] - A["t"]))[None])[0])
                sig = tuple(sorted(hits))
                if sig in seen:
                    continue
                seen.add(sig)
                t = np.array([E[k]["t"] for k, _ in sig])
                P = np.array([E[k]["xy"][m] for k, m in sig])
                A_ = np.c_[np.ones_like(t), t - t.mean()]
                coef, *_ = np.linalg.lstsq(A_, P, rcond=None)
                resid = np.hypot(*(P - A_ @ coef).T)
                if resid.max() > LINK_TOL:
                    continue
                fl = np.array([E[k]["d"]["flux"][m] for k, m in sig])
                if fl.max() / max(fl.min(), 1e-9) > FLUX_RATIO_MAX:
                    continue
                vel = coef[1]
                rate = float(np.hypot(*vel)) / 24
                mpa = float(np.degrees(np.arctan2(vel[0], vel[1])) % 180)
                el = np.array([E[k]["d"]["elong"][m] for k, m in sig])
                dpa = np.array([abs(((E[k]["d"]["pa"][m] - mpa) + 90) % 180 - 90) for k, m in sig])
                aligned = int(np.sum((el >= 1.5) & (dpa <= 25)))
                tracks.append(dict(
                    exposures=[E[k]["key"] for k, _ in sig], detectors=[str(E[k]["d"]["det"][m]) for k, m in sig],
                    t=t.tolist(), ra=[float(E[k]["d"]["ra"][m]) for k, m in sig],
                    dec=[float(E[k]["d"]["dec"][m]) for k, m in sig],
                    snr=[float(E[k]["d"]["snr"][m]) for k, m in sig], elong=el.round(2).tolist(),
                    pa_offset=dpa.round(1).tolist(), n_hits=len(sig), n_covered=n_cov,
                    rate_arcsec_hr=round(rate, 2), motion_pa=round(mpa, 1),
                    max_resid=round(float(resid.max()), 3), trail_aligned=aligned))
    # keep the best track per detection set: drop tracks that are subsets of bigger ones
    tracks.sort(key=lambda t: (-t["n_hits"], t["max_resid"]))
    used, final = set(), []
    for t in tracks:
        ids = {(e, d, round(r, 7)) for e, d, r in zip(t["exposures"], t["detectors"], t["ra"])}
        if ids & used:
            continue
        used |= ids
        final.append(t)
    return final, (ra0, dec0)


if __name__ == "__main__":
    dets, exp = build_catalogs(sys.argv[1])
    tracks, c = find_tracks(dets)
    good = [t for t in tracks if t["trail_aligned"] >= 2]
    print(f"{len(tracks)} tracks; {len(good)} with >= 2 detections trailed along the motion")
    json.dump(dict(center=c, tracks=tracks), open(os.path.splitext(sys.argv[1])[0] + "_tracks.json", "w"), indent=1)
