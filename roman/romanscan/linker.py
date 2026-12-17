"""Link short asteroid tracks across visits and filters into multi-hour arcs, then sort them
into known (JPL) and unknown.

Within each filter set, a tracklet is either 3+ detections on a straight line, or a pair of
detections a minute or two apart where BOTH detections are trailed along the pair's motion
(a random pair of residuals almost never has two aligned trails).
Across sets, two tracklets link when their velocities agree within errors and one's
extrapolated position lands on the other. The linked arc must fit a smooth path (straight
line plus a small curvature) to within ARC_TOL. An arc needs tracklets in at least two
different sets, so every claimed object was seen at least an hour apart.

    uv run python -m romanscan.linker data/roman/l2/gc_61325_F106.json data/roman/l2/gc_61325_F129.json ...
"""
import json
import os
import sys

import numpy as np

from . import diffim, known, movers

POS_ERR = 0.06        # arcsec, centroid error assumed for velocity errors
VEL_SIGMA = 3.0       # velocity agreement, in combined sigma
LINK_FLOOR = 1.5      # arcsec, minimum position tolerance for cross-set links
ARC_TOL = 0.35        # arcsec, max residual of the combined arc fit
KNOWN_TOL = 5.0       # arcsec, match radius to a JPL prediction (orbits of faint objects are loose)


def tracklets(set_path):
    res = list(np.load(os.path.splitext(set_path)[0] + "_diff.npz", allow_pickle=True)["res"])
    dets = diffim.as_dets(res)
    tr, center = movers.find_tracks(dets, static=False, min_hits=2)
    good = []
    for t in tr:
        if t["n_hits"] >= 3 and t["trail_aligned"] >= 2:
            good.append(t)
        elif t["n_hits"] == 2 and t["trail_aligned"] == 2:
            good.append(t)
    for t in good:
        t["set"] = os.path.basename(set_path)
    return good


def fit(t, ra, dec, ra0, dec0, deg=1):
    x, y = movers.tangent(np.array(ra), np.array(dec), ra0, dec0)
    t = np.array(t)
    tc = t - t.mean()
    A = np.vander(tc, deg + 1, increasing=True)
    cx, *_ = np.linalg.lstsq(A, x, rcond=None)
    cy, *_ = np.linalg.lstsq(A, y, rcond=None)
    resid = np.hypot(x - A @ cx, y - A @ cy)
    return cx, cy, t.mean(), resid


def state(tk, ra0, dec0):
    cx, cy, tm, _ = fit(tk["t"], tk["ra"], tk["dec"], ra0, dec0)
    span = max(tk["t"]) - min(tk["t"])
    sv = np.sqrt(2) * POS_ERR / max(span, 1e-6)  # arcsec per day
    return np.array([cx[0], cy[0]]), np.array([cx[1], cy[1]]), tm, sv


def link_sets(all_tk, ra0, dec0):
    S = [state(t, ra0, dec0) for t in all_tk]
    n = len(all_tk)
    parent = list(range(n))

    def find(a):
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    for i in range(n):
        for j in range(i + 1, n):
            if all_tk[i]["set"] == all_tk[j]["set"]:
                continue
            p1, v1, t1, s1 = S[i]
            p2, v2, t2, s2 = S[j]
            sv = np.hypot(s1, s2)
            if np.hypot(*(v1 - v2)) > VEL_SIGMA * sv + 2.0 * 24:  # plus 2"/h for real curvature
                continue
            dt = t2 - t1
            pred = p1 + v1 * dt
            tol = LINK_FLOOR + VEL_SIGMA * s1 * abs(dt)
            if np.hypot(*(pred - p2)) > tol:
                continue
            parent[find(i)] = find(j)
    groups = {}
    for i in range(n):
        groups.setdefault(find(i), []).append(i)
    arcs = []
    for g in groups.values():
        sets = {all_tk[i]["set"] for i in g}
        if len(sets) < 2:
            continue
        t = sum((all_tk[i]["t"] for i in g), [])
        ra = sum((all_tk[i]["ra"] for i in g), [])
        dec = sum((all_tk[i]["dec"] for i in g), [])
        snr = sum((all_tk[i]["snr"] for i in g), [])
        o = np.argsort(t)
        t, ra, dec, snr = [list(np.array(a)[o]) for a in (t, ra, dec, snr)]
        cx, cy, tm, resid = fit(t, ra, dec, ra0, dec0, deg=2)
        if resid.max() > ARC_TOL:
            continue
        rate = float(np.hypot(cx[1], cy[1])) / 24
        arcs.append(dict(sets=sorted(sets), n_det=len(t), t=[float(v) for v in t], ra=[float(v) for v in ra],
                         dec=[float(v) for v in dec], snr=[float(v) for v in snr],
                         arc_hours=round((t[-1] - t[0]) * 24, 2), rate_arcsec_hr=round(rate, 2),
                         max_resid=round(float(resid.max()), 3)))
    return arcs


def classify(arcs, ra0, dec0):
    if not arcs:
        return arcs
    tmid = float(np.median([a["t"][len(a["t"]) // 2] for a in arcs]))
    rows = known.parse(known.known_in_field(tmid, ra0, dec0, half_width_deg=0.25))
    for a in arcs:
        k = len(a["t"]) // 2
        best = (None, 1e9)
        for r in rows:
            dt_h = (a["t"][k] - tmid) * 24
            ra = r["ra"] + float(r["rate_ra"]) * dt_h / 3600 / np.cos(np.radians(r["dec"]))
            dec = r["dec"] + float(r["rate_dec"]) * dt_h / 3600
            dx, dy = movers.tangent(np.array([a["ra"][k]]), np.array([a["dec"][k]]), ra, dec)
            d = float(np.hypot(dx, dy)[0])
            if d < best[1]:
                best = (r, d)
        if best[0] is not None and best[1] < KNOWN_TOL:
            a["known"] = best[0]["name"]
            a["known_sep_arcsec"] = round(best[1], 2)
            a["V"] = best[0]["vmag"]
        else:
            a["known"] = None
    return arcs


if __name__ == "__main__":
    sets = sys.argv[1:]
    all_tk = []
    for s in sets:
        tk = tracklets(s)
        print(f"{os.path.basename(s)}: {len(tk)} tracklets with trails along the motion", flush=True)
        all_tk += tk
    ra0 = float(np.median([t["ra"][0] for t in all_tk]))
    dec0 = float(np.median([t["dec"][0] for t in all_tk]))
    arcs = classify(link_sets(all_tk, ra0, dec0), ra0, dec0)
    nk = sum(1 for a in arcs if a["known"])
    print(f"{len(arcs)} multi-hour arcs: {nk} known asteroids, {len(arcs) - nk} not in JPL's catalogue")
    out = os.path.join(os.path.dirname(sets[0]), "arcs.json")
    json.dump(dict(center=[ra0, dec0], arcs=arcs), open(out, "w"), indent=1)
    for a in sorted(arcs, key=lambda a: (a["known"] is not None, -a["n_det"])):
        print(a["known"] or "NEW?", a["sets"], a["n_det"], "det,", a["arc_hours"], "h,", a["rate_arcsec_hr"], "\"/h, resid", a["max_resid"])
