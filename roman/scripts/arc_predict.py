"""Predict each arc into the filter set it does not use and look for a detection there.

A real asteroid that falls on that set's images must show up at the predicted place (within
the extrapolation error), trailed along its motion. A chance arc predicts empty sky."""
import json, os, sys
import numpy as np
from romanscan import diffim, linker, movers

d = json.load(open("data/roman/l2/arcs.json")); ra0, dec0 = d["center"]
sets = {s: diffim.as_dets(list(np.load(f"data/roman/l2/{s.replace('.json','')}_diff.npz", allow_pickle=True)["res"]))
        for s in ("gc_61325_F106.json", "gc_61325_F129.json", "gc_61325_F158.json")}
out = []
for a in d["arcs"]:
    cx, cy, tm, _ = linker.fit(a["t"], a["ra"], a["dec"], ra0, dec0, deg=1)
    rate_ah = np.hypot(cx[1], cy[1]) / 24
    mpa = np.degrees(np.arctan2(cx[1], cy[1])) % 180
    report = []
    for s, dets in sets.items():
        if s in a["sets"]:
            continue
        for k, e in dets.items():
            px = cx[0] + cx[1] * (e["t"] - tm); py = cy[0] + cy[1] * (e["t"] - tm)
            paths = movers._paths(e["footprints"], ra0, dec0)
            if not movers.covered(paths, np.array([[px, py]]))[0]:
                continue
            dt_h = abs(e["t"] - tm) * 24
            tol = 0.5 + 0.6 * dt_h  # 0.5" plus 0.6" per hour: real orbits curve (403861 is 2" off a line after 4 h)
            x, y = movers.tangent(e["ra"], e["dec"], ra0, dec0)
            sep = np.hypot(x - px, y - py)
            j = int(np.argmin(sep))
            dpa = abs(((e["pa"][j] - mpa) + 90) % 180 - 90)
            report.append(dict(set=s, exp=k[-9:], dt_h=round(dt_h, 2), tol=round(tol, 2), nearest=round(float(sep[j]), 2),
                               snr=round(float(e["snr"][j]), 1), elong=round(float(e["elong"][j]), 2), pa_off=round(float(dpa), 1),
                               hit=bool(sep[j] < tol and e["elong"][j] >= 1.3 and dpa <= 30)))
    a["predicted"] = report
    out.append(a)
    tag = a["known"] or "NEW?"
    hits = sum(r["hit"] for r in report)
    print(f"{tag[:22]:22s} rate {rate_ah:6.1f}\"/h sets {[s[9:13] for s in a['sets']]}: predicted into {len(report)} other exposures, {hits} hits")
    for r in report:
        print("    ", r)
json.dump(dict(center=d["center"], arcs=out), open("data/roman/l2/arcs_predicted.json", "w"), indent=1)
