"""Null test for the cross-set linker: rotate one set's tracklets about the field centre
(positions and velocities) so no real object can link, and count the arcs that still form.
That count is the expected number of chance arcs."""
import json, sys
import numpy as np
from romanscan import linker, movers

sets = sys.argv[1:]
tks = {s: linker.tracklets(s) for s in sets}
ra0 = float(np.median([t["ra"][0] for s in sets for t in tks[s]]))
dec0 = float(np.median([t["dec"][0] for s in sets for t in tks[s]]))

def rotate(tk, ang):
    out = []
    c, s_ = np.cos(np.radians(ang)), np.sin(np.radians(ang))
    for t in tk:
        x, y = movers.tangent(np.array(t["ra"]), np.array(t["dec"]), ra0, dec0)
        xr, yr = c * x - s_ * y, s_ * x + c * y
        # back to sky with the inverse gnomonic projection
        xr, yr = np.radians(xr / 3600), np.radians(yr / 3600)
        d0 = np.radians(dec0)
        rho = np.hypot(xr, yr); cc = np.arctan(rho)
        dec = np.degrees(np.arcsin(np.cos(cc) * np.sin(d0) + np.where(rho > 0, yr * np.sin(cc) * np.cos(d0) / np.where(rho > 0, rho, 1), 0)))
        ra = ra0 + np.degrees(np.arctan2(xr * np.sin(cc), rho * np.cos(d0) * np.cos(cc) - yr * np.sin(d0) * np.sin(cc)))
        out.append(dict(t, ra=list(ra), dec=list(dec)))
    return out

real_arcs = linker.link_sets(sum(tks.values(), []), ra0, dec0)
null = []
for s in sets[1:]:
    for ang in (90, 180, 270):
        all_tk = sum((rotate(tks[q], ang) if q == s else tks[q] for q in sets), [])
        name = s.split("/")[-1]
        arcs = [a for a in linker.link_sets(all_tk, ra0, dec0) if name in a["sets"]]
        real = sum(1 for a in real_arcs if name in a["sets"])
        null.append((name, ang, len(arcs), real))
        print(f"arcs involving {name}: real {real}, after rotating it by {ang}: {len(arcs)}", flush=True)

# compare chance arcs (from rotations) with the real ones
def describe(a):
    return dict(n=a["n_det"], h=a["arc_hours"], rate=a["rate_arcsec_hr"], resid=a["max_resid"],
                min_snr=round(min(a["snr"]), 1), med_snr=round(float(np.median(a["snr"])), 1), sets=len(a["sets"]))
print("CHANCE ARCS")
for s in sets[1:]:
    name = s.split("/")[-1]
    all_tk = sum((rotate(tks[q], 90) if q == s else tks[q] for q in sets), [])
    for a in linker.link_sets(all_tk, ra0, dec0):
        if name in a["sets"]:
            print(" ", describe(a))
print("REAL ARCS")
for a in linker.classify(real_arcs, ra0, dec0):
    print(" ", a["known"] or "NEW?", describe(a))
