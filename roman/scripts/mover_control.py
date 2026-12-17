"""Positive control: which known asteroids did the track finder recover?

For every known asteroid in the field (JPL, observer = Roman), predict its position at each
exposure time and ask (a) was there a detection there, (b) is it part of a found track.
    uv run python -I roman/scripts/mover_control.py data/roman/l2/gc_61325_F106.json
"""
import json, os, sys
import numpy as np
from romanscan import movers, known

set_path = sys.argv[1]
diff_path = os.path.splitext(set_path)[0] + "_diff.npz"
if os.path.exists(diff_path):
    from romanscan import diffim
    dets = diffim.as_dets(list(np.load(diff_path, allow_pickle=True)["res"]))
else:
    dets, _ = movers.build_catalogs(set_path)
res = json.load(open(os.path.splitext(set_path)[0] + "_tracks.json"))
tracks = res["tracks"]
ra0, dec0 = res["center"]
keys = sorted(dets, key=lambda k: dets[k]["t"])
tmid = float(np.mean([dets[k]["t"] for k in keys]))
rows = known.parse(known.known_in_field(tmid, ra0, dec0, half_width_deg=0.2))
report = []
for r in rows:
    pts, n_cov, n_det = [], 0, 0
    for k in keys:
        d = dets[k]
        dt_h = (d["t"] - tmid) * 24
        ra = r["ra"] + float(r["rate_ra"]) * dt_h / 3600 / np.cos(np.radians(r["dec"]))
        dec = r["dec"] + float(r["rate_dec"]) * dt_h / 3600
        paths = movers._paths(d["footprints"], ra0, dec0)
        xy = np.c_[movers.tangent(np.array([ra]), np.array([dec]), ra0, dec0)]
        if not movers.covered(paths, xy)[0]:
            continue
        n_cov += 1
        dx, dy = movers.tangent(d["ra"], d["dec"], ra, dec)
        sep = np.hypot(dx, dy)
        if sep.min() < 1.0:
            n_det += 1
        pts.append((ra, dec))
    if n_cov == 0:
        continue
    in_track = None
    for i, t in enumerate(tracks):
        for (ra, dec) in pts:
            dx, dy = movers.tangent(np.array(t["ra"]), np.array(t["dec"]), ra, dec)
            if np.hypot(dx, dy).min() < 1.0:
                in_track = i
                break
        if in_track is not None:
            break
    report.append(dict(name=r["name"], V=float(r["vmag"]) if r["vmag"] else None, exposures_covering=n_cov,
                       detected_in=n_det, track=in_track,
                       track_hits=tracks[in_track]["n_hits"] if in_track is not None else 0,
                       trail_aligned=tracks[in_track]["trail_aligned"] if in_track is not None else 0))
report.sort(key=lambda x: x["V"] or 99)
for x in report:
    print(x)
n = len(report); rec = sum(1 for x in report if x["track"] is not None)
print(f"recovered {rec}/{n} known asteroids that fell on the data")
json.dump(report, open(os.path.splitext(set_path)[0] + "_control.json", "w"), indent=1)
