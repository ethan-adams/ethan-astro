"""Stamps of a tracked asteroid in every Roman exposure it was found in (direct images)."""
import json, os, sys
import numpy as np
from PIL import Image, ImageDraw
from romanscan import movers
from matplotlib.path import Path

def inside(sr, ra, dec):
    v = np.array([float(q) for q in sr.replace('POLYGON', '').replace('ICRS', '').split()]).reshape(-1, 2)
    return Path(v).contains_point((ra, dec))


name, out = sys.argv[1], sys.argv[2]
arcs = json.load(open("data/roman/l2/arcs.json"))["arcs"]
a = next(x for x in arcs if x["known"] and name in x["known"])
sets = {s: json.load(open(f"data/roman/l2/{s}")) for s in a["sets"]}
exps = [e for s in sets.values() for e in s]
tiles = []
for t, ra, dec in zip(a["t"], a["ra"], a["dec"]):
    best = None
    for e in exps:
        if not inside(e["s_region"], ra, dec):
            continue
        x = movers.load_exposure(f"data/roman/l2/{e['obs_id']}_cal.asdf")
        if abs(x["t"] - t) > 1e-4:
            continue
        px, py = x["wcs"].invert(ra, dec)
        best = (x, int(round(float(px))), int(round(float(py))), e["filter"])
        break
    if best is None:
        continue
    x, px, py, f = best
    s = x["data"][py - 30:py + 31, px - 30:px + 31]
    lo, hi = np.nanpercentile(s, [20, 99.7])
    im = Image.fromarray((np.clip((s - lo) / (hi - lo + 1e-9), 0, 1) * 255).astype(np.uint8)[::-1]).resize((183, 183), Image.LANCZOS).convert("RGB")
    d = ImageDraw.Draw(im)
    d.ellipse((91 - 14, 91 - 14, 91 + 14, 91 + 14), outline=(255, 200, 0))
    d.text((4, 4), f"{f}  +{(t - a['t'][0]) * 24:.2f} h", fill=(255, 200, 0))
    tiles.append(im)
W = Image.new("RGB", (183 * len(tiles), 183 + 24), (12, 12, 16))
for i, im in enumerate(tiles):
    W.paste(im, (183 * i, 24))
ImageDraw.Draw(W).text((6, 6), f"Asteroid {a['known']} tracked by roman-scan across {a['arc_hours']} h in 3 Roman filters, {a['n_det']} detections, path residual {a['max_resid']}\"", fill=(230, 230, 230))
W.save(out); print(out, len(tiles))
