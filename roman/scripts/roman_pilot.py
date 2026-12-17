"""Build a blind pilot set to measure how well a by-eye tile scan finds things.

Picks tiles from every field, plants synthetic objects in about half of them (lensed arcs,
faint diffuse galaxies, moving-asteroid colour triplets, knotty jets) at three brightness
levels, and renames everything to random ids so the scanner cannot tell which tiles were
touched. The answer key goes to results/roman/pilot_truth.json; the scanner only ever sees
data/roman/pilot/*.jpg.

    python -I scripts/roman_pilot.py [n_tiles]
"""
import csv
import glob
import json
import os
import random
import secrets
import sys

import numpy as np
from PIL import Image

HERE = os.path.dirname(__file__)
TILES = os.path.join(HERE, "..", "..", "data", "roman", "tiles")
PILOT = os.path.join(HERE, "..", "..", "data", "roman", "pilot")
TRUTH = os.path.join(HERE, "..", "results", "claude_pilot", "pilot_truth.json")
LEVELS = {"faint": 0.35, "medium": 0.7, "bright": 1.2}


def gauss_stamp(img, cx, cy, sig, amp, color):
    H, W, _ = img.shape
    r = int(4 * sig) + 2
    x0, x1, y0, y1 = max(0, int(cx) - r), min(W, int(cx) + r), max(0, int(cy) - r), min(H, int(cy) + r)
    yy, xx = np.mgrid[y0:y1, x0:x1]
    g = np.exp(-((xx - cx) ** 2 + (yy - cy) ** 2) / (2 * sig ** 2)) * amp
    img[y0:y1, x0:x1] += g[..., None] * np.asarray(color)[None, None, :]


def plant(img, kind, level, rng):
    a = LEVELS[level]
    cx, cy = rng.uniform(150, 874), rng.uniform(150, 874)
    if kind == "lens_arc":
        R, span, th0 = rng.uniform(40, 110), rng.uniform(0.5, 1.3), rng.uniform(0, 2 * np.pi)
        # surface brightness from the distance to the arc, so overlapping samples cannot pile up
        yy, xx = np.mgrid[0:img.shape[0], 0:img.shape[1]]
        rr = np.hypot(xx - cx, yy - cy)
        th = (np.arctan2(yy - cy, xx - cx) - th0) % (2 * np.pi)
        along = np.clip(th / span, 0, 1)
        inside = th <= span
        taper = np.where(inside, np.sin(np.pi * along) ** 0.5, 0.0)
        prof = np.exp(-((rr - R) ** 2) / (2 * 1.8 ** 2)) * taper * 70 * a
        img += prof[..., None] * np.array([0.75, 0.85, 1.0])[None, None, :]
        # a modest host galaxy at the arc centre
        gauss_stamp(img, cx, cy, 6, 140 * a, (1.0, 0.85, 0.6))
        return dict(x=cx, y=cy, r=R)
    if kind == "lsb_galaxy":
        gauss_stamp(img, cx, cy, rng.uniform(25, 45), 40 * a, (0.95, 0.9, 0.95))
        return dict(x=cx, y=cy, r=60)
    if kind == "moving_object":
        ang = rng.uniform(0, 2 * np.pi)
        step = rng.uniform(5, 12)
        for k, col in enumerate([(0.3, 0.5, 1.0), (0.4, 1.0, 0.4), (1.0, 0.35, 0.25)]):
            gauss_stamp(img, cx + k * step * np.cos(ang), cy + k * step * np.sin(ang), 1.4, 220 * a, col)
        return dict(x=cx + step * np.cos(ang), y=cy + step * np.sin(ang), r=2 * step)
    if kind == "jet_outflow":
        ang = rng.uniform(0, 2 * np.pi)
        L = rng.uniform(60, 160)
        for s in np.linspace(-L / 2, L / 2, 9):
            gauss_stamp(img, cx + s * np.cos(ang), cy + s * np.sin(ang), rng.uniform(1.5, 3), 90 * a, (1.0, 0.45, 0.3))
        return dict(x=cx, y=cy, r=L / 2)
    raise ValueError(kind)


def main():
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 60
    rng = np.random.default_rng(20261217)
    random.seed(20261217)
    rows = []
    for p in sorted(glob.glob(os.path.join(TILES, "index_*.csv"))):
        rows += [r for r in csv.DictReader(open(p)) if r["kept"] == "1"]
    fields = sorted({r["field"] for r in rows})
    per = max(1, n // len(fields))
    pick = []
    for f in fields:
        pool = [r for r in rows if r["field"] == f and float(r["blank"]) < 0.3]
        pick += random.sample(pool, min(per, len(pool)))
    random.shuffle(pick)
    os.makedirs(PILOT, exist_ok=True)
    for old in glob.glob(os.path.join(PILOT, "*.jpg")):
        os.remove(old)
    kinds = ["lens_arc", "lsb_galaxy", "moving_object", "jet_outflow"]
    truth = []
    for i, r in enumerate(pick):
        pid = "p" + secrets.token_hex(4)
        img = np.asarray(Image.open(os.path.join(TILES, r["field"], r["tile"] + ".jpg")), float)
        planted = None
        if i % 2 == 0:
            kind = kinds[(i // 2) % len(kinds)]
            level = list(LEVELS)[(i // 8) % 3]
            planted = dict(kind=kind, level=level, **plant(img, kind, level, rng))
        Image.fromarray(np.clip(img, 0, 255).astype(np.uint8)).save(os.path.join(PILOT, pid + ".jpg"), quality=92)
        truth.append(dict(pilot_id=pid, tile=r["tile"], field=r["field"], planted=planted))
    os.makedirs(os.path.dirname(TRUTH), exist_ok=True)
    json.dump(truth, open(TRUTH, "w"), indent=1)
    print(len(truth), "pilot tiles,", sum(t["planted"] is not None for t in truth), "with plants, fields", fields)


if __name__ == "__main__":
    main()
