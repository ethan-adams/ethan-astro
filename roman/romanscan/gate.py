"""Injection-recovery gate: how often does each detector find a planted object, by strength and field?

    uv run python -m romanscan.gate mono_dot [--tiles 30] [--split tune|test]

Tiles are real 1024x1024 windows from all six images, chosen by a fixed seed and split into
a TUNE half (used while choosing thresholds) and a TEST half (only read to report the final
numbers), so thresholds are not fitted to the very tiles that grade them.
For each tile: run the detector on the clean window, plant objects at several strengths,
run again, and count a plant as found if a detection lands within its radius. Detections in
the clean window are real-sky flags; new detections away from plants are spurious.
"""
import argparse
import csv
import glob
import hashlib
import json
import os
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from . import fields, inject

STRENGTHS = {"mono_dot": [3, 5, 8, 12, 20], "mono_streak": [3, 5, 8, 12, 20],
             "lsb": [0.5, 1, 2, 3, 5], "arc": [2, 3, 5, 8, 12]}


def detector_for(kind):
    if kind.startswith("mono"):
        from .detect import mono
        return mono.detect
    if kind == "lsb":
        from .detect import lsb
        return lsb.detect
    if kind == "arc":
        from .detect import arcs
        return arcs.detect
    raise ValueError(kind)


def gate_tiles(n_per_field, split):
    rows = []
    for p in sorted(glob.glob(os.path.join(fields.DATA, "tiles", "index_*.csv"))):
        rows += [r for r in csv.DictReader(open(p)) if r["kept"] == "1" and float(r["blank"]) < 0.2]
    out = []
    for rel in sorted(fields.NAMES):
        pool = [r for r in rows if r["field"] == rel]
        # deterministic split by hash of tile id
        pool = [r for r in pool if (int(hashlib.sha1(r["tile"].encode()).hexdigest(), 16) % 2 == 0) == (split == "tune")]
        rng = np.random.default_rng(int(rel))
        idx = rng.choice(len(pool), size=min(n_per_field, len(pool)), replace=False)
        out += [pool[i] for i in sorted(idx)]
    return out


def run_tile(args):
    row, kind, seed = args
    det = detector_for(kind)
    rgb = fields.read_window(row["field"], int(row["y0"]), int(row["x0"]), 1024, 1024)
    clean = det(rgb)
    rng = np.random.default_rng(seed)
    img, truth = inject.plant_many(rgb, rng, kind, STRENGTHS[kind])
    found = det(img)
    used = set()
    for t in truth:
        t["found"] = False
        for i, d in enumerate(found):
            if np.hypot(d["x"] - t["x"], d["y"] - t["y"]) <= t["r"]:
                t["found"] = True
                used.add(i)
    spurious = sum(1 for i, d in enumerate(found) if i not in used and
                   not any(np.hypot(d["x"] - c["x"], d["y"] - c["y"]) <= 4 for c in clean))
    return dict(tile=row["tile"], field=row["field"], n_clean=len(clean), spurious=spurious, truth=truth)


def summarize(kind, results):
    ks = STRENGTHS[kind]
    by = defaultdict(lambda: [0, 0])
    for r in results:
        for t in r["truth"]:
            for key in (("all", t["k"]), (r["field"], t["k"])):
                by[key][0] += t["found"]
                by[key][1] += 1
    table = {}
    for f in ["all"] + sorted(fields.NAMES):
        table[f] = {str(k): (round(by[(f, k)][0] / by[(f, k)][1], 3) if by[(f, k)][1] else None) for k in ks}
    clean = defaultdict(list)
    spur = defaultdict(list)
    for r in results:
        clean[r["field"]].append(r["n_clean"])
        spur[r["field"]].append(r["spurious"])
    return dict(kind=kind, strengths=ks, recall=table,
                n_plants=sum(len(r["truth"]) for r in results),
                real_flags_per_tile={f: round(float(np.mean(v)), 2) for f, v in sorted(clean.items())},
                spurious_per_tile={f: round(float(np.mean(v)), 2) for f, v in sorted(spur.items())})


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("kind", choices=list(STRENGTHS))
    ap.add_argument("--tiles", type=int, default=30, help="tiles per field")
    ap.add_argument("--split", default="tune", choices=["tune", "test"])
    ap.add_argument("--workers", type=int, default=8)
    a = ap.parse_args()
    tiles = gate_tiles(a.tiles, a.split)
    jobs = [(t, a.kind, 1000 + i) for i, t in enumerate(tiles)]
    with ProcessPoolExecutor(a.workers) as ex:
        results = list(ex.map(run_tile, jobs, chunksize=2))
    s = summarize(a.kind, results)
    os.makedirs(os.path.join(fields.REPO, "results"), exist_ok=True)
    out = os.path.join(fields.REPO, "results", f"gate_{a.kind}_{a.split}.json")
    json.dump(dict(summary=s, tiles=results), open(out, "w"), indent=1, default=float)
    print(json.dumps(s, indent=1))


if __name__ == "__main__":
    main()
