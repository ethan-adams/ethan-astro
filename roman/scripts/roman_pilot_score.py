"""Score blind pilot scans against the planted answer key.

Recall: a plant counts as found if any flag lands within (plant radius + 40 px) of it.
Flags elsewhere are not called false: the tiles are real sky and may hold real oddities,
so we report how many flags each model raises per tile and how often models agree.

    python -I scripts/roman_pilot_score.py
"""
import glob
import json
import os
from collections import defaultdict

import numpy as np

HERE = os.path.dirname(__file__)
RES = os.path.join(HERE, "..", "results", "claude_pilot")


def load_scan(path):
    out = {}
    for line in open(path):
        line = line.strip()
        if not line:
            continue
        try:
            d = json.loads(line)
        except json.JSONDecodeError:
            continue
        out[d["tile"]] = d
    return out


def main():
    truth = {t["pilot_id"]: t for t in json.load(open(os.path.join(RES, "pilot_truth.json")))}
    scans = {os.path.basename(p)[11:-6]: load_scan(p) for p in sorted(glob.glob(os.path.join(RES, "pilot_scan_*.jsonl")))}
    summary = {}
    for model, scan in scans.items():
        found = defaultdict(lambda: [0, 0])
        cls_ok = 0
        nflags_clean, nflags_planted, other_flags = [], [], []
        for pid, t in truth.items():
            s = scan.get(pid)
            flags = (s or {}).get("flags", [])
            p = t["planted"]
            if p is None:
                nflags_clean.append(len(flags))
                continue
            nflags_planted.append(len(flags))
            key = (p["kind"], p["level"])
            found[key][1] += 1
            hit = [f for f in flags if np.hypot(f.get("x", -1e9) - p["x"], f.get("y", -1e9) - p["y"]) <= p["r"] + 40]
            if hit:
                found[key][0] += 1
                cls_ok += any(f.get("class") == p["kind"] for f in hit)
            other_flags.append(len(flags) - len(hit))
        by_kind = {k: [sum(found[(k, lv)][0] for lv in ("faint", "medium", "bright")),
                       sum(found[(k, lv)][1] for lv in ("faint", "medium", "bright"))]
                   for k in sorted({k for k, _ in found})}
        by_level = {lv: [sum(v[0] for (k, l), v in found.items() if l == lv),
                         sum(v[1] for (k, l), v in found.items() if l == lv)] for lv in ("faint", "medium", "bright")}
        tot = [sum(v[0] for v in found.values()), sum(v[1] for v in found.values())]
        summary[model] = dict(tiles_scanned=len(scan), recall=tot, recall_by_kind=by_kind, recall_by_level=by_level,
                              class_right_when_found=cls_ok,
                              flags_per_clean_tile=round(float(np.mean(nflags_clean or [0])), 2),
                              other_flags_per_planted_tile=round(float(np.mean(other_flags or [0])), 2))
    # agreement on real (non-planted) flags between models, within 40 px
    models = list(scans)
    agree = {}
    for i, a in enumerate(models):
        for b in models[i + 1:]:
            n = m = 0
            for pid, t in truth.items():
                fa = (scans[a].get(pid) or {}).get("flags", [])
                fb = (scans[b].get(pid) or {}).get("flags", [])
                for f in fa:
                    n += 1
                    m += any(np.hypot(f.get("x", 0) - g.get("x", 1e9), f.get("y", 0) - g.get("y", 1e9)) < 40 for g in fb)
            agree[f"{a} flags also flagged by {b}"] = f"{m}/{n}"
    out = dict(models=summary, agreement=agree)
    json.dump(out, open(os.path.join(RES, "pilot_score.json"), "w"), indent=1)
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
