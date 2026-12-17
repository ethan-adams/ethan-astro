"""Difference imaging: subtract the static sky so only things that moved or changed remain.

For each detector image T, every other exposure that overlaps it (same filter, so the same
calibrated units) is resampled onto T's pixel grid, the stack is median-combined into a
template, and the template is subtracted. Stars and galaxies cancel. A moving asteroid is
in a different place in every exposure, so it survives as a positive residual in T.

Residual detections are rejected when they are:
  - dipoles (a strong negative right next to the positive: misalignment of a star),
  - on top of a bright template source (imperfect subtraction of a bright star),
  - on pixels the pipeline marked unusable, or where no template exists.

    uv run python -m romanscan.diffim data/roman/l2/gc_61325_F106.json
"""
import json
import os
import sys
import warnings

import numpy as np

DET_SIGMA = 5.0
MIN_AREA = 4
DIPOLE_FRAC = 0.5      # reject if the most negative pixel within 4 px is below -this x the peak
BRIGHT_TEMPLATE = 30.0  # reject if the template at the peak is above this x the diff noise
BAD_BITS = 1 | 2 | 1024 | 2048  # DO_NOT_USE, SATURATED, DEAD, HOT


def _load(path):
    import asdf
    import sep
    from astropy.wcs import WCS
    warnings.filterwarnings("ignore")
    af = asdf.open(path, lazy_load=False)
    r = af.tree["roman"]
    data = np.asarray(r["data"], np.float32)
    err = np.asarray(r["err"], np.float32)
    dq = np.asarray(r["dq"]).astype(np.int64)
    gw = r["meta"]["wcs"]
    H, W = data.shape
    w = WCS(gw.to_fits_sip(degree=5, max_pix_error=0.01, bounding_box=((0, W - 1), (0, H - 1))))
    t = 0.5 * (float(r["meta"]["exposure"]["start_time"].mjd) + float(r["meta"]["exposure"]["end_time"].mjd))
    af.close()
    bad = ((dq & BAD_BITS) > 0) | ~np.isfinite(data)
    d = np.where(bad, 0, data).astype(np.float64)
    bkg = sep.Background(d, mask=bad, bw=64, bh=64)
    sub = (d - bkg.back()).astype(np.float32)
    sub[bad] = np.nan
    return dict(sub=sub, err=err, bad=bad, wcs=w, t=t)


def _overlap(fa, fb):
    from matplotlib.path import Path
    va = np.array([float(t) for t in fa.replace("POLYGON", "").replace("ICRS", "").split()]).reshape(-1, 2)
    vb = np.array([float(t) for t in fb.replace("POLYGON", "").replace("ICRS", "").split()]).reshape(-1, 2)
    return Path(va).contains_points(vb).any() or Path(vb).contains_points(va).any()


def run(set_path):
    import sep
    from reproject import reproject_interp
    from .movers import exposure_key, sky_pa
    folder = os.path.dirname(set_path)
    exp = [e for e in json.load(open(set_path)) if os.path.exists(os.path.join(folder, e["obs_id"] + "_cal.asdf"))]
    cache = {}

    def get(e):
        if e["obs_id"] not in cache:
            cache[e["obs_id"]] = _load(os.path.join(folder, e["obs_id"] + "_cal.asdf"))
        return cache[e["obs_id"]]

    out = []
    for T in exp:
        tk = exposure_key(T["obs_id"])
        others = [O for O in exp if exposure_key(O["obs_id"]) != tk and _overlap(T["s_region"], O["s_region"])]
        if not others:
            continue
        t = get(T)
        H, W = t["sub"].shape
        stack = []
        for O in others:
            o = get(O)
            arr, foot = reproject_interp((o["sub"], o["wcs"]), t["wcs"], shape_out=(H, W), order="bilinear")
            arr[foot < 0.99] = np.nan
            stack.append(arr.astype(np.float32))
        stack = np.stack(stack)
        n = np.sum(np.isfinite(stack), axis=0)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            tmpl = np.nanmedian(stack, axis=0)
        diff = t["sub"] - tmpl
        valid = np.isfinite(diff) & (n >= 1)
        dz = np.where(valid, diff, 0).astype(np.float64)
        bk = sep.Background(dz, mask=~valid, bw=64, bh=64)
        rms = bk.rms()
        sep.set_extract_pixstack(5_000_000)
        obj = sep.extract(dz, DET_SIGMA, err=rms, mask=~valid, minarea=MIN_AREA)
        keep = []
        for k, (x, y) in enumerate(zip(obj["x"], obj["y"])):
            xi, yi = int(round(x)), int(round(y))
            if not (4 <= xi < W - 4 and 4 <= yi < H - 4):
                continue
            box = dz[yi - 4:yi + 5, xi - 4:xi + 5]
            peak = obj["peak"][k]
            if box.min() < -DIPOLE_FRAC * peak:
                continue
            if np.isfinite(tmpl[yi, xi]) and tmpl[yi, xi] > BRIGHT_TEMPLATE * rms[yi, xi]:
                continue
            keep.append(k)
        obj = obj[keep]
        flux, ferr, _ = sep.sum_circle(dz, obj["x"], obj["y"], 3.0, err=rms, mask=~valid)
        ra, dec = t["wcs"].all_pix2world(obj["x"], obj["y"], 0)

        class _W:  # adapter so movers.sky_pa can call wcs(x, y)
            def __call__(self, x, y):
                return t["wcs"].all_pix2world(x, y, 0)

        pa = sky_pa(_W(), obj["x"], obj["y"], obj["theta"]) if len(obj) else np.array([])
        out.append(dict(obs_id=T["obs_id"], key=tk, t=t["t"], n_template=len(others), ra=ra, dec=dec,
                        x=obj["x"], y=obj["y"], flux=flux, snr=flux / np.maximum(ferr, 1e-9),
                        elong=obj["a"] / np.maximum(obj["b"], 1e-3), pa=pa, footprint=T["s_region"]))
        print(f"{T['obs_id']}: template from {len(others)} images, {len(obj)} residual sources", flush=True)
        # keep memory bounded: drop images no longer needed by later targets
        if len(cache) > 12:
            for kk in list(cache)[:4]:
                cache.pop(kk)
    return out


def as_dets(res):
    """Group per-detector residual lists into per-exposure dicts, the shape movers.find_tracks uses."""
    from collections import defaultdict
    g = defaultdict(list)
    for r in res:
        g[r["key"]].append(r)
    dets = {}
    for k, rs in g.items():
        dets[k] = dict(ra=np.concatenate([r["ra"] for r in rs]), dec=np.concatenate([r["dec"] for r in rs]),
                       flux=np.concatenate([r["flux"] for r in rs]), snr=np.concatenate([r["snr"] for r in rs]),
                       elong=np.concatenate([r["elong"] for r in rs]), pa=np.concatenate([r["pa"] for r in rs]),
                       det=np.concatenate([np.full(len(r["ra"]), r["obs_id"], dtype=object) for r in rs]),
                       t=rs[0]["t"], filter="", footprints=[r["footprint"] for r in rs])
    return dets


if __name__ == "__main__":
    from . import movers
    res = run(sys.argv[1])
    stem = os.path.splitext(sys.argv[1])[0]
    np.savez(stem + "_diff.npz", res=np.array(res, dtype=object))
    dets = as_dets(res)
    tracks, c = movers.find_tracks(dets, static=False)
    print(f"{len(tracks)} tracks; {sum(t['trail_aligned'] >= 2 for t in tracks)} with >= 2 trailed detections")
    json.dump(dict(center=c, tracks=tracks), open(stem + "_tracks.json", "w"), indent=1)
