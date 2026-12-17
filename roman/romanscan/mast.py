"""Fetch Roman's calibrated (level 3) source catalogues for a field from MAST.

Each level 3 product is one sky cell (about 5 arcmin square) in one filter from one visit,
with a parquet catalogue of every detected source (PSF and Kron photometry, shapes, flags).
We keep an inventory (obs table with time and footprint) so later steps know which filters
covered which part of the sky, and when.

    uv run python -m romanscan.mast 212
"""
import json
import os
import sys
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import requests

from . import fields

DL = "https://mast.stsci.edu/api/v0.1/Download/file?uri="


def field_center_radius(rel):
    """Sky centre and a radius that encloses the press image."""
    H, W = fields.open_image(rel).shape[:2]
    ra, dec = fields.pix_to_sky(rel, [W / 2, 0, W, 0, W], [H / 2, 0, 0, H, H])
    from astropy.coordinates import SkyCoord
    c = SkyCoord(ra, dec, unit="deg")
    return float(ra[0]), float(dec[0]), float(c[0].separation(c[1:]).deg.max())


def inventory(rel):
    from astroquery.mast import Observations
    ra, dec, rad = field_center_radius(rel)
    o = Observations.query_criteria(coordinates=f"{ra} {dec}", radius=f"{rad:.4f} deg",
                                    obs_collection="ROMAN", calib_level=3, dataproduct_type="image")
    rows = []
    for r in o:
        rows.append(dict(obs_id=str(r["obs_id"]), obsid=str(r["obsid"]), filter=str(r["filters"]),
                         t_min=float(r["t_min"]), t_max=float(r["t_max"]), exptime=float(r["t_exptime"]),
                         s_region=str(r["s_region"]), proposal=str(r["proposal_id"])))
    return dict(rel=rel, center=[ra, dec], radius_deg=rad, n=len(rows), obs=rows)


def fetch(rel, workers=8):
    out = os.path.join(fields.DATA, "mast", rel)
    os.makedirs(out, exist_ok=True)
    inv_path = os.path.join(out, "inventory.json")
    if os.path.exists(inv_path):
        inv = json.load(open(inv_path))
    else:
        inv = inventory(rel)
        json.dump(inv, open(inv_path, "w"), indent=1)
    jobs = [(o["obs_id"], os.path.join(out, o["obs_id"] + "_cat.parquet")) for o in inv["obs"]]
    todo = [j for j in jobs if not (os.path.exists(j[1]) and os.path.getsize(j[1]) > 0)]
    print(f"{rel}: {len(jobs)} catalogues, {len(todo)} to fetch", flush=True)

    def get(job):
        obs_id, path = job
        uri = f"mast:ROMAN/product/{obs_id}_cat.parquet"
        for attempt in range(4):
            try:
                r = requests.get(DL + uri, timeout=120)
                if r.status_code == 200 and len(r.content) > 0:
                    tmp = path + ".part"
                    open(tmp, "wb").write(r.content)
                    os.replace(tmp, path)
                    return obs_id, len(r.content)
                if r.status_code == 404:
                    return obs_id, -404
            except requests.RequestException:
                pass
        return obs_id, -1

    sizes = []
    with ThreadPoolExecutor(workers) as ex:
        for i, (obs_id, n) in enumerate(ex.map(get, todo)):
            sizes.append(n)
            if (i + 1) % 25 == 0:
                print(f"  {i + 1}/{len(todo)}", flush=True)
    bad = sum(1 for s in sizes if s < 0)
    print(f"{rel}: done, {bad} failed, {sum(s for s in sizes if s > 0) / 1e6:.0f} MB", flush=True)
    return inv


if __name__ == "__main__":
    for rel in sys.argv[1:]:
        fetch(rel)
