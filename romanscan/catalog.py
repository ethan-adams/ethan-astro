"""Merge Roman level 3 sky-cell catalogues into one multi-filter source list for a field.

detections: every row of every catalogue, with filter, visit time, sky cell, and how far the
            source sits from its cell edge. Duplicates from overlapping cells (same filter,
            same visit) are removed, keeping the copy farthest from an edge.
sources:    detections linked across filters and visits by friends-of-friends within LINK
            arcsec. Each source gets per-filter best flux, error and S/N, and which filters
            covered its position at all (from the observation footprints), so "not detected"
            can be told apart from "not observed".

    uv run python -m romanscan.catalog 212
"""
import glob
import json
import os
import sys

import numpy as np
import pandas as pd
from matplotlib.path import Path
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree

from . import fields

LINK = 0.15          # arcsec, friends-of-friends linking length
DEDUP = 0.08         # arcsec, same filter and visit, overlapping cells
CELL_PX = 5000       # level 3 sky cells are about 5000 px square
KEEP = ["ra_psf", "dec_psf", "psf_flux", "psf_flux_err", "kron_flux", "kron_flux_err", "kron_abmag",
        "aper02_flux", "aper02_flux_err", "segment_area", "ellipticity", "orientation_sky", "semimajor",
        "semiminor", "fwhm", "sharpness", "roundness1", "is_extended", "fluxfrac_radius_50",
        "warning_flags", "image_flags", "psf_flags", "psf_gof", "x_psf", "y_psf"]
FILTERS = ["F062", "F087", "F106", "F129", "F146", "F158", "F184", "F213"]


def tangent(ra, dec, ra0, dec0):
    """Gnomonic projection to arcsec offsets (good to far below a milliarcsec over a degree)."""
    ra, dec, ra0, dec0 = map(np.radians, (ra, dec, ra0, dec0))
    cosc = np.sin(dec0) * np.sin(dec) + np.cos(dec0) * np.cos(dec) * np.cos(ra - ra0)
    x = np.cos(dec) * np.sin(ra - ra0) / cosc
    y = (np.cos(dec0) * np.sin(dec) - np.sin(dec0) * np.cos(dec) * np.cos(ra - ra0)) / cosc
    return np.degrees(x) * 3600, np.degrees(y) * 3600


def polygon(s_region):
    v = [float(t) for t in s_region.replace("POLYGON", "").replace("ICRS", "").split()]
    return np.array(v).reshape(-1, 2)


def load_detections(rel):
    d = os.path.join(fields.DATA, "mast", rel)
    inv = json.load(open(os.path.join(d, "inventory.json")))
    parts = []
    for o in inv["obs"]:
        p = os.path.join(d, o["obs_id"] + "_cat.parquet")
        if not os.path.exists(p):
            continue
        t = pd.read_parquet(p, columns=KEEP)
        t["filter"] = o["filter"]
        t["t_mid"] = 0.5 * (o["t_min"] + o["t_max"])
        t["visit"] = o["obs_id"].split("_")[2]
        t["cell"] = o["obs_id"].split("_")[3]
        t["obs_id"] = o["obs_id"]
        t["edge_px"] = np.minimum.reduce([t.x_psf, t.y_psf, CELL_PX - t.x_psf, CELL_PX - t.y_psf])
        parts.append(t)
    det = pd.concat(parts, ignore_index=True)
    det = det[np.isfinite(det.ra_psf) & np.isfinite(det.dec_psf)].reset_index(drop=True)
    return det, inv


def dedup(det, ra0, dec0):
    x, y = tangent(det.ra_psf.values, det.dec_psf.values, ra0, dec0)
    keep = np.ones(len(det), bool)
    for _, g in det.groupby(["filter", "visit"]):
        idx = g.index.values
        tree = cKDTree(np.c_[x[idx], y[idx]])
        for i, j in tree.query_pairs(DEDUP):
            a, b = idx[i], idx[j]
            if det.cell[a] == det.cell[b]:
                continue
            loser = a if det.edge_px[a] < det.edge_px[b] else b
            keep[loser] = False
    return det[keep].reset_index(drop=True)


def link(det, ra0, dec0):
    x, y = tangent(det.ra_psf.values, det.dec_psf.values, ra0, dec0)
    pairs = cKDTree(np.c_[x, y]).query_pairs(LINK, output_type="ndarray")
    n = len(det)
    g = coo_matrix((np.ones(len(pairs)), (pairs[:, 0], pairs[:, 1])), shape=(n, n))
    _, lab = connected_components(g, directed=False)
    return lab


def coverage(src_ra, src_dec, inv, ra0, dec0):
    """For each source and filter: number of separate visits whose footprint contains it."""
    sx, sy = tangent(src_ra, src_dec, ra0, dec0)
    pts = np.c_[sx, sy]
    cov = {}
    for f in sorted({o["filter"] for o in inv["obs"]}):
        visits = {}
        for o in inv["obs"]:
            if o["filter"] != f:
                continue
            poly = polygon(o["s_region"])
            px, py = tangent(poly[:, 0], poly[:, 1], ra0, dec0)
            inside = Path(np.c_[px, py]).contains_points(pts)
            v = o["obs_id"].split("_")[2]
            visits[v] = visits.get(v, np.zeros(len(pts), bool)) | inside
        cov[f] = np.sum(list(visits.values()), axis=0)
    return cov


def build(rel):
    det, inv = load_detections(rel)
    ra0, dec0 = inv["center"]
    n0 = len(det)
    det = dedup(det, ra0, dec0)
    det["src"] = link(det, ra0, dec0)
    det["snr"] = det.psf_flux / det.psf_flux_err.replace(0, np.nan)
    # per source: position = S/N-weighted mean
    w = det.snr.clip(lower=1).fillna(1)
    g = det.assign(wra=det.ra_psf * w, wdec=det.dec_psf * w, w=w).groupby("src")
    src = pd.DataFrame({"ra": g.wra.sum() / g.w.sum(), "dec": g.wdec.sum() / g.w.sum(),
                        "n_det": g.size(), "n_filters": g["filter"].nunique()})
    # per filter: best (highest S/N) detection
    best = det.sort_values("snr", ascending=False).drop_duplicates(["src", "filter"])
    for f in FILTERS:
        b = best[best["filter"] == f].set_index("src")
        if len(b) == 0:
            continue
        for col in ("psf_flux", "psf_flux_err", "snr", "kron_flux", "kron_abmag"):
            src[f"{f}_{col}"] = b[col]
        src[f"{f}_nvisit_det"] = det[det["filter"] == f].groupby("src").visit.nunique()
    shape = best.drop_duplicates("src").set_index("src")
    for col in ("ellipticity", "orientation_sky", "semimajor", "fwhm", "sharpness", "roundness1",
                "is_extended", "fluxfrac_radius_50", "psf_gof", "segment_area"):
        src[col] = shape[col]
    cov = coverage(src.ra.values, src.dec.values, inv, ra0, dec0)
    for f, v in cov.items():
        src[f"{f}_nvisit_cov"] = v
    out = os.path.join(fields.DATA, "catalog")
    os.makedirs(out, exist_ok=True)
    det.to_parquet(os.path.join(out, f"{rel}_detections.parquet"))
    src.reset_index().to_parquet(os.path.join(out, f"{rel}_sources.parquet"))
    print(f"{rel}: {n0} rows, {len(det)} after cell dedup, {len(src)} sources; "
          f"filters {sorted(cov)}", flush=True)
    return det, src


if __name__ == "__main__":
    for rel in sys.argv[1:]:
        build(rel)
