"""Cut the Roman first-light press TIFFs into native-resolution tiles for an exhaustive by-eye scan.

Each tile is 1024x1024 image pixels (about 1.15 megapixels, so a vision model sees it
without downsampling), with 128 px overlap so nothing small is lost on a seam. Tiles that
are mostly mosaic padding are skipped. Every tile gets its sky position from the image's
AVM metadata, so anything flagged in a tile can be turned into RA/Dec.

Usage:
    python -I scripts/roman_tiles.py            # all six fields
    python -I scripts/roman_tiles.py 212 207    # some fields
Outputs (gitignored): data/roman/tiles/<rel>/<rel>_r###_c###.jpg, data/roman/tiles/index.csv,
data/roman/tiles/<rel>_overview.jpg
"""
import csv
import glob
import os
import sys
import warnings
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pyavm
import tifffile
import zarr
from PIL import Image

warnings.filterwarnings("ignore")
ROOT = os.path.join(os.path.dirname(__file__), "..", "..", "data", "roman")
OUT = os.path.join(ROOT, "tiles")
TILE, STRIDE = 1024, 896
NAMES = {"207": "Fornax A", "208": "Orion Nebula", "209": "Galactic Center",
         "210": "LMC Bar", "211": "Gum 31", "212": "Abell 3128"}


def image_wcs(path, shape):
    """AVM WCS rescaled to the delivered image size (208 and 209 were shrunk after solving)."""
    avm = pyavm.AVM.from_image(path)
    w = avm.to_wcs()
    rx = float(avm.Spatial.ReferenceDimension[0]) / shape[1]
    ry = float(avm.Spatial.ReferenceDimension[1]) / shape[0]
    if abs(rx - 1) > 1e-6 or abs(ry - 1) > 1e-6:
        w.wcs.crpix = [(w.wcs.crpix[0] - 0.5) / rx + 0.5, (w.wcs.crpix[1] - 0.5) / ry + 0.5]
        if w.wcs.has_cd():
            w.wcs.cd = w.wcs.cd * np.array([[rx, ry], [rx, ry]])
        else:
            w.wcs.cdelt = w.wcs.cdelt * np.array([rx, ry])
    return w


def pix_to_sky(w, H, col, row):
    """Image (col,row), row 0 at top, to RA/Dec. AVM/FITS y runs bottom-up."""
    ra, dec = w.all_pix2world([[col + 1, H - row]], 1)[0]
    return float(ra), float(dec)


def tile_field(rel):
    path = glob.glob(os.path.join(ROOT, f"STSCI_PR_2026-{rel}", "*.tif"))[0]
    store = tifffile.imread(path, aszarr=True)
    arr = zarr.open(store, mode="r")
    H, W = arr.shape[:2]
    w = image_wcs(path, (H, W))
    odir = os.path.join(OUT, rel)
    os.makedirs(odir, exist_ok=True)
    rows = []
    ov_scale = 32
    overview = np.zeros((H // ov_scale + 1, W // ov_scale + 1, 3), np.uint8)
    ys = list(range(0, max(H - TILE, 0) + 1, STRIDE))
    if ys[-1] + TILE < H:
        ys.append(H - TILE)
    xs = list(range(0, max(W - TILE, 0) + 1, STRIDE))
    if xs[-1] + TILE < W:
        xs.append(W - TILE)
    for ri, y0 in enumerate(ys):
        band = np.asarray(arr[y0:y0 + TILE])
        sub = band[::ov_scale, ::ov_scale]
        oy = y0 // ov_scale
        overview[oy:oy + sub.shape[0], :sub.shape[1]] = sub[: overview.shape[0] - oy]
        for ci, x0 in enumerate(xs):
            t = band[:, x0:x0 + TILE]
            lum = t.mean(axis=2)
            blank = float((lum < 3).mean())
            tid = f"{rel}_r{ri:03d}_c{ci:03d}"
            ra, dec = pix_to_sky(w, H, x0 + TILE / 2, y0 + TILE / 2)
            keep = blank < 0.9 and lum.std() > 0.5
            if keep:
                Image.fromarray(t).save(os.path.join(odir, tid + ".jpg"), quality=92)
            rows.append(dict(tile=tid, field=rel, name=NAMES[rel], x0=x0, y0=y0, w=TILE, h=TILE,
                             ra=round(ra, 6), dec=round(dec, 6), blank=round(blank, 3),
                             mean=round(float(lum.mean()), 1), std=round(float(lum.std()), 1),
                             kept=int(keep)))
        print(f"{rel}: band {ri + 1}/{len(ys)}", flush=True)
    Image.fromarray(overview).save(os.path.join(OUT, f"{rel}_overview.jpg"), quality=88)
    with open(os.path.join(OUT, f"index_{rel}.csv"), "w", newline="") as f:
        cw = csv.DictWriter(f, fieldnames=list(rows[0]))
        cw.writeheader()
        cw.writerows(rows)
    return rel, len(rows), sum(r["kept"] for r in rows), (H, W)


def main():
    rels = sys.argv[1:] or sorted(NAMES)
    os.makedirs(OUT, exist_ok=True)
    with ProcessPoolExecutor(max_workers=3) as ex:
        for rel, n, k, shape in ex.map(tile_field, rels):
            print(f"DONE {rel} {NAMES[rel]}: {k}/{n} tiles kept, image {shape}", flush=True)
    allrows = []
    for p in sorted(glob.glob(os.path.join(OUT, "index_*.csv"))):
        with open(p) as f:
            allrows += list(csv.DictReader(f))
    with open(os.path.join(OUT, "index.csv"), "w", newline="") as f:
        cw = csv.DictWriter(f, fieldnames=list(allrows[0]))
        cw.writeheader()
        cw.writerows(allrows)
    print("TOTAL kept", sum(int(r["kept"]) for r in allrows), "of", len(allrows))


if __name__ == "__main__":
    main()
