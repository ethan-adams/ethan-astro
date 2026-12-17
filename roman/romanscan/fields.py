"""The six Roman first-light images: where they are, how to read a window, pixel to sky."""
import functools
import glob
import os
import warnings

import numpy as np

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))  # the roman/ project folder
TOP = os.path.dirname(REPO)
DATA = os.environ.get("ROMANSCAN_DATA", os.path.join(TOP, "data", "roman"))

NAMES = {"207": "Fornax A", "208": "Orion Nebula", "209": "Galactic Center",
         "210": "LMC Bar", "211": "Gum 31", "212": "Abell 3128"}
# Colour assignment from the AVM metadata (same for every image): channel -> filter(s).
# The F146 layer is a luminosity layer over all three.
CHANNELS = {"R": "F158+F213", "G": "F106", "B": "F062"}


def tiff_path(rel):
    hits = glob.glob(os.path.join(DATA, f"STSCI_PR_2026-{rel}", "*.tif"))
    if not hits:
        raise FileNotFoundError(f"no TIFF for release {rel} under {DATA}")
    return hits[0]


@functools.lru_cache(maxsize=None)
def open_image(rel):
    """Lazy (zarr) view of the full RGB image, shape (H, W, 3) uint8."""
    import tifffile
    import zarr
    return zarr.open(tifffile.imread(tiff_path(rel), aszarr=True), mode="r")


@functools.lru_cache(maxsize=None)
def wcs(rel):
    """AVM WCS rescaled to the delivered image size (208 and 209 were shrunk after solving)."""
    import pyavm
    warnings.filterwarnings("ignore")
    path = tiff_path(rel)
    H, W = open_image(rel).shape[:2]
    avm = pyavm.AVM.from_image(path)
    w = avm.to_wcs()
    rx = float(avm.Spatial.ReferenceDimension[0]) / W
    ry = float(avm.Spatial.ReferenceDimension[1]) / H
    if abs(rx - 1) > 1e-6 or abs(ry - 1) > 1e-6:
        w.wcs.crpix = [(w.wcs.crpix[0] - 0.5) / rx + 0.5, (w.wcs.crpix[1] - 0.5) / ry + 0.5]
        if w.wcs.has_cd():
            w.wcs.cd = w.wcs.cd * np.array([[rx, ry], [rx, ry]])
        else:
            w.wcs.cdelt = w.wcs.cdelt * np.array([rx, ry])
    return w


def pixel_scale_arcsec(rel):
    from astropy.wcs.utils import proj_plane_pixel_scales
    return float(np.mean(proj_plane_pixel_scales(wcs(rel))) * 3600)


def pix_to_sky(rel, col, row):
    """Image (col, row) with row 0 at the top, to (RA, Dec) degrees. Accepts arrays."""
    H = open_image(rel).shape[0]
    col = np.atleast_1d(np.asarray(col, float))
    row = np.atleast_1d(np.asarray(row, float))
    ra, dec = wcs(rel).all_pix2world(col + 1, H - row, 1)
    return ra, dec


def read_window(rel, y0, x0, h, w):
    return np.asarray(open_image(rel)[y0:y0 + h, x0:x0 + w])


def sky_to_pix(rel, ra, dec):
    """(RA, Dec) degrees to image (col, row) with row 0 at the top."""
    H = open_image(rel).shape[0]
    x, y = wcs(rel).all_world2pix(np.atleast_1d(ra), np.atleast_1d(dec), 1)
    return x - 1, H - y


def cutout(rel, ra, dec, half=48):
    """Press-image cutout centred on a sky position (zero-padded at the image edge)."""
    H, W = open_image(rel).shape[:2]
    x, y = sky_to_pix(rel, ra, dec)
    x, y = int(round(float(x[0]))), int(round(float(y[0])))
    out = np.zeros((2 * half, 2 * half, 3), np.uint8)
    y0, y1, x0, x1 = max(0, y - half), min(H, y + half), max(0, x - half), min(W, x + half)
    if y1 > y0 and x1 > x0:
        out[y0 - (y - half):y1 - (y - half), x0 - (x - half):x1 - (x - half)] = read_window(rel, y0, x0, y1 - y0, x1 - x0)
    return out
