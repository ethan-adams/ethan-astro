"""Single-filter sources: things far brighter in one colour channel than any normal object allows.

Each channel of the composite is a different filter taken at a different time (blue F062,
green F106, red F158+F213). A star or galaxy shows in all of them, with a colour inside the
range that the tile's own bright sources span. Something much brighter in one channel than
that range allows either moved (an asteroid), changed (a flare, a supernova), emits in one
line (shocked gas in a jet), or is an artifact the pipeline missed. All worth knowing.

Method, all in DN of the high-passed, PSF-smoothed channel images (s) with local noise (n):
1. Peaks in channel c with s_c / n_c >= Z_DET.
2. Colour envelope from the tile itself: among bright sources (S/N >= 20 in c), the ratio
   s_o / s_c for each other channel o; take a low percentile, rho[c][o]. That is "the
   faintest that channel o ever is, relative to c, for real objects here".
3. Flag a peak if, in at least one other channel o whose envelope is informative
   (rho >= RHO_MIN), s_o + K * n_o < rho[c][o] * s_c: it is fainter in o than the extreme of
   the tile's own population, by K noise units. (Requiring every channel failed: where normal
   objects already have almost no blue, blue carries no information and blocked everything.)
Galactic Center stars are red from dust, so red-only stars there are normal and not flagged,
while a blue-only dot is. The test adapts to each field without per-field tuning.
"""
import numpy as np
from scipy import ndimage

from ..image import bkg_noise

Z_DET = 6.0
K = 4.0
RHO_MIN = 0.1
SMOOTH = 1.0      # px, roughly the PSF core
HIGHPASS = 4.0    # px; light smoother than this (galaxy bodies, nebula) is removed first
SEARCH = 1        # px radius when reading other channels (3x3 box; channels can be offset by a pixel)
BRIGHT = 20.0     # S/N for a source to define the colour envelope
PCT = 1.0         # percentile of the envelope
MIN_POP = 25      # fewer bright sources than this: use the default envelope
RHO_DEFAULT = 0.25


def smoothed(rgb, mask=None):
    s = np.empty(rgb.shape, np.float32)
    n = np.empty(rgb.shape, np.float32)
    for c in range(3):
        im = rgb[..., c].astype(np.float32)
        hp = ndimage.gaussian_filter(im - ndimage.gaussian_filter(im, HIGHPASS), SMOOTH)
        b, nn = bkg_noise(hp, 64, mask)
        s[..., c] = hp - b
        n[..., c] = nn
    return s, n


def star_mask(rgb):
    """Padding, plus pixels saturated in two or more channels (bright stars, which are white)."""
    sat = (rgb >= 250).sum(axis=2) >= 2
    pad = rgb.mean(axis=2) < 1.0
    return ndimage.binary_dilation(sat, iterations=8) | ndimage.binary_dilation(pad, iterations=6)


def _peaks(z, bad, thresh):
    p = (z == ndimage.maximum_filter(z, size=5)) & (z >= thresh) & ~bad
    return np.nonzero(p)


def colour_envelope(s, n, bad):
    """rho[c][o]: low-percentile flux ratio s_o/s_c among the tile's bright sources."""
    near = np.stack([ndimage.maximum_filter(s[..., c], size=2 * SEARCH + 1) for c in range(3)], -1)
    rho = np.full((3, 3), np.nan)
    npop = np.zeros(3, int)
    for c in range(3):
        ys, xs = _peaks(s[..., c] / n[..., c], bad, BRIGHT)
        npop[c] = len(ys)
        if len(ys) < MIN_POP:
            continue
        for o in range(3):
            if o != c:
                rho[c, o] = np.percentile(near[ys, xs, o] / s[ys, xs, c], PCT)
    return rho, npop, near


def detect(rgb, z_det=Z_DET, k=K):
    bad = star_mask(rgb)
    s, n = smoothed(rgb, bad)
    rho, npop, near = colour_envelope(s, n, bad)
    out = []
    for c in range(3):
        z = s[..., c] / n[..., c]
        ys, xs = _peaks(z, bad, z_det)
        r = [rho[c, o] if np.isfinite(rho[c, o]) else RHO_DEFAULT for o in range(3)]
        for y, x in zip(ys, xs):
            sc = s[y, x, c]
            margins = [(r[o] * sc - near[y, x, o]) / n[y, x, o] for o in range(3) if o != c and r[o] >= RHO_MIN]
            if not margins or max(margins) < k:
                continue
            y0, x0 = max(0, y - 20), max(0, x - 20)
            win = z[y0:y + 21, x0:x + 21]
            lab, _ = ndimage.label(win > z[y, x] / 2)
            yy, xx = np.nonzero(lab == lab[y - y0, x - x0])
            if len(yy) > 2:
                ev = np.sort(np.linalg.eigvalsh(np.cov(np.vstack([xx, yy]))))
                elong = float(np.sqrt(ev[1] / max(ev[0], 1e-3)))
            else:
                elong = 1.0
            out.append(dict(x=int(x), y=int(y), channel="RGB"[c], z=round(float(z[y, x]), 1),
                            margin=round(float(max(margins)), 1), npix=int(len(yy)),
                            elong=round(elong, 2), envelope_from=int(npop[c])))
    return out
