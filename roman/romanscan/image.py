"""Background and noise maps for stretched 8-bit colour images.

The press images are non-linearly stretched, so noise is not constant in DN. Every detector
therefore works in local signal-to-noise units: (image - local background) / local noise,
with both maps measured in boxes by sigma-clipped median and MAD, then interpolated.
"""
import numpy as np
from scipy import ndimage

NOISE_FLOOR = 0.35  # DN; 8-bit quantisation alone gives ~0.29


def _clipped_stats(blocks, n_iter=3, k=3.0):
    v = blocks.astype(np.float32).copy()
    for _ in range(n_iter):
        med = np.nanmedian(v, axis=-1, keepdims=True)
        mad = 1.4826 * np.nanmedian(np.abs(v - med), axis=-1, keepdims=True)
        v[np.abs(v - med) > k * np.maximum(mad, NOISE_FLOOR)] = np.nan
    med = np.nanmedian(v, axis=-1)
    mad = 1.4826 * np.nanmedian(np.abs(v - med[..., None]), axis=-1)
    return med, mad


def bkg_noise(img, box=64, mask=None):
    """Background and noise maps, same shape as the 2D input. Masked pixels are ignored."""
    H, W = img.shape
    ny, nx = int(np.ceil(H / box)), int(np.ceil(W / box))
    pad = np.full((ny * box, nx * box), np.nan, np.float32)
    pad[:H, :W] = img
    if mask is not None:
        pad[:H, :W][mask] = np.nan
    blocks = pad.reshape(ny, box, nx, box).transpose(0, 2, 1, 3).reshape(ny, nx, box * box)
    med, mad = _clipped_stats(blocks)
    for g in (med, mad):  # fill blocks that were fully masked
        bad = ~np.isfinite(g)
        if bad.all():
            g[:] = 0
        elif bad.any():
            idx = ndimage.distance_transform_edt(bad, return_distances=False, return_indices=True)
            g[bad] = g[tuple(i[bad] for i in idx)]
    med = ndimage.median_filter(med, size=3, mode="nearest")
    mad = ndimage.median_filter(mad, size=3, mode="nearest")
    yy = (np.arange(H) + 0.5) / box - 0.5
    xx = (np.arange(W) + 0.5) / box - 0.5
    Y, X = np.meshgrid(yy, xx, indexing="ij")
    bkg = ndimage.map_coordinates(med, [Y, X], order=1, mode="nearest")
    noise = ndimage.map_coordinates(mad, [Y, X], order=1, mode="nearest")
    return bkg.astype(np.float32), np.maximum(noise, NOISE_FLOOR).astype(np.float32)


def snr(img, box=64, mask=None):
    b, n = bkg_noise(img, box, mask)
    return (img - b) / n


def blank_mask(rgb):
    """Mosaic padding (pure black) and saturated pixels, which no detector should trust."""
    lum = rgb.mean(axis=2)
    return (lum < 1.0) | (rgb.max(axis=2) >= 254)
