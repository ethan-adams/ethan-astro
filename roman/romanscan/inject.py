"""Plant synthetic objects into real image windows, with strength set in local noise units.

Strength k means the object's peak is k times the local pixel noise of the channel(s) it is
planted in, so "k = 5" is equally hard in a dark cluster field and in a bright nebula.
Everything is driven by a seeded numpy Generator, so a gate run is exactly repeatable.
"""
import numpy as np

from .image import bkg_noise


def _noise_at(rgb, c, x, y):
    _, n = bkg_noise(rgb[..., c].astype(np.float32), 64)
    return float(n[int(y), int(x)])


def _add(img, c, prof):
    img[..., c] = np.clip(img[..., c] + prof, 0, 255)


def _gauss(shape, cx, cy, sig):
    yy, xx = np.mgrid[0:shape[0], 0:shape[1]]
    return np.exp(-((xx - cx) ** 2 + (yy - cy) ** 2) / (2 * sig ** 2))


def mono_dot(img, rng, k, x, y, noise):
    c = int(rng.integers(0, 3))
    _add(img, c, k * noise[c] * _gauss(img.shape, x, y, rng.uniform(0.9, 1.4)))
    return dict(kind="mono_dot", x=x, y=y, r=3, channel="RGB"[c], k=k)


def mono_streak(img, rng, k, x, y, noise):
    c = int(rng.integers(0, 3))
    L, ang = rng.uniform(6, 30), rng.uniform(0, np.pi)
    yy, xx = np.mgrid[0:img.shape[0], 0:img.shape[1]]
    u = (xx - x) * np.cos(ang) + (yy - y) * np.sin(ang)
    v = -(xx - x) * np.sin(ang) + (yy - y) * np.cos(ang)
    prof = np.exp(-v ** 2 / (2 * 1.1 ** 2)) * np.clip(1 - np.maximum(np.abs(u) - L / 2, 0) / 1.5, 0, 1)
    _add(img, c, k * noise[c] * prof)
    return dict(kind="mono_streak", x=x, y=y, r=L / 2 + 3, channel="RGB"[c], k=k, length=L)


def lsb(img, rng, k, x, y, noise):
    sig = rng.uniform(12, 35)
    prof = _gauss(img.shape, x, y, sig)
    tint = np.array([1.0, 0.95, 0.9])
    for c in range(3):
        _add(img, c, k * noise[c] * tint[c] * prof)
    return dict(kind="lsb", x=x, y=y, r=2 * sig, k=k, sigma=sig)


def arc(img, rng, k, x, y, noise):
    R, span, th0 = rng.uniform(25, 110), rng.uniform(0.5, 1.4), rng.uniform(0, 2 * np.pi)
    yy, xx = np.mgrid[0:img.shape[0], 0:img.shape[1]]
    rr = np.hypot(xx - x, yy - y)
    th = (np.arctan2(yy - y, xx - x) - th0) % (2 * np.pi)
    taper = np.where(th <= span, np.sin(np.pi * np.clip(th / span, 0, 1)) ** 0.5, 0.0)
    w = rng.uniform(1.2, 2.2)
    prof = np.exp(-((rr - R) ** 2) / (2 * w ** 2)) * taper
    tint = np.array([0.7, 0.85, 1.0])  # lensed sources are usually bluer than the lens
    for c in range(3):
        _add(img, c, k * noise[c] * tint[c] * prof)
    # where the arc's middle is, which is what a detector should point at
    tm = th0 + span / 2
    return dict(kind="arc", x=x + R * np.cos(tm), y=y + R * np.sin(tm), r=R * span / 2 + 15,
                k=k, radius=R, span=span, cx=x, cy=y)


KINDS = {"mono_dot": mono_dot, "mono_streak": mono_streak, "lsb": lsb, "arc": arc}


def plant_many(rgb, rng, kind, ks, margin=60, min_sep=150):
    """Plant one object per strength in ks at well-separated random places. Returns (img, truth)."""
    img = rgb.astype(np.float32).copy()
    noise = [bkg_noise(img[..., c], 64)[1] for c in range(3)]
    H, W = img.shape[:2]
    lum = rgb.mean(axis=2)
    placed, truth = [], []
    tries = 0
    for k in ks:
        while tries < 2000:
            tries += 1
            x, y = rng.uniform(margin, W - margin), rng.uniform(margin, H - margin)
            if lum[int(y), int(x)] < 1 or rgb[int(y), int(x)].max() >= 250:
                continue  # not on padding or a saturated star
            if all(np.hypot(x - px, y - py) > min_sep for px, py in placed):
                break
        else:
            break
        placed.append((x, y))
        nloc = [float(n[int(y), int(x)]) for n in noise]
        truth.append(KINDS[kind](img, rng, k, x, y, nloc))
    return np.clip(img, 0, 255).round().astype(np.uint8), truth
