"""Detectors must be deterministic and must find an obvious planted object on synthetic sky."""
import numpy as np

from romanscan import inject
from romanscan.detect import mono


def synthetic_sky(seed=0, n_stars=300):
    rng = np.random.default_rng(seed)
    img = rng.normal(20, 3, (1024, 1024, 3))
    yy, xx = np.mgrid[0:1024, 0:1024]
    for _ in range(n_stars):
        x, y, a = rng.uniform(0, 1024), rng.uniform(0, 1024), rng.uniform(20, 120)
        col = np.array([1.0, 0.9, 0.7]) * rng.uniform(0.7, 1.3, 3)
        r2 = (xx - x) ** 2 + (yy - y) ** 2
        m = r2 < 64
        img[m] += (a * np.exp(-r2[m] / 2.4))[:, None] * col
    return np.clip(img, 0, 255).astype(np.uint8)


def test_mono_is_deterministic():
    sky = synthetic_sky()
    assert mono.detect(sky) == mono.detect(sky)


def test_inject_is_deterministic():
    sky = synthetic_sky()
    a, ta = inject.plant_many(sky, np.random.default_rng(5), "arc", [5, 10])
    b, tb = inject.plant_many(sky, np.random.default_rng(5), "arc", [5, 10])
    assert (a == b).all() and ta == tb


def test_mono_finds_bright_blue_dot():
    sky = synthetic_sky()
    img = sky.astype(float)
    yy, xx = np.mgrid[0:1024, 0:1024]
    img[..., 2] += 150 * np.exp(-((xx - 500) ** 2 + (yy - 400) ** 2) / 2.0)
    img = np.clip(img, 0, 255).astype(np.uint8)
    hits = [d for d in mono.detect(img) if abs(d["x"] - 500) <= 2 and abs(d["y"] - 400) <= 2]
    assert hits and hits[0]["channel"] == "B"
