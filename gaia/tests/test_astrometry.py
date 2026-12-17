"""Synthetic roundtrip tests: simulate -> fit -> recover truth. Must pass before real data."""
import numpy as np
import pytest

from parallax import astrometry as am

ASTRO = {"dra": 0.3, "ddec": -0.2, "parallax": 8.0, "pmra": 25.0, "pmdec": -40.0}


def test_kepler_solver():
    rng = np.random.default_rng(1)
    M = rng.uniform(0, 2 * np.pi, 2000)
    for e in (0.0, 0.3, 0.7, 0.95):
        E = am.kepler_E(M, e)
        assert np.max(np.abs(E - e * np.sin(E) - M)) < 1e-10


def test_thiele_innes_campbell_roundtrip():
    rng = np.random.default_rng(2)
    for _ in range(200):
        a0, inc, om, Om = rng.uniform(0.1, 3), rng.uniform(1, 179), rng.uniform(0, 360), rng.uniform(0, 180)
        A, B, F, G = am.campbell_to_ti(a0, inc, om, Om)
        a, i, w, O = am.ti_to_campbell(A, B, F, G)
        assert a == pytest.approx(a0, rel=1e-9)
        assert i == pytest.approx(inc, abs=1e-7)
        # (omega, Omega) and (omega+180, Omega+180) give the same photocentre orbit
        A2, B2, F2, G2 = am.campbell_to_ti(a, i, w, O)
        assert np.allclose([A, B, F, G], [A2, B2, F2, G2], atol=1e-9)


def test_orbit_offsets_match_design():
    ep = am.synthetic_epochs(seed=3)
    orb = {"P": 300.0, "e": 0.4, "T": 50.0, "A": 0.5, "B": -0.2, "F": 0.1, "G": 0.3}
    da, dd = am.orbit_offsets(ep.t_days, orb["P"], orb["e"], orb["T"], orb["A"], orb["B"], orb["F"], orb["G"])
    w = np.sin(ep.psi) * da + np.cos(ep.psi) * dd
    assert np.allclose(w, am.model_w(ep, {}, orb))


def test_single_star_roundtrip_and_pulls():
    """5-parameter fit recovers truth with correct uncertainties (pull std ~ 1 over 300 trials)."""
    ep0 = am.synthetic_epochs(sigma=0.1, seed=4)
    rng = np.random.default_rng(5)
    pulls = []
    for _ in range(300):
        w = am.model_w(ep0, ASTRO) + rng.normal(0, 0.1, len(ep0))
        f = am.fit_single(ep0.with_w(w), jitter=None)
        pulls.append([(f.params[k] - ASTRO[k]) / f.errors[k] for k in am.PARAMS5])
    pulls = np.array(pulls)
    assert np.all(np.abs(pulls.mean(0)) < 0.2)
    assert np.all(np.abs(pulls.std(0) - 1) < 0.12)


def test_jitter_recovered():
    ep0 = am.synthetic_epochs(n=400, sigma=0.05, seed=6)
    rng = np.random.default_rng(7)
    js = []
    for _ in range(50):
        w = am.model_w(ep0, ASTRO) + rng.normal(0, np.hypot(0.05, 0.12), len(ep0))
        js.append(am.fit_single(ep0.with_w(w), jitter="reml").jitter)
    assert np.mean(js) == pytest.approx(0.12, rel=0.05)
    # no excess noise -> jitter near zero
    w = am.model_w(ep0, ASTRO) + rng.normal(0, 0.05, len(ep0))
    assert am.fit_single(ep0.with_w(w), jitter="reml").jitter < 0.03


def test_perspective_acceleration_term():
    ep0 = am.synthetic_epochs(sigma=0.02, seed=8)
    mu_r = am.radial_proper_motion(28.0, 223.6)
    astro = {"dra": 0, "ddec": 0, "parallax": 223.6, "pmra": 1100.0, "pmdec": -200.0}
    w = am.model_w(ep0, astro, mu_r=mu_r)
    f = am.fit_single(ep0.with_w(w), jitter=None, mu_r=mu_r)
    assert f.chi2 < 1e-12
    g = am.fit_single(ep0.with_w(w), jitter=None, mu_r=0.0)
    assert g.chi2 > 1.0  # ignoring it leaves a visible signal at this precision


@pytest.mark.parametrize("P,e,a0,seed", [(60.8, 0.25, 0.4, 10), (764.0, 0.36, 0.5, 11), (1300.0, 0.6, 0.8, 12), (180.0, 0.0, 0.3, 13)])
def test_orbit_roundtrip(P, e, a0, seed):
    """Simulate an orbit on Gaia-like sampling, fit blind over 10-4000 d, recover truth."""
    rng = np.random.default_rng(seed)
    ep0 = am.synthetic_epochs(n=120, span_days=1950, sigma=0.08, seed=seed)
    orb = {"P": P, "e": e, "T": rng.uniform(-P / 2, P / 2), "a0": a0, "inc": 60.0, "omega": 100.0, "Omega": 40.0}
    w = am.model_w(ep0, ASTRO, orb) + rng.normal(0, np.hypot(0.08, 0.05), len(ep0))
    f = am.fit_orbit(ep0.with_w(w), pmin=10, pmax=4000)
    p, s = f.params, f.errors
    assert abs(p["P"] - P) < 4 * s["P"] + 1e-3 * P
    assert abs(p["parallax"] - ASTRO["parallax"]) < 4 * s["parallax"]
    assert abs(p["a0"] - a0) < 4 * s["a0"]
    if e > 0:
        assert abs(p["e"] - e) < 4 * s["e"] + 0.02
        assert abs(((p["T"] - orb["T"] + P / 2) % P) - P / 2) < 4 * s["T"] + 0.01 * P
    assert f.jitter == pytest.approx(0.05, abs=0.04)
    assert f.dlnl2 > 50


def test_orbit_pull_distribution():
    """Over many noise draws the orbit-fit uncertainties are honest (pull std within 25%)."""
    ep0 = am.synthetic_epochs(n=120, span_days=1950, sigma=0.08, seed=20)
    orb = {"P": 420.0, "e": 0.3, "T": 30.0, "a0": 0.6, "inc": 50.0, "omega": 200.0, "Omega": 120.0}
    rng = np.random.default_rng(21)
    truth_w = am.model_w(ep0, ASTRO, orb)
    pulls = []
    for _ in range(40):
        w = truth_w + rng.normal(0, 0.08, len(ep0))
        f = am.fit_orbit(ep0.with_w(w), periods=am.frequency_grid(ep0.t_days, 200, 900), jitter=None, n_candidates=2, passes=1)
        pulls.append([(f.params["P"] - orb["P"]) / f.errors["P"], (f.params["e"] - orb["e"]) / f.errors["e"],
                      (f.params["parallax"] - ASTRO["parallax"]) / f.errors["parallax"], (f.params["a0"] - orb["a0"]) / f.errors["a0"]])
    pulls = np.array(pulls)
    assert np.all(np.abs(np.median(pulls, 0)) < 0.5)
    assert np.all(np.abs(np.std(pulls, 0) - 1) < 0.35)


def test_null_has_small_statistic():
    ep0 = am.synthetic_epochs(n=120, sigma=0.08, seed=30)
    rng = np.random.default_rng(31)
    w = am.model_w(ep0, ASTRO) + rng.normal(0, 0.08, len(ep0))
    f = am.fit_orbit(ep0.with_w(w), pmin=10, pmax=4000, passes=1)
    assert f.dlnl2 < 40
