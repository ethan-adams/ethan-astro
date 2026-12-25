# ethan-astro

My personal astronomy exploration: looking for new things in public telescope data, and
learning to do it the way a professional astronomer would.

The rules are in `VISION.md`: reproduce known answers before trusting a method, measure
every detector's hit rate with planted fakes, control false alarms, and check every claim
against a second dataset before calling it new.

## Projects

| Folder | What | Status |
|---|---|---|
| `gaia/` | Hidden companions of stars from Gaia DR4 epoch astrometry | method passed its gate; lanes probed |
| `gaia/` (microlensing) | Whole-sky search for microlensing events in Gaia DR4 photometry | scan done; 47 new candidates confirmed by a second survey |
| `roman/` | Exhaustive search of the Roman Space Telescope first-light images | catalogue pipeline being built |

Each project folder has its own README, scripts, results and tests. Raw data lives in
`data/` and in each project's `data/`, and is not in the repo.

## Microlensing search (Gaia DR4)

A star brightens and fades smoothly when another object passes almost exactly in front of it,
because the foreground object's gravity bends the light toward us. The search fits that shape
to every star in Gaia DR4 (2.75 billion light curves, 2014 to 2020) and then tries hard to
prove each hit is something else.

- Method gate: refits Gaia's own 1,359 published events (timescale within 20% for 80%), and
  finds 40% of them on a held-out half with the final cuts.
- Vetting: Gaia's other catalogues, hot and emission-line stars, a Gaia-only colour test
  (lensing brightens every colour equally), neighbour stars, and an unphysical-blending test.
- Independent surveys: ZTF and ASAS-SN light curves; known-event lists from OGLE, KMTNet,
  Gaia DR3, Gaia Science Alerts, VSX and the ZTF lensing papers.
- Result: 1,280 survivors sorted into 47 new events seen by a second survey (tier A), 646
  plausible ones with no contradiction (tier B), 16 alerted but never classified, and 49
  already known (30 OGLE, 6 KMTNet, the rest Gaia DR3 and ZTF papers).
- Lesson: a burst of Gaia transits in late 2017 makes over 100 stars, mostly in the bulge, brighten in G
  only. The colour test removes them.

Table: `gaia/results/ml_shortlist_all.csv`. Figure of the ten strongest:
`gaia/figures/microlensing_shortlist_v1.png`. Rerun everything after a scan with
`sh gaia/scripts/ml_pipeline.sh`.

### What are the lenses?

For the 47 tier A events plus the 16 alerted ones (`gaia/results/ml_*_candidates.parquet`):

- Source stars: Gaia DR4 parallax, temperature, radius and distance (`ml_dossier.py`). A faint star's
  parallax is trusted only at S/N > 10, or S/N > 5 with low excess noise; one 6.5 sigma parallax
  turned out to contradict the star's Pan-STARRS colours.
- Einstein angle theta_E from the centroid shift in DR4 epoch astrometry (`ml_astrolens.py`), with a
  per-star null, injection, and blend dilution. Gate on 15 of Gaia's own events: all detected, 12
  within 2 sigma, ours about 25% high (corrected for). Eight candidates show the shift.
- Microlens parallax pi_E from Gaia + ZTF + ASAS-SN (`ml_piefit.py`), gated against each star's own
  correlated noise (residuals shifted in time) and an injected signal. Four pass all tests.
- A Milky Way model turns these into lens mass, distance and type (`ml_galmodel.py`). Expected
  across the 63: about 46 stars, 10 white dwarfs, 5 brown dwarfs, 1 neutron star, 0.6 black holes.
  No single lens is a strong black hole case; the astrometric limits rule out nearby heavy lenses.
- Follow-up: three lenses should sit 160 to 190 mas from their source stars by 2027
  (`gaia/results/ml_followup_resolvable.csv`), resolvable with adaptive optics, HST or JWST.

Figure: `gaia/figures/microlensing_lens_types_v1.png`.

## Setup

    uv sync
    uv run pytest
