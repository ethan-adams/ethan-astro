# Roman first-light search

An exhaustive search of the NASA Nancy Grace Roman Space Telescope first-light images
(released December 2026) for things nobody has catalogued yet.

The idea: Roman's first images hold about 8.4 billion pixels. No team has time to look at
all of it closely. We can, if the looking is done by code that is deterministic, measured,
and honest about what it misses.

## Rules we hold ourselves to

1. **Every detector gets a hit rate before it is trusted.** We plant fake objects (lensed
   arcs, faint galaxies, single-colour dots) into real images at known strengths and count
   how many come back. Tiles are split into a tuning half and a test half, so thresholds are
   never graded on the tiles that chose them.
2. **Same input, same output.** No step depends on chance. Random choices use fixed seeds.
3. **Use each dataset for what it is good at.** The press images are for shapes. Roman's
   calibrated catalogues (public on MAST) are for colour and brightness. Older surveys
   (Hubble, JWST, Chandra, Gaia, OGLE) are for motion, change, and checking what is known.
4. **A flag is not a discovery.** Anything found is checked against existing catalogues and
   a second dataset before it is called new.

## Data

Not in this repo (about 19 GB). Six press-release colour images from MAST
(`STSCI_PR_2026-207` to `212`): Fornax A, Orion Nebula, Galactic Center, LMC Bar, Gum 31,
Abell 3128. Each carries its sky coordinates in AVM metadata; we checked them against Gaia
stars to 0.2 to 0.4 arcsec. Put them in `data/roman/STSCI_PR_2026-NNN/` at the top of this repo.

Roman's calibrated mosaics and source catalogues are public on MAST for five of the six
fields (not Gum 31). The LMC Bar was observed on up to 16 different days.

## What exists so far

| Piece | File | Status |
|---|---|---|
| Tiler: 9,842 tiles of 1024 px with sky positions | `scripts/roman_tiles.py` | done |
| Fake-object planting, in local noise units | `romanscan/inject.py` | done |
| Hit-rate gate, tune and test split | `romanscan/gate.py` | done |
| Single-colour source detector on press images | `romanscan/detect/mono.py` | **failed its gate**, see below |
| Fetch Roman level 3 catalogues from MAST | `romanscan/mast.py` | done (Abell 3128: 424 catalogues) |
| Merge into one multi-filter source list | `romanscan/catalog.py` | done (Abell 3128: 420,813 sources) |
| Single-filter source search (flares, artifacts) | `romanscan/catalog.py` | artifact rules in progress |
| Asteroid search: difference imaging, tracklets, multi-hour linking | `romanscan/diffim.py`, `movers.py`, `linker.py` | **works on known asteroids**; first patch done |
| Known-asteroid check with Roman as the observer (JPL) | `romanscan/known.py` | done |

## Results so far

**Claude looking at tiles by eye** (blind, 60 tiles, 30 planted fakes):

| Fake brightness | Opus | Sonnet | Haiku |
|---|---|---|---|
| Bright | 8/8 | 6/8 | 6/8 |
| Medium | 5/10 | 5/10 | 3/10 |
| Faint | 3/12 | 1/12 | 1/12 |

Good at obvious things, misses most faint ones, and not repeatable run to run. That is why
the search is moving to code.

**Single-colour detector on the press images:** at a strength of 12 times the local noise
it finds about 40 to 95% of planted dots in the darker fields and almost none in the crowded
LMC and Galactic Center, while raising up to a thousand real-sky flags per tile there. The
press images are 8-bit, stretched, and blended through a brightness layer, so colour ratios
measured from them are not stable enough. Colour work moves to the calibrated catalogues.

**Catalogue merge, Abell 3128:** filters line up to a few milliarcseconds (worst sky cell
49 mas), so sources can be linked across filters at 0.15 arcsec. All five filters were taken
within about 7 hours, so a moving asteroid would leave one dot per filter along a straight line
with spacing set by the time between filters. That is the mover test.

**What single-filter sources turn out to be so far:** 190,000 sources show in only one
filter. Almost all are faint sources seen only in the deepest filter, or places another
filter never covered (chip gaps; the sky-cell outline is not the real coverage, so coverage
is now measured from where each filter actually detected things). Of the bright, isolated,
compact ones that remain, the calibrated pixels show cosmic-ray or hot-pixel hits that
survived because only a few exposures covered that spot. Rules being added: sharper than
the telescope's own blur means artifact, and low exposure weight means untrusted.

**Asteroids, Galactic Center, one 0.2 degree patch, 66 detector images over 6 hours
(F106, F129, F158):** matching star lists fails in a field this crowded, so each image has the
static sky subtracted using the other exposures, leaving only what moved. Short tracks within
a visit need every detection trailed along the motion; tracks are then linked across visits.

![asteroid track](figures/asteroid_439905_track.png)

Result: 3 known asteroids recovered as multi-hour arcs (439905 fits a straight path to 0.03
arcsec over 5.4 hours), plus 9 arcs that match nothing known. A null test (rotating one set so
no real object can link) makes 3 to 5 chance arcs, so the 9 needed a harder test: predict each
into the filter set it did not use. The known asteroid 403861 shows up where predicted, trailed
the right way. **All 9 unknown arcs fail**: they predict empty sky. No new asteroid claimed.
What limits recovery now: most known asteroids fell on only one or two exposures, and a
known V = 21 asteroid was missed in one set, so completeness needs work before scaling up.

## Run it

```
uv run python -I roman/scripts/roman_tiles.py    # cut tiles
uv run python -m romanscan.gate mono_dot          # hit rate for a detector
uv run python -m romanscan.mast 212               # fetch calibrated catalogues
uv run python -m romanscan.catalog 212            # merge them
```
