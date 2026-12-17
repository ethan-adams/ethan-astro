# Lane 1 probe: are the DR4 compact-companion candidates real?

Started 2026-12-03. A 1 to 2 hour feasibility probe, not the analysis. It informs one human
decision: is Lane 1 (docs/research/dr4-landscape.md) worth a full, gated study?

## 0. Pre-registered classification criteria (written before any TESS data was opened)

Sample: rows of `gaiadr4.vari_compact_companion` with `mod_min_mass_ratio_three_sigma > 1`
(the "strong subset"). From it, the 20 brightest in Gaia G that have a TESS light curve
from SPOC 2-min, TESS-SPOC FFI or QLP.

Folding. Gaia gives `period` as the orbital period (twice the dominant photometric period,
doc section 15.8.2). Gaia `t0_g` cannot phase TESS data: a period error of 5e-5 d over about
5,000 cycles shifts phase by up to half a cycle. So for each star I refine the period with a
Lomb-Scargle search of the TESS data within +-1% of P_gaia/2 (the dominant ellipsoidal
frequency), double it, and put the deeper minimum at phase 0. I plot folds at P and at 2P.
The 2P fold checks that alternate cycles agree (they must if P is the true period).

Measured on the binned TESS fold (100 bins), in relative flux:
- `ptp`: peak-to-peak amplitude.
- `A_k`, k = 1..4: Fourier semi-amplitudes from a 6-harmonic fit at the orbital period.
- `min_ratio`: depth of the deeper minimum over the shallower one, both measured down
  from the mean of the two maxima.
- `max_diff`: |max1 - max2| / ptp (O'Connell effect).
- `frac_low`: fraction of phase where flux is below the midpoint between the
  fold's minimum and maximum. A pure cos(2 phi) gives 0.50. Contact binaries
  (rounded maxima, pointed or flat-bottomed minima) give less; detached eclipsing binaries give much less.

Expectations for a genuine ellipsoidal variable with a dark companion (from the Gaia model
in doc section 15.8.3 and the Morris and Naftilan / BEER form of the ellipsoidal effect):
- Light curve close to a pure cos(2 phi): A4/A2 small (expected order (R/a)^2, so below
  about 0.1) and frac_low near 0.5.
- Two minima per orbit. The minimum at the companion's inferior conjunction is deeper
  (gravity darkening near L1), so a modest inequality is expected. Working range:
  min_ratio between 1.0 and about 1.6 (this is what A1/A2 up to about 0.2 gives). The Gaia
  harmonics give a per-star predicted ratio; I report it next to the TESS value.
- Equal maxima: no reflection or beaming large enough to matter (max_diff below 0.1).
- Amplitude: TESS A2 should be roughly the Gaia RP-band A2 (TESS is a red band), after
  converting mag to flux. Lower TESS amplitude is expected if the 21 arcsec TESS pixels
  blend in neighbours; higher is a warning sign.
- Physical ceiling: with the Gaia assumptions (fill-out 0.95, i = 90 deg, alpha = 1.3,
  C about 1.5), A2 is about 0.09 for q = 1 and about 0.18 for q = 100. A G-band A2 well
  above 0.18 mag cannot come from a single tidally distorted star under those assumptions.

Classes (assigned by eye from the folds, then checked against the numbers above;
numbers are guides, the eye call is recorded and any disagreement is noted):
1. **Clean ellipsoidal**: two smooth minima per Gaia period, maxima equal (max_diff < 0.1),
   min_ratio in 1.0 to 1.6, A4/A2 < 0.1, frac_low 0.45 to 0.55, no narrow dips.
2. **Contact / W UMa-like**: continuous variation with pointed or flat-bottomed minima and
   rounded maxima (A4/A2 >= 0.1 or frac_low < 0.45), usually P < 1 d, often large ptp,
   minima near-equal or modestly unequal, may show an O'Connell effect.
3. **Detached eclipsing**: flat or slowly varying out-of-eclipse light with narrow dips
   (dip width under about 0.15 in phase); any ellipsoidal part is small next to the eclipses.
4. **Reflection / other**: one hump per orbit (A1 dominates at P), TESS dominant period not
   at P/2 or P, pulsation, spots changing between sectors, or anything else.
5. **No TESS signal**: no modulation near P or P/2 above 3 times the binned scatter.

Not decided by this probe: whether any single star has a compact companion. That needs
RVs. Thresholds above are working assumptions, not calibrated; calibrating them by
injection is part of the full analysis (VISION.md rule 2).

---

Everything below was written after the TESS data were opened. Every number comes from a
script; the script is named next to it. Raw outputs live in data/lane1/ (gitignored) and
are rebuilt by re-running the scripts in this order: `lane1_fetch.py`, `lane1_counts.py`,
`lane1_tess.py`, `lane1_classify.py`, `lane1_xmatch.py`, `lane1_figures.py`
(all with `PYTHONPATH=. uv run python scripts/<name>`).

## 1. What the table is (documentation, fetched 2026-12-03)

- Data model: https://gea.esac.esa.int/archive/documentation/GDR4/Gaia_archive/chap_datamodel/sec_dm_variability/ssec_dm_vari_compact_companion.html
- Method (DR4 doc section 15.8): intro, input, processing, validation pages under
  https://gea.esac.esa.int/archive/documentation/GDR4/Data_analysis/chap_cu7var/sec_cu7var_cc/
  (`ssec_cu7var_cc_intro.html`, `_properties.html`, `_processing.html`, `_qa.html`).
- Light curve model: 3 harmonics at the orbital period, `harmonic_model_params_g` =
  [a1c, a2c, a3c, a1s, a2s, a3s] in mag, t0 chosen so a2s = 0.
- `mod_min_mass_ratio` is solved from the G-band A2 alone (Gomel, Faigler and Mazeh 2021a,
  eq. 1) assuming fill-out 0.95, i = 90 deg, alpha = 1.3. It assumes the companion is dark.
  The one-sigma and three-sigma columns are the 15.9th and 0.135th percentiles.
- Final cuts: P < 50 d, q_min > 0.5, parallax_over_error > 5, a period-Wesenheit cut.
- **New in DR4:** the sample was extended off the main sequence up to the red clump
  (DR3 used main-sequence stars only). Their own validation was visual inspection of "a few
  dozens" of folded Gaia light curves. Full paper "Pawlak et al. (2026)", listed as
  expected 2027 (https://www.cosmos.esa.int/web/gaia/dr4-papers).

## 2. Counts (scripts/lane1_counts.py, data from scripts/lane1_fetch.py)

| Quantity | Count |
|---|---|
| Rows in `vari_compact_companion` | 6,224 |
| mMMR > 1 | 2,603 |
| one-sigma lower bound > 1 | 1,595 |
| three-sigma lower bound > 0.5 | 1,834 |
| **three-sigma lower bound > 1 (the "strong subset")** | **366** (matches the scout's 366) |
| alpha differs from 1.3 | 0 |
| Has a `nss_two_body_orbit` row | 3,705 (3,649 include an EclipsingBinary solution) |
| Also in `vari_eclipsing_binary` | 5,309 of 6,224 |
| Strong subset: P < 1 d / P > 2 d | 267 / 47 (median 0.774 d) |
| Strong subset: G < 13 / G < 14 | 0 / 14 |
| Strong subset toward the bulge (abs(l) < 20, abs(b) < 10) | 78.4% (rest of table: 46.3%) |
| Strong subset in `vari_eclipsing_binary` | 309 of 366 (290 fit as TWOGAUSSIANS) |
| Strong subset with an NSS EclipsingBinary solution | 231 of 366 |

**Correction to the DR3 comparison.** The landscape doc compares "2,603 with mMMR > 1" to
"262 in DR3". Those are different thresholds. Querying `gaiadr3.vari_compact_companion`
(6,306 rows) gives: mMMR > 1: 1,087; one-sigma lower bound > 1: **262**; three-sigma lower
bound > 1: **2**. Like for like, DR4 vs DR3 is 2,603 vs 1,087 (mMMR > 1), 1,595 vs 262
(one-sigma), 366 vs 2 (three-sigma). And **none** of the 366 strong DR4 stars was a DR3
candidate (only 365 of all 6,224 were). So the strong subset is a new population, most
likely let in by the off-main-sequence extension and concentrated in the crowded bulge.

The G-band A2 of the strong subset sits in a narrow band, 0.109 to 0.131 mag (10th to 90th
percentile). Under Gaia's assumptions A2 is about 0.091 for q = 1 and 0.177 for q = 100
(`a2_ceiling` in lane1_counts.py), so "q_min > 3" just means "A2 a bit above 0.1 mag".
That is also a very ordinary amplitude for a contact binary.

## 3. TESS probe (scripts/lane1_tess.py, scripts/lane1_classify.py)

All 20 brightest strong-subset stars (G 13.0 to 14.3) had a TESS product, so none was
skipped: 15 QLP FFI, 5 SPOC 2-min. Total download 33 MB; raw FITS deleted, arrays kept in
data/lane1/tess/*.npz (10 MB for all of data/lane1).

Period check: in all 18 usable stars the strongest Lomb-Scargle peak (0.05 to 20 c/d) is
at P_gaia/2 within 1% (`dom_over_Pgaia`), and the refined TESS period matches P_gaia to
0.37% or better. So the Gaia periods are right, and the doubling to the orbital period is
consistent with two minima per cycle. The 2P folds (figure c2) show no alternating-cycle
differences except in the 5.6 d star, whose QLP data I could not detrend.

### Class tally (pre-registered classes, eye calls; `EYE` in lane1_classify.py)

| Class | Count | Confident (no "?") |
|---|---|---|
| Contact / W UMa-like | 8 | 7 |
| Clean ellipsoidal (looks like it) | 9 | 4 |
| Detached eclipsing | 0 | 0 |
| Reflection / other | 1 | 1 |
| No usable TESS signal | 2 | 2 |

What decided the contact calls:
- **All 5 stars with SPOC 2-min data are contact binaries.** 3 of them
  (4123267255379797376, 4053084633622950784, 4050881246551825408) have a flat-bottomed
  minimum. One more QLP star (4085327502741101568) does too. A flat bottom is a total
  eclipse, so the companion must be luminous and large; a compact object cannot do that.
  The other 2 SPOC stars have V-shaped minima under rounded maxima.
- 3795442709482393344 (P = 0.30 d) has a 23% O'Connell effect; 5960768506334930560 has 16%.

The 9 "ellipsoidal-looking" folds are near-sinusoids. Photometry alone cannot tell these
from low-inclination contact binaries, which also look sinusoidal.

The automatic thresholds agreed with my eye calls for only 10 of 20 stars. The Fourier
numbers (A4/A2, frac_low) did not catch flat-bottomed minima: three SPOC total eclipsers
came out "ellipsoidal". The pre-registered numeric thresholds are not a usable classifier.
A real one has to be built and calibrated by injection (VISION.md rule 2).

### Amplitude vs the Gaia model

Median TESS A2 / Gaia RP A2 (flux units) is 0.96 for QLP and 1.65 for SPOC
(`amp_ratio_tess_over_gaiaRP`). The SPOC targets have CROWDSAP 0.04 to 0.29, meaning only
4 to 29% of the aperture flux is the target, so PDCSAP's crowding correction is large and
probably overshoots. In these bulge fields the amplitude test is not diagnostic. Whether
QLP SAP flux is corrected for blending is **UNVERIFIED**. Shapes are unaffected by a
constant blend, so the class calls stand.

## 4. Cross-check against VSX and SIMBAD (scripts/lane1_xmatch.py)

Endpoint note: CDS (unistra) returned "Page unavailable" on 2026-12-03; all queries went
to the CfA mirror https://vizier.cfa.harvard.edu (VizieR `B/vsx/vsx`, Sesame for SIMBAD).

- **VSX, whole strong subset:** 307 of 366 have a VSX entry within 3 arcsec. 123 of those
  are imports of Gaia's own DR3 classification (named "Gaia DR3 ..."), so not independent.
  The **184 independent entries** (OGLE 141, ZTF 24, ASAS-SN 10, others) are typed
  E 103, EC 31, EW 22, EB 11, **ELL 7**, RS 4, RRC 4, RRC|EC 1, VAR 1. So 167 of 184 (91%)
  are called eclipsing or contact (E/EC/EW/EB) by an independent survey and 7 (4%)
  ellipsoidal.
- **SIMBAD, the 20 probed:** 19 found; 17 EB*, 1 El*, 1 V*. SIMBAD ingests Gaia DR3
  classes, so it is not independent either.
- **Combined, post hoc (not pre-registered), 20 probed stars** (`combined_tally`):
  8 contact by TESS shape; 4 more that look ellipsoidal in TESS but are EC/EW/E in
  OGLE, ASAS-SN or GDS; 5 ellipsoidal and not contradicted; 1 other; 2 no data.
  Of the 5 not contradicted: 4040625109527562368 is OGLE BLG-ELL-10170 (independently
  ellipsoidal); 6029118517214215424 is typed RRC by ASAS-SN at exactly half the Gaia period,
  a common mix-up for EW stars; 6769626438624892288 (P = 22 d, M_G = 0.4) is typed RS
  (RS CVn, spotted) by Gaia DR3 itself, so its signal may be spots. Only
  6027696569384871936 and 4043797922160263680 have nothing pointing either way.

## 5. Verdict

**Lane 1 as framed ("find massive unseen companions among the strong candidates") is
heavily contaminated. Most of the strong subset looks like contact binaries.**

- In the probed 20: at least 12 of 18 usable stars are contact or eclipsing (8 by TESS
  shape, 4 more by independent surveys). 1 is independently called ellipsoidal. Every star
  with the best TESS data (SPOC 2-min) is a contact binary, 3 of 5 with total eclipses.
- In the whole strong subset: 91% of independently typed stars are eclipsing or contact;
  4% are ellipsoidal.
- Plausibility (an argument, not a measurement): q_min > 3 around stars with M_G of 2 to 3
  implies companions of roughly 4 Msun or more, i.e. black holes, in 1-day orbits. 366 of
  those would be more than ten times the 26 high-confidence BHs in the DR4 BH paper
  (https://arxiv.org/abs/2612.04279). Contact binaries are the far likelier explanation.
- Contamination rate for the strong subset: roughly 65 to 90% from this probe. The low end
  is 12 of 18 usable; the high end is the VSX fraction. Small, bright, bulge-heavy sample,
  so treat this as a rough range.

**What is still real and publishable:** the contamination itself. DR4 grew the strong
(three-sigma) subset from 2 to 366, all new and mostly in the bulge, and this probe says
most of them are contact binaries. A short RNAAS note ("the DR4 compact-companion strong
subset is dominated by contact binaries", with TESS + OGLE evidence and a cleaned list) is
within reach. A clean residual list of true ellipsoidals with large q_min is the follow-up
asset, and it would need RVs to confirm anything.

**What the full analysis would need:**
1. A light-curve classifier for ellipsoidal vs contact vs eclipsing that detects flat and
   V-shaped minima (not just Fourier ratios), calibrated by injecting each model at real
   TESS and Gaia cadence (the rigor gate). Today's thresholds agreed with eye calls only
   10 of 20 times.
2. Independent survey types for all 366 (OGLE ECL/ELL catalogues directly, ZTF, ASAS-SN),
   not via VSX's Gaia imports.
3. Blending control: TESS in the bulge is badly crowded. Use OGLE I-band light curves
   where they exist, or difference imaging on TESS cutouts.
4. A colour test: for a dark companion the BP and RP amplitudes follow one star's
   limb/gravity darkening; a contact pair of similar stars should look different.
   The Gaia BP/RP harmonics are already in the table (untested here).
5. Detrending that works for the 47 strong stars with P > 2 d. QLP SAP failed for 3 of
   the 4 long-period stars probed here.
6. For any survivor: Gaia RVS epoch statistics (not examined here; the median `range_rv`
   of 1,393 km/s in the strong subset means those raw numbers need care) and ground RVs.

**UNVERIFIED in this probe:** the meaning of NSS `g_luminosity_ratio` (231 strong stars
have an NSS EclipsingBinary fit with median 0.11, which would mean a luminous secondary);
QLP blending correction; VSX type definitions for imported OGLE entries ("E" is generic);
the DR3 contact-binary follow-up paper mentioned in the landscape doc.
