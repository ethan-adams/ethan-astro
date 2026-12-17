# Lane 4 probe: Gaia DR4 asteroid "wobble" detections

Status: feasibility probe, 2026-12-03. Informs a human go/no-go on Lane 4. Not the analysis.

## 1. Pre-registration (written before any periodogram was computed)

Written after reading the table schemas and catalog-level summary statistics
(`wobble_snr`, `p_value` ranges), and after checking the per-CCD error columns on one
asteroid to build the error model. No residual periodogram had been computed when this
section was committed.

### Question
Are the DR4 `astrometric_satellite_detections` windows real, independently re-detectable
signals, and are some of them on asteroids with no previously reported satellite?

### Samples (all fixed by `scripts/lane4_sample.py`, deterministic, seed 20261203)
- **TOP**: the 30 distinct asteroids with the highest `wobble_snr`, using each one's
  highest-SNR window.
- **KNOWN**: up to 10 asteroids in the Johnston confirmed list
  (https://www.johnstonsarchive.net/astro/astmoontable.html) that have a DR4 detection,
  not already in TOP, highest `wobble_snr` window each, ranked by `wobble_snr`.
- **CONTROL**: 10 numbered asteroids with no DR4 detection row, each matched in
  absolute magnitude (`sso_source.extrapolated_mag`, nearest) to a randomly drawn TOP
  member. For each, the window is the densest 10-day stretch of transits (as in
  Liberato et al. 2024, arXiv:2406.07195, Sec. 3.1).

### Time series
- Window: transits with epoch in [t0, t0 + 10 d], where t0 is the epoch of the
  detection's `transit_id` (DR4 docs: "the identifier associated with the first
  observation in the time window", windows are "maximum 10 days").
- Use CCD rows with `obs_rejected_by_fit = false`. Average `al_orbit_residual` per
  transit (a transit lasts under a minute; all wobble periods are hours).
- Per-transit error: sqrt(median(sigma_AL,random)^2 / n_ccd + median(sigma_AL,sys)^2),
  where sigma_AL is the RA/Dec covariance projected on `position_angle_scan`.
- Drop transits more than 5 robust sigma (1.4826 x MAD) from the window median.
- Need at least 6 transits, else the window is "insufficient".

### Periodogram
- Generalised Lomb-Scargle (astropy `LombScargle`, floating mean, with errors).
- Periods from 3 h to 3 x window span (the DR3 method's range), frequency step
  1 / (10 x span).
- Our period = highest peak.

### False-alarm level
- Time-scrambled null: 2000 random permutations of the (residual, error) pairs over the
  fixed epochs. FAP = (1 + #{scrambled max power >= observed}) / 2001.
- "Significant" means FAP < 0.01.

### Period agreement
- Match: |P_ours - P_gaia| <= max(0.10 x P_gaia, 2 x `wobble_period_error`).
- Alias match (recorded, NOT counted as a re-detection): f_ours = |f_gaia +/- k x 4/d|
  for k = 1, 2 (Gaia's 6 h spin), within the same tolerance in period.

### Outcomes per window
- **Re-detected**: significant AND period match.
- **Significant, other period**: significant, no match.
- **Not re-detected**: FAP >= 0.01.

### Catalog-level flags (from DR4's own numbers, no periodogram)
- **Weak by Gaia's own test**: `p_value` >= 5 (the column is in percent, see Sec. 2).
- **Low SNR**: `wobble_snr` < 1.
- **Spin confound**: wobble period within 5% of 0.5, 1 or 2 x `sso_source.spin_period`
  (a non-spherical body's photocentre moves with its rotation).
- **Known binary period check**: for detections on Johnston-confirmed binaries with a
  listed orbital period, match if |P_gaia - P_orb| <= 10% of P_orb.

### Pass threshold for "Lane 4 is real enough for a full analysis"
All three:
1. Gaia periods agree with literature orbital periods for >= 50% of known binaries that
   have a listed period in Gaia's searchable range (3 h to 30 d).
2. We re-detect (FAP < 0.01 and period match) >= 30% of TOP windows.
3. At most 2 of 10 CONTROL windows are significant.

Look-elsewhere note: about 50 windows are tested at FAP < 0.01, so about 0.5 chance
passes are expected before the period-match requirement, which cuts that further.

---

## 2. What the tables are (sources)

All counts in this doc come from the scripts named next to them. Data pulled 2026-12-03.

| Table | Rows | What it holds | Docs |
|---|---|---|---|
| `astrometric_satellite_detections` | 1,200 windows on 718 asteroids | one row per window of at most 10 days in which a periodic signal was found in the along-scan (AL) orbit-fit residuals: period (h), amplitude (mas), SNR, p_value | https://gea.esac.esa.int/archive/documentation/GDR4/Gaia_archive/chap_datamodel/sec_dm_performance_verification/ssec_dm_astrometric_satellite_detections.html |
| `astrometric_satellite_phys_model` | 719 rows on 718 asteroids | physical interpretation: satellite/primary size ratio, separation in primary radii, assumed pole | https://gea.esac.esa.int/archive/documentation/GDR4/Gaia_archive/chap_datamodel/sec_dm_performance_verification/ssec_dm_astrometric_satellite_phys_model.html |
| `sso_observation` | per CCD, per transit | `al_orbit_residual` (mas), RA/Dec random and systematic errors, scan angle, `obs_rejected_by_fit` | https://gea.esac.esa.int/archive/documentation/GDR4/Gaia_archive/chap_datamodel/sec_dm_solar_system/ssec_dm_sso_observation.html |
| `sso_source` | 436,551 | per asteroid: name, H (`extrapolated_mag`), `spin_period` | DR4 data model, Solar System section |

- These are **performance verification** products, not part of the main processing.
  The paper is "Gaia DR4: Dynamical and physical properties of small bodies from epoch
  astrometry", expected 2027 (https://www.cosmos.esa.int/web/gaia/dr4-papers). Its
  summary says "a systematic search for periodic signals in the residuals provides a list
  of 718 candidate binary asteroids", and warns that SSO epoch astrometry "is based on a
  preliminary attitude, of which the uncertainty dominates the measurement errors"
  (https://gea.esac.esa.int/archive/documentation/GDR4/Gaia_archive/chap_cu9pvp/sec_cu9pvp_dpacp262/).
- The docs say the detection table "contains parameters estimates for some known binary
  asteroids", so known binaries may be in it by design, not only by blind detection.
- Method lineage: Liberato et al. 2024 (Gaia DR3, arXiv:2406.07195): 10-day windows,
  generalised Lomb-Scargle on AL residuals, periods 3 h to 3x window, p-value from
  10,000 Gaussian-noise simulations, cut at 0.05. They note that 0.05 over 30,030
  windows already implies about 1,500 false positives. Follow-up on Gaia FPR:
  Liberato et al. 2026, "Follow the wobble", A&A 711, A299, arXiv:2605.22702 (343
  candidates in 410 windows, 9 known binaries recovered).
- **p_value units.** The data model says "Dimensionless[percentage/100]", but values run
  0 to 99.64 and 788 of 1,200 rows exceed 1, so the column is in **percent**
  (`results/lane4_catalog.json: p_value_units`). It is the chance that pure noise with the
  same sampling gives a wobble this strong.

## 3. Catalog-level findings (`scripts/lane4_catalog.py` -> `results/lane4_catalog.json`)

Figure: `figures/lane4/distributions.png`.

- **Weak by Gaia's own test:** 481 of 1,200 windows (40%) have p_value >= 5%. Only 412
  have p < 1%. 327 windows have SNR < 1; 200 are both. Median SNR 1.32, median p 2.28%.
- Per asteroid: 158 of 718 have a best-SNR window that is weak (p >= 5%); 40 have every
  window weak.
- **SNR and p_value disagree.** Six of the top 30 windows by SNR have p >= 5% (up to 82%)
  (`results/lane4_summary.json: top_gaia_p_ge_5pct`). SNR is amplitude over its own
  error, which can be large when a sinusoid is fit through a gap (see Sec. 4).
- **Periods:** 7.0 to 226.5 h, median 18.1 h. Small spikes near Gaia's scan harmonics:
  41 windows within 2% of 12 h vs 27 in neighbouring bins, 23 vs 15 at 18 h, none at 24 h.
  This echoes the DR3 paper's note on scanning-law periods. Modest, not dominant.
- **Spin confound:** 88 of the 972 windows with a DR4 spin period have a wobble period
  within 5% of 0.5, 1 or 2 spin periods. Not calibrated against chance; flagged for a
  full analysis.
- **Prior reports** (per asteroid, Johnston archive, both pages updated Nov 2026):
  13 confirmed binaries, 263 earlier Gaia candidates (Liberato 2024 / 2026 refs L24e and
  L26a), 12 with other unconfirmed reports, **430 in no list**. Of those 430, 394 have at
  least one window with p < 5% and 47 have a best window with SNR >= 3.

### Reproduce known answers (pre-registered criterion 1)
Figure: `figures/lane4/known_vs_gaia_period.png`; table `results/lane4_known_periods.csv`.

- 13 confirmed binaries have DR4 windows (20 windows). All have a listed orbital period
  in Gaia's range.
- Gaia's period is within 10% of the literature orbital period for **5 of 13 asteroids
  (38%)** and 5 of 20 windows: (720) Bohlinia, (1770) Schlesinger, (1879) Broederstroom,
  (31450) Stevepreston, (47171) Lempo (inner pair). One more window, (1967) Menzel at
  31.9 h vs 63.1 h, sits at P/2. The rest are not simple harmonics.
- Of the 13 literature periods, 8 come from lightcurve mutual events (well pinned),
  3 from occultations (often estimated) and 2 from HST orbits of TNOs (`method` column in
  `results/lane4_known_periods.csv`). For the 8 lightcurve binaries the disagreement is
  on Gaia's side.
- Pravec's Binary Asteroid Parameters database (http://www.asu.cas.cz/~asteroid/binastdata.htm)
  was last released 2019-01-06; Johnston's list is newer and was used instead.
  UNVERIFIED that Pravec adds anything Johnston lacks.

## 4. Independent re-detection (`scripts/lane4_sample.py`, `scripts/lane4_periodogram.py`, `scripts/lane4_summary.py`)

Figures: `figures/lane4/outcomes.png`, `periodograms_top.png`,
`periodograms_known_control.png`, `worked_example.png`, `worked_example_top_snr.png`.
Per-window table: `results/lane4_periodograms.csv`.

| Group | n | Re-detected | Significant, other period | Not re-detected |
|---|---|---|---|---|
| TOP (by SNR) | 30 | **11 (37%)** | 6 (2 at a 6 h-spin alias of Gaia's period) | 13 |
| KNOWN binaries | 10 | 5 | 0 | 5 |
| CONTROL (no detection) | 10 | n/a | **2 significant** ((177), (930)) | 8 |

Five control picks had fewer than 6 transits in their densest 10-day window and were
replaced by the pre-drawn spares, as the sample script allows.

What this shows:

1. **Gaia's peaks are real features of the public residuals.** Our periodogram peak sits
   on Gaia's period in 17 of 30 TOP windows and 9 of 10 KNOWN windows, regardless of
   significance. The pipeline is reproducible from `sso_observation` alone, one small TAP
   query per asteroid (seconds to half a minute each).
2. **Gaia's period is often not the satellite period.** Of the 5 KNOWN windows we
   re-detect, only 2 ((31450), (1879)) have a Gaia period that matches the literature
   orbit. (9069) Hovland is re-detected strongly at 131 h, but its satellite orbits in
   30 h. A strong, reproducible wobble is not the same as a satellite.
3. **Most top-SNR "wobbles" are less than one cycle.** (Exploratory, not pre-registered.)
   In 11 of the top 30 windows the data span is shorter than one Gaia period. 8 of our 11
   re-detections are in that group, and so are all 5 re-detections on asteroids with no
   prior report. The worst case is the single highest-SNR window in DR4, (1776) Kuiper
   (SNR 39.9): two clumps of points with a 6.5 mas sinusoid (13 mas peak to trough) drawn
   through the empty gap
   (`worked_example_top_snr.png`). A slow trend from an imperfect orbit fit looks the
   same. Our test passes it too, so our test has the same blind spot.
4. **The scrambled null is too optimistic.** 2 of 10 controls are "significant" at
   FAP < 0.01, where 0.1 is expected. One of them, (930) Westphalia, shows the same
   >100 h shape as the top detections. Permuting residuals ignores correlated noise from
   the preliminary attitude and orbit-fit trends.
5. Only 2 TOP re-detections cover at least 1.5 cycles: (13558) and (9644). Both were
   already Gaia FPR/DR3 candidates. The clean worked example, (31450) Stevepreston (a known
   binary, 25 transits, 1.5 cycles, Gaia 56.6 h, ours 54.8 h, literature 53.5 h), shows
   what a real detection looks like (`worked_example.png`).

## 5. Verdict against the pre-registered threshold

| Criterion | Threshold | Result | Pass? |
|---|---|---|---|
| 1. Gaia period = literature period for known binaries | >= 50% | 5 / 13 = 38% | **No** |
| 2. We re-detect TOP windows | >= 30% | 11 / 30 = 37% | Yes on paper (8 of 11 cover < 1 cycle) |
| 3. Control false alarms | <= 2 / 10 | 2 / 10 | Yes, at the limit |

**The pre-registered gate fails.** Answers to the probe's questions:

- **Many weak or spurious?** Yes. 40% of windows fail Gaia's own 5% p-value, the top of
  the SNR ranking is dominated by sub-cycle fits, and Gaia's period matches the known
  orbit for only 38% of known binaries.
- **Some new?** 430 of 718 asteroids are in no known-binary or candidate list. But the
  Gaia team already published them, and none of the 5 "new" re-detections in our top 30
  covers a full cycle. Credible new satellites from this probe: **0**.
- **Can we re-detect independently?** Mechanically yes (17 of 30 peaks line up with
  Gaia's). As evidence of a satellite, rarely: 2 TOP windows survive the cycle check.

Recommendation: **do not run Lane 4 as a discovery lane now.** Gaia astrometry alone
cannot carry a satellite claim at these SNRs, and the DR4 authors (Liberato, Tanga et al.)
will publish their own vetting in 2027. A narrower option, if wanted later: a short
public vetting note (RNAAS) on the sub-cycle, long-period windows and the known-binary
mismatch. That is an audit, not a discovery.

## 6. What a full analysis would need

1. Keep only windows covering >= 1.5 cycles, and fit trend plus sinusoid jointly.
2. A null that keeps correlated noise: block bootstrap, or residuals of size- and
   sampling-matched non-detected asteroids (an empirical null from hundreds of controls,
   not 10).
3. Injection-recovery (rigor rule 2): plant wobbles of known period and amplitude into
   control residuals; measure the hit rate and period accuracy vs SNR and cycles covered.
4. Coherence across windows: a real satellite gives the same period in every window over
   5.5 years. Multi-window asteroids (1,200 windows on 718 asteroids) allow this test.
5. Rotation confound: compare against DR4 spin periods and shape models (88 windows
   flagged here).
6. Independent confirmation before any claim: lightcurve mutual events or a stellar
   occultation (see arXiv:2606.13353 on occultation follow-up of Gaia candidates).
7. Contact the DR4 SSO team (Liberato, Tanga) before publishing; they own the method.

### Reporting route
- **CBAT** (Central Bureau for Astronomical Telegrams) is where discoveries of
  "satellites of major/minor planets" are announced, via CBETs and IAUCs
  (https://tamkin3.eps.harvard.edu/WhatToReport.html; report form
  https://tamkin3.eps.harvard.edu/DiscoveryForm.html). Recent CBETs are subscriber-only.
  Satellites get designations like S/2012 (2577) 1. UNVERIFIED: whether CBAT accepts an
  astrometric-only satellite candidate without photometric or imaging confirmation; it
  likely does not.
- **MPC** handles astrometry and designations of the primaries. UNVERIFIED: whether it
  takes satellite discovery reports; nothing found saying it does.
- In practice the Gaia astrometric candidates entered the literature through refereed
  papers (A&A) and are then listed by Johnston as unconfirmed "other reports"
  (https://www.johnstonsarchive.net/astro/asteroidmoonsq.html). For us the realistic
  outlet is RNAAS, after ground-based confirmation, with a professional co-author.

## 7. Reproduce

```
PYTHONPATH=. uv run python scripts/lane4_fetch.py        # tables + Johnston lists -> data/lane4/
PYTHONPATH=. uv run python scripts/lane4_catalog.py      # counts, distributions, known periods
PYTHONPATH=. uv run python scripts/lane4_sample.py       # TOP / KNOWN / CONTROL windows
PYTHONPATH=. uv run python scripts/lane4_periodogram.py  # ~15 min, ~55 small TAP queries
PYTHONPATH=. uv run python scripts/lane4_summary.py      # derived counts
PYTHONPATH=. uv run python scripts/lane4_figures.py      # periodogram figures
```
