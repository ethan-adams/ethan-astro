# Gaia DR4 epoch astrometry: model, conventions, and the reproduction gate

Status: written 2026-12-03, the day after DR4. The "Gate pre-registration" section below was
committed **before** the gate script was run on the gate sample. Results go in the
"Gate result" section and are produced by `scripts/gate_reproduce_nss.py`.

Code: `parallax/astrometry.py` (model and fitters), `parallax/gaia.py` (archive access).

## Sources

Official DR4 documentation (fetched 2026-12-03):

- Epoch astrometry datamodel:
  https://gea.esac.esa.int/archive/documentation/GDR4/Gaia_archive/chap_datamodel/sec_dm_astrometry/ssec_dm_epoch_astrometry.html
- Astrometry chapter, Sect. 4.5.1 "Epoch astrometry" (projection, scan angle, model Eq. 4.144):
  https://gea.esac.esa.int/archive/documentation/GDR4/Data_processing/chap_cu3ast/sec_cu3ast_epoch_data/ssec_cu3ast_epoch_astrom.html
- nss_two_body_orbit datamodel:
  https://gea.esac.esa.int/archive/documentation/GDR4/Gaia_archive/chap_datamodel/sec_dm_non--single_stars/ssec_dm_nss_two_body_orbit.html
- NSS astrometric-binary models, Sect. 11.2.4 (orbit model Eq. 11.9):
  https://gea.esac.esa.int/archive/documentation/GDR4/Data_analysis/chap_cu4nss/sec_cu4nss_astrobin/ssec_cu4nss_astrobin_models.html
- NSS pre-processing, Sect. 11.1.3 (filtering, per-transit binning, TUWE, perspective acceleration):
  https://gea.esac.esa.int/archive/documentation/GDR4/Data_analysis/chap_cu4nss/sec_cu4nss_intro/ssec_cu4nss_intro_preprocessing.html
- gaia_exoplanet_candidates datamodel:
  https://gea.esac.esa.int/archive/documentation/GDR4/Gaia_archive/chap_datamodel/sec_dm_performance_verification/ssec_dm_gaia_exoplanet_candidates.html
- DR4 known issues (no epoch-astrometry entry as of 2026-12-03): https://www.cosmos.esa.int/web/gaia/dr4-known-issues
- DataLink products: https://www.cosmos.esa.int/web/gaia-users/archive/datalink-products

Reference tools and worked examples published by ESA/DPAC:

- `gaiasupdate` (ESA), reproduces the AGIS 5/6-parameter fit from epoch astrometry:
  https://github.com/esa/gaia-supdate
- June 2026 pre-release of DR4 epoch astrometry for 12 sources:
  https://www.cosmos.esa.int/web/gaia/dr4-prerelease
  (data: https://anonftp.cosmos.esa.int/pub/GAIA_PUBLIC_DATA/Gaia_DR4/dr4-prerelease/gaia-dr4-prerelease-epoch-astrometry_2026-06-26.zip).
  It shipped a Python orbit-fit notebook (Gaia BH3, uses kepmodel + pystrometry + gaiasupdate):
  https://github.com/esa/gaia-bhthree/tree/gaia-dr4-prerelease
  (`Gaia-DR4-prerelease_BH3_fit_astrometric_orbit.ipynb`).
- DR4 tutorials: https://github.com/esa/gaia-jupyter-notebooks/tree/main/data-release-4-tutorials
- NSS filter library referenced from Sect. 11.1.3.1 (nsstools-dr4): https://gitlab.obspm.fr/gaia/nsstools-dr4

We did not use any of these tools' code; our implementation is independent and checked
against them only through the published catalogue values.

## The data

One DataLink request per source (`RETRIEVAL_TYPE=EPOCH_ASTROMETRY`,
`DATA_STRUCTURE=DATAMODEL_STANDARD`, `FORMAT=votable`, `RELEASE=Gaia DR4`) returns one
VOTable with one row per field-of-view transit. **Multi-id requests return a zip with one
VOTable per source** (checked 2026-12-03 with 2 ids). `gaia.split_datalink` also handles a
multi-table VOTable in case the service changes. Anonymous requests are limited to 50 ids.
`DATA_STRUCTURE=INDIVIDUAL` is rejected ("deprecated").

Table-level PARAMs carry `source_id`, `ra0`, `dec0`. Per-CCD array columns have 10 entries:
index 0 is the sky mapper (SM) and 1..9 are AF1..AF9. DR4 docs strongly advise against SM
centroids; we always drop them.

| column | meaning (DR4 docs) | how we use it |
|---|---|---|
| `centroid_pos_al` [mas] | local-plane coordinate w of the image centroid, gnomonic about (ra0, dec0) | the measurement |
| `centroid_pos_error_al` [mas] | its formal error, includes calibration excess noise | weight, plus fitted jitter |
| `scan_pos_angle` ψ [deg] | position angle of +w, from North through East | w = Δα*·sinψ + Δδ·cosψ |
| `parallax_factor_al` | ∂w/∂ϖ, one per transit (at AF4), evaluated at t not t_B | parallax column |
| `obs_time_tcb` [ns] | TCB at Gaia, ns since J2010.0 = JD 2455197.5 | time |
| `obs_time_bary_corr` [ns] | TCB(barycentre) − TCB(Gaia) at AF4 | t_B = obs_time_tcb + obs_time_bary_corr |
| `used_by_agis_al` | CCD used by AGIS-DR4 in AL | filter (modes `agis`, `nss+agis`) |
| `colour_factor_al` | ∂w/∂ν_eff of the PSF/LSF model | not used (see below) |
| `agis_source_excess_noise` [mas] | unscaled AGIS source excess noise | only to reproduce AGIS weights |

(ra0, dec0) is the standard-solution mean position at J2017.5. For the example source
4253662767320507520 the file's ra0/dec0 equal gaia_source ra/dec to the printed precision.

Reference epoch: `gaia_source.ref_epoch = 2017.5` (queried), J2017.5 = JD 2457936.875 TCB.

## The along-scan model we fit

DR4 Eq. 4.144 (Sect. 4.5.1), with s = sinψ, c = cosψ, t = t_B − J2017.5 in Julian years:

    w = s·Δα*₀ + c·Δδ₀ + f_ϖ·ϖ·k + (s·μα* + c·μδ)·t·k                   5 astrometric params
        + X(E)·(c·A + s·B) + Y(E)·(c·F + s·G)                          photocentre orbit
    X = cos E − e,  Y = √(1−e²) sin E,  E − e sin E = M = 2π (t_B − T)/P

Equivalently Δα*_orb = B·X + G·Y and Δδ_orb = A·X + F·Y (Thiele-Innes, mas). k = 1 − μ_r·t is
the perspective-acceleration factor (NSS Eq. 11.2, μ_r = RV·ϖ/A_u, applied when the NSS row
provides `rv_used_in_astrometry`; it matters only for nearby fast stars like TZ Ari).

Thiele-Innes from Campbell (DR3/DR4 NSS convention):
A = a₀(cosω cosΩ − sinω sinΩ cos i), B = a₀(cosω sinΩ + sinω cosΩ cos i),
F = −a₀(sinω cosΩ + cosω sinΩ cos i), G = −a₀(sinω sinΩ − cosω cosΩ cos i).
Inverse: u = (A²+B²+F²+G²)/2, v = AG − BF, a₀ = √(u + √((u+v)(u−v))); tan(ω+Ω) = (B−F)/(A+G);
tan(ω−Ω) = −(B+F)/(A−G); tan⁴(i/2) = [(A−G)²+(B+F)²]/[(A+G)²+(B−F)²]. Round-trip tested in
`tests/test_astrometry.py`.

T (`t_periastron`) is in days relative to J2017.5, folded into [−P/2, P/2).

How the fit works (`fit_orbit`): the 9 linear parameters (5 astrometric + A, B, F, G) are
solved exactly at every grid point in (P, e, T); the grid is uniform in frequency with step
1/(5 × baseline), e ∈ {0, 0.2, 0.4, 0.6, 0.8}, 8 periastron phases. The best 5 distinct
periods are refined by nonlinear least squares in (log P, e, T/P) with the linear parameters
projected out. The jitter is re-fitted for the orbit model and the search repeated (2 passes).
Uncertainties come from the Jacobian of all 12 parameters at the optimum; a₀ and i errors by
Monte Carlo from the Thiele-Innes covariance.

Noise model: σ² = σ_formal² + s², with the jitter s fitted by restricted maximum likelihood
(REML: removes the ~k/n low bias of plain ML). Gaia NSS also fits a jitter
(`astrometric_jitter`), and its published errors include it.

### Per-CCD vs per-transit

The 8-9 AF CCDs of one transit are taken within about a minute and share attitude errors, so
their errors are correlated. A jitter added independently per CCD would treat correlated
noise as independent and overstate the precision. We therefore fit **transit-binned**
data (weighted mean over CCDs, σ = 1/√Σw, as DR4 NSS did, Sect. 11.1.3.1 step 6). Within a
transit the model terms (ψ, parallax factor, orbit phase) are constant to high accuracy, so
binning loses no orbit information. Per-CCD fitting is still available (`binned=False`) and
is what reproduces AGIS (σ² = σ_formal² + agis_source_excess_noise²).

### Data selection modes (`astrometry.select`)

- `agis`: AF CCDs with `used_by_agis_al`.
- `nss`: the reproducible parts of the DR4 NSS recipe (Sect. 11.1.3.1): AF only; finite
  values; `blended` false; `obs_time_tcb > 154999999999813535` (drops data before
  29 Nov 2014); `ccd_proc_flags ∈ {0, 8192}`; CFS transits dropped (keep
  `g_class > 1 or g_mag ≤ 13.3`); 3σ MAD clip within each
  transit with ≥ 5 CCDs before and after; weighted mean; TUWE inflation when TUWE > 1.1;
  drop transit pairs closer than the FoV separation minus 0.1 h.
- `nss+agis`: both of the above. **Default for orbit work.** It follows the NSS recipe and
  also honours `used_by_agis_al`.

Not reproducible (flags not published): the yielding-peak and low-priority double
detection filters.

### Chromaticity

The NSS Orbital model (Eq. 11.9) has no chromaticity term, and AGIS 5-parameter sources use
a fixed ν_eff, so we fit no colour term. `colour_factor_al` is kept in the tidy table for
later work (6-parameter sources, or a colour-offset nuisance parameter).

## Ambiguities and open questions in the docs

1. **CFS filter (resolved).** The docs give "(to reproduce: g_class > 1 or g_mag ≤ 13.3)".
   At first this looked incoherent, but the DR4 window classes run 0-3, not 0-2. In our 57
   cached sources, transits with G ≤ 13.3 have g_class 0, 1 or 2, transits with 13.3 < G ≤ 16
   are almost all class 2, and fainter ones are class 3. So the parenthetical is a keep rule
   that drops faint stars observed with bright-star (class 0/1) windows, i.e. Calibration
   Faint Stars. We apply it literally. (The gate was run with an earlier, narrower version
   that only rejected class 0; no cached transit has class 1 with g_mag > 13.3, so no gate
   number changes.)
2. **ra0/dec0 vs gaia_source ra/dec** may differ slightly for some sources (the reference
   point is the standard-solution position). We always fit the offsets Δα*₀, Δδ₀, so this
   does not matter for the fit.
3. **Orbital Thiele-Innes columns.** For `Orbital` rows DR4 publishes Campbell elements +
   `semi_major_axis` with a full covariance; the TI columns may be empty. We compare P, e,
   T, a₀ and ϖ, which are published directly.
4. **a₀ from A, B, F, G** is not written out in any DR4 page we found; we use the standard
   DR3 formula (above) and verify it by round trip.
5. **Sign of the colour term** (gaiasupdate multiplies colour_factor_al by −10³; nsstools uses
   (pseudocolour − ν_eff)·cf) is not documented. Irrelevant here because we fit no colour term.
6. **Multiple rows per source.** nss_two_body_orbit can hold several solutions for one source
   (e.g. TZ Ari has `Orbital` and `OrbitalAlternative`). Always filter on `solution_type`.
7. The DR4 astrometry paper (Hernandez et al. 2026) with full local-plane details was not
   found on arXiv on 2026-12-03.
8. `nss_two_body_orbit.original_solution_types` is a 2-D char column (arraysize `50x*`) that
   astropy cannot decode in BINARY2; `gaia.query` falls back to TABLEDATA.

## Gate pre-registration (fixed before running)

**Question.** Does our independent fitter, run blind on DR4 epoch astrometry, recover the
orbits Gaia DR4 published?

**Sample** (`results/gate_sample.csv`, built by `scripts/select_samples.py`, deterministic):
21 sources with `solution_type='Orbital'` and 50 ≤ P ≤ 1500 d: TZ Ari and GJ 876; all 7
`KnownOrbit` exoplanet candidates in range (HD 221585, HD 190228, HD 180314, TOI-2295,
GJ 849, HD 217786, GJ 317) plus the most significant `ExoProba` candidate (8 from
gaia_exoplanet_candidates in total); and 11 from a
1-in-20011 source_id slice of all Orbital solutions, one per (period bin × a₀ bin) cell
(period bins 50/200/500/1000/1500 d, a₀ bins 0/0.3/0.6/∞ mas). P spans 61-1388 d and a₀
spans 0.07-1.88 mas.

Disclosure: TZ Ari was fitted during development (before this section was written), and it
helped choose `nss+agis` as the primary mode. No other gate source was fitted before this
commit.

**Procedure (primary).** Mode `nss+agis`, transit-binned, REML jitter, perspective
acceleration from the NSS row's `rv_used_in_astrometry` when ϖ > 5 mas. **Blind** period
search over 10-4000 d (no use of Gaia's P, e, T as starting values).

**Metric.** pull_X = (ours − Gaia)/σ_Gaia for X ∈ {P, e, a₀, ϖ}. Gaia's σ is the published
error, which already includes Gaia's jitter. Both fits use the same data, so a correct
reproduction should give pulls well below 1; the criteria are deliberately loose enough
to allow for unreproducible filtering steps.

**Pass criteria (all four must hold):**

- C1: median |pull_P| < 1
- C2: ≥ 85% of sources have |pull_P| < 3 (≥ 18 of 21)
- C3: median |pull_ϖ| < 1
- C4: median |pull_e| < 1 and median |pull_a₀| < 1

**Reported but not pass/fail:** T pulls (mod P); the ratio σ_ours/σ_Gaia; our jitter vs
`astrometric_jitter`; the same table for modes `nss` and `agis`; a per-source list of
failures with a reason (alias, low significance, filtering).

## Injection-recovery pre-registration

**Sample** (`results/null_sample.csv`): 40 single-star-looking sources: AGIS 5-parameter
astrometry (`astrometry_origin='all_source_astrometry'`, `astrometric_params=95`),
RUWE < 1.1, no row in nss_two_body_orbit, 10 in each G bin (11-13, 13-15, 15-17, 17-18.5),
from four sky patches.

**Statistic.** D = 2 (ln L_orbit − ln L_single), each model with its own REML jitter,
from a blind search over 10-4000 d. Mode `nss+agis`, transit-binned.

**False-alarm threshold.** Calibrated on the uninjected data: D for the 40 real sources,
plus 10 wild-bootstrap null realizations per source (5-parameter best fit + its residuals ×
random ±1 signs, same times, scan angles and errors). D* = 99th percentile of that null set
(1% false-alarm probability per source).

**Injection grid.** 12 periods log-spaced 20-3000 d × 10 amplitudes a₀/σ_AL log-spaced
0.3-10, where σ_AL = √(median σ_transit² + s₀²) is the source's per-transit AL noise (s₀ =
the 5-parameter jitter). One injection per (source, P, amplitude): e uniform in [0, 0.5],
isotropic orientation, uniform T. Injections are added to the real data, so the real noise
is kept.

**Outputs.** Efficiency maps for (a) D > D*, and (b) D > D* and recovered period within 5%
of the injected one. Headline: the a₀/σ_AL where (b) crosses 50%, per period.

## Results

### Baseline: the single-star model reproduces AGIS

`scripts/validate_agis5p.py`, all 40 null-sample stars, per-CCD `used_by_agis_al` data,
σ² = σ_formal² + agis_source_excess_noise², compared with `all_source_astrometry`:

| parameter | median \|pull\| | max \|pull\| | median σ_ours/σ_Gaia |
|---|---|---|---|
| parallax | 0.020 | 0.247 | 1.000 |
| μα* | 0.048 | 0.248 | 0.999 |
| μδ | 0.026 | 0.135 | 1.000 |
| Δα*₀ | 0.019 | 0.137 | 1.000 |
| Δδ₀ | 0.084 | 0.506 | 0.997 |

The abscissa model, the scan-angle convention and the parallax-factor sign are right, and the
DR4 docs' claim that AGIS can be reproduced "with negligible deviations" holds.
(`results/agis5p_reproduction.csv`, `figures/agis5p_reproduction.png`.)

### Gate result: PASS

`scripts/gate_reproduce_nss.py`, run after the pre-registration commit (43ad7e9).
Primary mode `nss+agis`, 21 sources, blind search 10-4000 d:

| criterion | threshold | result | |
|---|---|---|---|
| C1 median \|pull_P\| | < 1 | 0.244 | pass |
| C2 fraction \|pull_P\| < 3 | ≥ 0.85 | 1.00 (21/21) | pass |
| C3 median \|pull_ϖ\| | < 1 | 0.337 | pass |
| C4 median \|pull_e\| / \|pull_a₀\| | < 1 / < 1 | 0.440 / 0.343 | pass |

Reported diagnostics: median |pull_T| = 0.360. Median σ_ours/σ_Gaia = 0.97 (P), 0.99 (ϖ),
1.33 (a₀, see below). Our jitter tracks Gaia's `astrometric_jitter` (e.g. TZ Ari 0.032 vs
0.036 mas, GJ 876 0.050 vs 0.052 mas).

Secondary modes (same criteria): `nss` passes (median |pull| P 0.257, ϖ 0.351, e 0.440,
a₀ 0.343, 21/21 P within 3σ). `agis` also passes (P 0.364, ϖ 0.408, e 0.327, a₀ 0.263) but
only 20/21 P within 3σ. Its failure is source 5776461018594384896 (the ExoProba candidate,
P pull −5.1), where the extra AGIS-accepted CCDs push the fitted jitter to 0.333 mas
against Gaia's 0.057. In `agis` mode TZ Ari also shifts to P = 775 d (pull 2.5). So the
NSS filtering recipe matters, and `nss+agis` is the right default for orbits.

Failures and oddities, with reasons (`scripts/gate_diagnostics.py`, `results/gate_diagnostics.csv`):

- **HD 221585 (a₀ pull +8.7).** Our fit runs to the eccentricity bound (e = 0.97 vs Gaia
  0.736) where periastron is unsampled and a₀ is unconstrained (ours 0.25 ± 0.53 mas, Gaia
  0.103 ± 0.017 mas). Refitting with (P, e, T) fixed at Gaia's values gives a₀ = 0.094 mas
  and a likelihood only 2Δln L = 1.33 worse. It is a flat valley at low significance (Gaia
  significance 6.1), not a disagreement about the data.
- **Likelihood check.** For all 21 sources our optimum has ln L ≥ the likelihood at Gaia's
  (P, e, T) (linear parameters and jitter refitted). The largest gap is 2Δln L = 2.23
  (GJ 849), so Gaia's solution always lies inside our uncertainty region.
- **a₀ errors.** fit_orbit reports a Monte-Carlo a₀ error (median 1.33 × Gaia's). Propagated
  linearly from the same covariance it matches Gaia (median ratio 1.03). For weak orbits the
  a₀ distribution is skewed, and the linear error understates it (e.g. source
  2048060897487655552: linear 0.024, Monte Carlo 0.086 mas). Gaia's published a₀ errors
  behave like linear ones. That is worth keeping in mind before trusting small a₀/σ.

What the gate does and does not show: our model, conventions, data selection and optimizer
reproduce Gaia's published orbits from the public epoch data. It does not show that those
orbits are astrophysically right, and the sample is 21 well-detected Orbital solutions, not
the marginal ones.

### Injection-recovery result

`scripts/injection_recovery.py` (`results/injection_summary.json`, `injection_null.csv`,
`injection_recovery.csv`): 40 sources, 440 null searches, 4800 injections.

Deviations from the pre-registration, disclosed: (1) to make 5,240 blind searches
affordable, the search grid is lighter than the gate's (e ∈ {0, 0.3, 0.6}, 6 phases,
frequency oversampling 3, 3 refined candidates, 2 passes). It is identical for null and
injected data, so the threshold and the efficiencies are consistent with each other, but
not directly with the gate's settings. (2) No perspective-acceleration term for these stars
(μ_r = 0). This is harmless here: the largest parallax in the sample is 3.25 mas, below the
5 mas limit where NSS applies it.

**Threshold.** D* = 37.7 (99th percentile of the 440 null searches). Median σ_AL of the
sample is 0.115 mas; the median data span after the NSS time cut is 1741 d (4.8 yr).

**Headline.** 50% of injected orbits are detected *and* get the right period (within 5%) at
a₀/σ_AL = 1.25-1.62 for every period from 20 to 1206 d. For this sample's median noise,
that is a₀ ≈ 0.14-0.19 mas. Detection alone reaches 50% at a₀/σ_AL = 0.99-1.28 out to
1902 d and 2.46 at 3000 d. The period is lost once P approaches the data span: at
P = 1902 d at most 35% of orbits get the right period even at a₀/σ_AL = 10, and at 3000 d
almost none do.

**False alarms on real data are higher than the bootstrap says.** 3 of the 40 real,
uninjected stars (7.5%) exceed D*, against 0.5% of the wild-bootstrap copies. All three
best-fit periods are long (1474, 1700 and 3673 d), and every other real star stays below
D*. The wild bootstrap shuffles residual signs independently per transit, so it cannot
mimic slow, correlated noise (or real long-period companions). Two readings, not yet
separated: (a) residual systematics on multi-year timescales, so D* must rise for long
periods; or (b) some RUWE < 1.1 "single" stars really have long-period companions that
Gaia's NSS pipeline did not publish. The strongest case is source 3000000060301069696
(G = 14.8, RUWE 1.04, D = 123, best P ≈ 1700 d, a₀ ≈ 0.46 mas). Until this is
understood, treat any detection with P ≳ 1000 d as needing a stricter, period-dependent
threshold.
