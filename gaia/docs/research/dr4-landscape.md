# Gaia DR4 landscape: what is there, what is taken, where we fit

Written 2026-12-03, one day after release. All row counts below come from live `COUNT(*)` queries
against the anonymous TAP endpoint `https://gea.esac.esa.int/tap-server/tap/sync` (schema `gaiadr4`)
on 2026-12-03, unless a URL is given. Column names come from the archive's VOSI table list
(`https://gea.esac.esa.int/tap-server/tap/tables`). Anything I could not check is marked **UNVERIFIED**.

Key sources used throughout:

- DR4 content page: https://www.cosmos.esa.int/web/gaia/dr4
- DR4 papers page: https://www.cosmos.esa.int/web/gaia/dr4-papers
- DR4 exoplanets page: https://www.cosmos.esa.int/web/gaia/dr4-exoplanets
- arXiv listing of DR4 papers (title search): https://arxiv.org/search/?query=%22Gaia+Data+Release+4%22&searchtype=title&order=-announced_date_first&size=200

---

## 0. TL;DR

- DR4 is 66 months of data, about 2.8 billion sources, about 400 TB; `epoch_astrometry` alone is 129,625,750,708 rows (https://www.cosmos.esa.int/web/gaia/dr4).
- Epoch astrometry works anonymously, per source, through the DataLink data server. I measured **about 30 to 50 seconds per source** and **160 to 240 KB of CSV per source**. Download, not compute, is our bottleneck. An independent DR4 methods paper says the same: "selecting which sources to download limits a DR4 search more than computing does" (https://arxiv.org/abs/2612.02630).
- Epoch *photometry* retrieval returned HTTP 500 twice today (see section 1.1). Treat it as down for now.
- The Gaia team openly handed several things to the community: dark companions in solution types they skipped, orbits beyond 200 pc, injection-recovery selection functions, independent BH reanalysis (sections 2 and 3).
- Crowded: astrometric exoplanet orbit fitting (at least six tool papers in November 2026), wide-binary gravity tests, and the 26 headline black holes.
- **Top recommendation: Lane 1, vetting the 6,224 ellipsoidal "compact companion" candidates.** The table is public but its Gaia paper is "Expected 2027". That leaves a real gap, it is fully plottable, and it fits a laptop.

---

## 1. What DR4 contains (focus tables)

### 1.1 Epoch astrometry (DataLink, per source)

| Item | Value | Source |
|---|---|---|
| Rows | 129,625,750,708 (62 TB) | https://www.cosmos.esa.int/web/gaia/dr4 |
| Sources with epoch astrometry | "all sources with astrometric solutions"; 1,855 M full 5/6-p solutions plus 865 M position-only | https://arxiv.org/abs/2612.03167 |
| Access | DataLink only, not a TAP table | https://arxiv.org/abs/2612.02808 |
| Working anonymous call (tested 2026-12-03) | `https://gea.esac.esa.int/data-server/data?RETRIEVAL_TYPE=EPOCH_ASTROMETRY&ID=<source_id>[,<id>...]&RELEASE=Gaia+DR4&FORMAT=csv&DATA_STRUCTURE=DATAMODEL_STANDARD` | my test |
| Gotcha | `DATA_STRUCTURE=INDIVIDUAL` now fails with "deprecated, use DATAMODEL_STANDARD". Several IDs in one call return a ZIP with one CSV per source. | my test |
| Measured speed | 1 source (Gaia BH3): 43 s, 77 transits, 158 KB. 3 sources: 95 s, about 220 KB each. Another single source: 51 s. | my test |
| Per-request cap | 5,000 sources per request, same for anonymous users. This is from an **old** FAQ; **UNVERIFIED for DR4**. | https://cosmos.esa.int/web/gaia-users/archive/faq-old |
| Format | One row per transit (field-of-view crossing). Per-CCD arrays (10 entries) for `obs_time_tcb`, `centroid_pos_al`, `centroid_pos_error_al`, `ccd_proc_flags`, plus per-transit `scan_pos_angle`, `parallax_factor_al`, `used_by_agis_al`, `g_mag`, 37 columns in total | my test |
| Recommended filter | Keep AF-CCD points with `ccd_proc_flags` of 0 or 8192; drop transits with fewer than 5 good centroids | https://arxiv.org/html/2612.02820 (Sect. 2.2.1) |
| Error caveat | AGIS uncertainties are underestimated, "can reach 10% for well behaved stars", worse for bright and high-RUWE stars | https://arxiv.org/html/2612.02792 (Sect. 4.5) |
| June 2026 preview | 12 sources released in June 2026 (zip dated 2026-06-26): 3 parallax-test stars, 3 magnitude-test stars, 3 QSOs, and 3 orbit systems (HD 114762, Gaia-4, Gaia BH3) | https://www.cosmos.esa.int/web/gaia/dr4-prerelease |
| Epoch photometry today | `RETRIEVAL_TYPE=EPOCH_PHOTOMETRY` returned HTTP 500 (Java `IllegalStateException`) twice, in CSV and VOTable | my test |

Disk math for our ~7 GB: raw CSV at about 200 KB per source means about 35,000 sources fill the disk.
Reduce each source to a compact Parquet array (time, AL position, error, scan angle, parallax factor) right after download.

### 1.2 Focus tables

| Table | Rows (TAP, 2026-12-03) | Key columns | What Gaia already published |
|---|---|---|---|
| `nss_two_body_orbit` | 5,901,111 | `solution_type`, `period`, `eccentricity`, Thiele-Innes `a/b/f/g_thiele_innes`, `significance`, `bic`, `flags`, `mass_function`, `semi_amplitude_primary`, eclipse params | Content page lists the same count (https://www.cosmos.esa.int/web/gaia/dr4). Processing paper "Astrometric binaries" is on SharePoint only, not on arXiv (https://www.cosmos.esa.int/web/gaia/dr4-papers) |
| ... by `solution_type` | Orbital 3,411,353; EclipsingBinary 1,182,252; OrbitalPoorlyConstrained 540,552; SB1 356,545; AstroSpectroSB1 253,233; OrbitalAlternative 132,616; SB2 6,699; others below 6,000 | | |
| `nss_acceleration_astro` | 3,365,947 (JerkColour 3,365,820; VIMA4 89; VIMA2 38) | `acceleration_ra/dec`, `derivative_acceleration_ra/dec`, `significance`, `ruwe`, `astrometric_excess_noise` | **Not used** in the BH search (section 2) |
| `nss_masses` | 4,323,300 | `m1`, `m2` with 16/84 percentiles, `fluxratio`, `combination_method`, `flag`, `exoplanet_candidate_hrd_proba`, `lowmass_candidate_hrd_proba` | Combination methods: ORBITAL_M1 3,548,430; SB1_M1 265,031; ASTROSPECTROSB1_M1 240,410; others. Meaning of `flag` letters (M, S, G, A, P): **UNVERIFIED**, need data model |
| `nss_multiple_orbits` | 16,681 | (not inspected) | Only DR4 solutions for unresolved triples (https://arxiv.org/abs/2612.02820) |
| `gaia_exoplanet_candidates` | 9,595 | `source_id`, `gaia_candidate_id`, `gaia_confirmed_id`, `known_system`, `origin`, `solution_type`, `comments` | Paper "The Exoplanet Candidate Catalogue" on SharePoint only (https://www.cosmos.esa.int/web/gaia/dr4-papers). ESA: about 8,200 astrometric, 1,007 transit, 40 RV candidates; about 550 "as good as confirmed"; about 2,300 high-confidence (https://www.cosmos.esa.int/web/gaia/dr4-exoplanets) |
| ... my breakdown | ID prefix: ASOI 8,225; TROI 1,309; RVOI 61. 14 rows have a `gaia_confirmed_id` (Gaia-1 to Gaia-14). **Gaia-3 is flagged `SPURIOUS`.** Comments: REJECTED 87, SB2 26, REVIEW 12, SPURIOUS 3 | | The TROI and RVOI counts differ from ESA's 1,007 and 40. TROI likely includes DR3 entries (`origin` contains "Gaia DR3"). Not reconciled. |
| `bh_two_body_orbit` | 126 (`confidence_level` 1: 26, 2: 29, 3: 71) | `gaia_black_hole_name`, `confidence_level`, `refute_reason`, full orbit, `m1`, `m2`, `mass_function_astro`, `notes` | 26 high-confidence BHs, 23 new; one with P = 1.88 d; masses mostly under 20 Msun except BH3 (about 31) and a new one (about 37) (https://arxiv.org/abs/2612.04279). In the TAP table, Gaia-BH15 has `m2` = 37.4 Msun at G = 12.9. |
| ... `refute_reason` | blank 55, bad bootstrap 41, inconsistent with RV 16, eclipsing 5, too large scan angle signal 3, no astrometric signal 3, others 1 each | | |
| `vari_planetary_transit` | 1,007 | `transit_reference_time`, `transit_period`, `transit_depth`, `transit_duration`, `num_in_transit` | 436 known-planet reference sources, 355 earlier candidates, 448 unmatched cut to 362 new. 155 show dimming in TESS; 52 have TESS periods within 0.1% of Gaia's (https://arxiv.org/abs/2612.03385) |
| ... magnitudes | G < 13: 516; G < 15: 1,004 (join to `gaia_source`) | | All are bright enough for TESS |
| `vari_compact_companion` | 6,224 | `period`, `t0_g/bp/rp`, `harmonic_model_params_g/bp/rp`, `mod_min_mass_ratio` (+ 1-sigma and 3-sigma lower bounds), `alpha` | **Paper "Search for binaries with compact companions through large-amplitude ellipsoidal modulation" is "Expected 2027"** (https://www.cosmos.esa.int/web/gaia/dr4-papers) |
| ... my breakdown | `mod_min_mass_ratio` > 1: 2,603. 3-sigma lower bound > 0.5: 1,834; > 1: 366. 3,705 also have an NSS orbit. 0 are in `bh_two_body_orbit`. 332 have G < 14. | | DR3 precedent: 6,306 candidates, 262 with mMMR > 1 at the one-sigma lower bound, not the median (corrected 2026-12-03, see docs/research/lane1-probe.md section 2) (https://ui.adsabs.harvard.edu/abs/2023A&A...674A..19G) |
| `gbms` | 89,374,188 (`clean` true: 21,328,437; `abridged` true: 37,956,263) | distances (geo and kinegeo), Galactic XYZ/UVW, `banyan_best_hyp`, orbit params, flags `clean`, `abridged`, `from_nss`, `scan_angle_spurious` | Paper: 13,082,495 sources within 500 pc; 426,179 high-confidence binaries; 240,818 high-confidence higher-order multiples; L4 to L6 luminosity-function dip still seen (https://arxiv.org/abs/2612.03434). **How 89.4 M rows map to 13.1 M is UNVERIFIED.** |
| `gbms_multiples` | 5,002,654 | `source_id1/2`, `group_id`, `multiplicity`, `r_ratio`, `binding_energy` | same paper |
| `nearest_stars_dynamics` | 1,077 | `model_type`, acceleration and jerk in RA/Dec/tangential with SNR, `hg_pma_*` (Hipparcos-to-DR4 proper-motion anomaly), `rv_astrom`, `persp_accel_*` | Stars within 10 pc. Proxima tangential velocity to about 33 cm/s. Photocentre motion consistent with a planet in 19 single stars, long-period hints in 5 more (https://arxiv.org/abs/2612.03619). Data on Zenodo doi:10.5281/zenodo.23489011 (same URL) |
| `sso_source` | 436,551 | `number_mp`, `denomination`, orbit state vector, `spin_period`, pole, `ba_ratio`, `taxonomic_class` | Content page lists the same count (https://www.cosmos.esa.int/web/gaia/dr4) |
| `sso_observation` | 60,542,356 (content page) | per-CCD `epoch`, `ra/dec`, `ra/dec_orbit_residual`, `al_orbit_residual`, `g_mag`, `phase_angle` | A per-object TAP query takes about 5 s (my test: 412 rows for (1776)) |
| `astrometric_satellite_detections` | 1,200 rows, 718 distinct asteroids | `wobble_period` (hours), `wobble_amplitude`, `p_value`, `wobble_snr` | **Paper "Dynamical and physical properties of small bodies from epoch astrometry" is "Expected 2027"** (https://www.cosmos.esa.int/web/gaia/dr4-papers). Note: `p_value` ranges 0 to 99.6 with mean 16.7, so it looks like a percentage. Many rows are weak. |
| Other SSO | `astrometric_satellite_phys_model` 719; `asteroid_family_proper_elements` 99,111; `sso_reflectance_spectrum` 436,551; `onboard_sso_af_detection` 9,845,552 | | Families and reflectance papers both "Expected 2027" (same URL) |

Other tables we may touch: `nss_orbital_alternative_validation_criteria_k1_a0` (135,489, has `gold_sample`, `strict_sample`, `p_dark`, `m2_dark`, `white_dwarf_candidate`), `_k1_a23` (13,483), `_k2_a0` (1,088); `vari_microlensing` 1,360; `rvs_two_body_orbit` 638,966; `nss_resolved_pair` 22,829,105; `resolved_pair_orbit` 480; `rv_combined_orbital_solutions` 163.

---

## 2. What the Gaia team did not do, or left to us

| Gap | Exact words / numbers | Source |
|---|---|---|
| BH search used only `solution_type=Orbital` (plus AstroSpectroSB1 and SB1 samples) | "We did not consider other types of NSS solutions, such as astrometric accelerations, spectroscopic trends, multiple orbits, or resolved pairs, which require an additional detailed analysis." | https://arxiv.org/html/2612.04279 (Sect. 2) |
| BH poorly constrained orbits skipped | For OrbitalPoorlyConstrained: "We did not pursue any further analysis of these sources." (540,552 such rows exist) | same, Sect. 2.1 |
| BH mass threshold | Unseen companion > 5 Msun and > 2x the luminous star. **Neutron stars and massive WDs (about 1.2 to 3 Msun) were not searched for systematically.** | https://arxiv.org/abs/2612.04279 |
| BH reanalysis invited | "We therefore encourage an independent reanalysis of the orbital solutions, together with follow-up ground-based observations." Also: "further candidates ... might then be found by analysing the archive epoch astrometry and RV data." | https://arxiv.org/html/2612.04279 (Sects. 1, 3) |
| BH long periods unknown | "nothing is known so far about dormant BH binaries with orbital periods longer than ~3000 d and BHs around M stars." | same, Sect. 6 |
| Exoplanet pipeline only within about 200 pc | Input: parallax + error > 5 mas, plus about 20,000 DR3 extras; 5,798,902 sources in total | https://arxiv.org/html/2612.02820 (Sect. 2.1) |
| Exoplanet filters lost real signals | "Inevitably, these filters also eliminated genuine orbital signals to an extent that has not been fully characterised." About 300 valid solutions were dropped by the frequency filter. | same, Sects. 4.3, 6.1 |
| Exoplanet selection function left to users | Users "should incorporate detection limits, for example from comprehensive injection-and-recovery studies." | same, Sect. 6.1 |
| Suggested extensions | Beyond 200 pc, periods under 1 day, adding pre-2014-11-29 data (which the pipeline dropped), bright G < 5.7 fix | same, Sects. 2.2, 6.2 |
| Scan-angle filter only short periods | Filter is "only designed to be effective for short-period orbits (P ≲ 600 d)" | same, Sect. 4.2 |
| Short-period orbits | For P < 10 d "the contamination with spurious orbits is much larger" | same, Sect. 5.1.1 |
| NSS parallax errors | NSS vs AGIS comparison: "the factor 4 underestimation is still present" | https://arxiv.org/html/2612.02792 (Sect. 4.2) |
| NSS input selection | Complete in magnitude to G = 16.5, distance-limited fainter | same |
| NSS goodness-of-fit bug | `goodness_of_fit` underestimated for AstroSpectroSB1/2 and EclipsingSpectroSB1/2 combined solutions | same, Sect. 10 |
| Bad correlations | A few thousand sources have correlation values outside [-1, 1] (OrbitalAlternative fields) | same, Sect. 10 |
| Spurious sources | 484 million `all_source_astrometry` sources flagged spurious. For `unreliable_astrometry`, false/absent "does not indicate the contrary" | same, Sects. 2.1, 4.1 |
| Variability tables | Use "independent quality filters". `vari_short_timescale` overlaps over 1.18 M eclipsing binaries. | same, Sect. 13 |
| Things marked "Expected 2027" | `cluster_members`, `cluster_means`, `epoch_photometry_time_delays` tables | https://www.cosmos.esa.int/web/gaia/dr4 |
| Papers "Expected 2027" (tables already out) | compact companions via ellipsoidal modulation; small bodies from epoch astrometry; asteroid families; SSO reflectance/taxonomy; eclipsing binary catalogue (both papers); SB2 orbits; close source pairs; photometric and BP/RP calibrations; Gaia-CRF4; continuous GW search in residuals | https://www.cosmos.esa.int/web/gaia/dr4-papers |
| Content page still changing | Description "under development", "changes can be expected", known-issues list promised but not posted | https://www.cosmos.esa.int/web/gaia/dr4 |
| ESA press release | Content page says it would be posted on release day. I could not find it. **UNVERIFIED** | https://www.cosmos.esa.int/web/gaia/dr4 |

---

## 3. Who is racing on what

### 3.1 Already posted (2026-12-01 to 12-02; community, non-DPAC)

| arXiv | Topic | Lane overlap |
|---|---|---|
| 2612.04307 Marín Pina+ | Cluster origin of the 26 DR4 BHs | BH population (Lane 5) |
| 2612.02630 Çetin | Conservative dark-companion mass limits from partial orbits; BHs at P of about 2,000 to 20,000 d; no candidates yet | Dark companions (Lane 2) |
| 2612.04329 De Smedt+ | New SPB pulsators from DR4 + TESS | none |
| 2612.03621 Akhmetov+ | GW background from DR4 astrometric systematics | none |

Source: https://arxiv.org/search/?query=%22Gaia+DR4%22&searchtype=all&order=-announced_date_first&size=50 (abs pages: https://arxiv.org/abs/2612.04307, https://arxiv.org/abs/2612.02630). Today's (Dec 3) postings were not yet indexed when I checked.

### 3.2 Pre-positioned programs (Nov 2026 preprints)

| Area | Evidence | Crowding |
|---|---|---|
| Astrometric exoplanet orbit fitting | `orbitize!` v4 (https://arxiv.org/abs/2611.31357), `harv` by Price-Whelan (https://arxiv.org/abs/2611.35085), `periapsis` (https://arxiv.org/abs/2611.34753), ExoPlanetLab (https://arxiv.org/abs/2611.13770), CLS-Gaia joint RV (https://arxiv.org/abs/2611.40217), "Epochalypse" simulated benchmark of 15,120,984 systems with injections (https://arxiv.org/abs/2611.06915), Gaia-4 joint fit (https://arxiv.org/abs/2611.41873) | **Very high.** Big teams with RV archives and tools ready on day 1. |
| Dormant BH / NS | Neutron star predictions for DR4 (https://arxiv.org/abs/2611.23372), WD-NS candidates and a WD-BH tool (https://arxiv.org/abs/2611.36976), BH formation predictions (https://arxiv.org/abs/2610.18601), DR3 precedent: 21 NS candidates (https://arxiv.org/abs/2405.00089) | High for BH, medium for NS-range lists |
| Brown dwarf desert | DPAC paper "Exploring the Brown Dwarf Desert..." plus three validation tables (https://www.cosmos.esa.int/web/gaia/dr4-papers) | High (DPAC owns it) |
| Wide binaries / MOND | Contested on DR3 (https://arxiv.org/abs/2602.24035, https://arxiv.org/abs/2603.11015). A pre-registered DR4 protocol is already public (https://arxiv.org/abs/2608.24556). | High, and politically loaded. Avoid. |
| Hypervelocity stars | Gaia-only searches limited by few RVs; current leads come from DESI (https://arxiv.org/abs/2601.19866). No DR4 HVS paper found. | Medium, but needs RVs we lack |
| Microlensing | DPAC paper with lens masses (https://arxiv.org/abs/2612.04044); astrometric microlensing simulations (https://arxiv.org/abs/2611.40017) | High |

---

## 4. Ranked lanes for us

Scoring: 1 (bad) to 5 (good). "Novelty" = how open the window is. Feasibility assumes TAP plus about 30 to 50 s per DataLink source.

| # | Lane | Novelty | Laptop | Rigor path | Venue | Visual | Total |
|---|---|---|---|---|---|---|---|
| 1 | Vet the ellipsoidal compact-companion candidates | 4 | 5 | 4 | 4 | 5 | **22** |
| 2 | Dark companions in what the BH paper skipped (NS mass range, poorly constrained, acceleration) | 3 | 4 | 4 | 4 | 5 | **20** |
| 3 | Gaia transit candidates to TESS to ExoFOP | 3 | 4 | 5 | 5 | 5 | **22, but more crowded; ranked 3rd** |
| 4 | Asteroid satellite (wobble) detections audit | 4 | 5 | 4 | 3 | 4 | **20** |
| 5 | Independent audit of the 126-row BH table | 2 | 5 | 4 | 3 | 5 | **19** |

Lane 3 ties Lane 1 on points. I rank it lower because the Gaia paper already ran TESS checks on these candidates and the TESS follow-up community is large and fast.

### Lane 1: Ellipsoidal compact-companion candidates (top pick)

- **Why open:** 6,224 candidates are public, but the Gaia paper is "Expected 2027" (https://www.cosmos.esa.int/web/gaia/dr4-papers). In DR3, follow-up found many such candidates were contact binaries, not compact objects (DR3 catalogue: https://ui.adsabs.harvard.edu/abs/2023A&A...674A..19G; the follow-up paper is cited in search results only, **UNVERIFIED**). DR4 has 2,603 with median mMMR > 1 vs 1,087 in DR3 (the 262 is DR3's one-sigma count; like for like DR4 has 1,595; see docs/research/lane1-probe.md). That jump is either a big new population or a lot of contamination. Both are publishable.
- **Our edge:** Thousands of light curves need human-style judgment: ellipsoidal vs contact vs eclipsing vs reflection. AI-assisted vetting sheets at scale fit this well.
- **Data:** All in TAP: harmonic model params, NSS overlap (3,705 rows), RVS orbits. TESS light curves from MAST, small files. Gaia epoch photometry is optional (currently HTTP 500).
- **Rigor:** Inject ellipsoidal, contact, and eclipsing models at real Gaia and TESS cadence. Measure classifier confusion. Report false-alarm rates per class.
- **Venue:** RNAAS (under 1,500 words, one figure, not peer reviewed, out in days: https://journals.aas.org/research-notes/), then a full paper. Contact/eclipsing reclassifications can go to AAVSO VSX (https://vsx.aavso.org; submission rules **UNVERIFIED**).
- **First experiment:** Pull the 366 rows with 3-sigma mMMR lower bound > 1. Join `nss_two_body_orbit` and `gaia_source`. Plot (a) mMMR vs period, (b) a CMD, (c) for the 20 brightest, the Gaia harmonic model next to the TESS phase fold at the Gaia period. Count how many show unequal minima or eclipses. That one grid of plots tells us whether the lane is real.

### Lane 2: Dark companions the BH paper skipped

- **Why open:** The BH team searched only `Orbital` solutions with companions over 5 Msun. They did not use 3.37 M acceleration solutions, 540,552 poorly constrained orbits, or 16,681 multiple orbits (https://arxiv.org/html/2612.04279). In `nss_masses` I count 6,085 rows with `m2_lower` > 1.2, `m1` < `m2_lower`, `m2` < 5, and 765 of those use ORBITAL_M1. That is the NS / massive WD window.
- **Crowding:** El-Badry's group did this for DR3 (https://arxiv.org/abs/2405.00089). Nelemans (https://arxiv.org/abs/2611.36976) and Çetin (https://arxiv.org/abs/2612.02630) are tooled up. Expect a fast race.
- **Rigor:** Refit epoch astrometry. Bootstrap. Fit shuffled-time nulls. Inject fake orbits into real single-star epoch data.
- **Venue:** RNAAS candidate list. Confirmation needs RVs we cannot take.
- **First experiment:** Take the 765 ORBITAL_M1 rows. Plot `m2` vs period and the CMD, colored by `flag`. Download epoch astrometry for the top 30 (about 25 minutes) and overplot catalogue orbit on data.
- **Caveat:** `nss_masses.m2` assumptions (dark vs luminous companion) and `flag` codes are **UNVERIFIED** until we read the data model.

### Lane 3: Gaia transit candidates to TESS to ExoFOP

- **Why:** 1,007 candidates; 1,004 of them have G < 15. 362 are new and only 155 of them showed TESS dimming in the Gaia paper (https://arxiv.org/abs/2612.03385). Sparse Gaia sampling often leaves the period ambiguous, which TESS can break.
- **Venue:** ExoFOP community TOI (CTOI), reviewed by the TESS TOI team for a TOI number (https://tess.mit.edu/followup/exofop-tess). CTOI submitters are invited onto the first paper (https://tess.mit.edu/wp-content/uploads/TFOPWG_PublicationPolicyv17.pdf).
- **Rigor:** Standard: injection into TESS FFIs, odd/even depth, secondary eclipse, centroid offsets.
- **First experiment:** For the new candidates, fold TESS light curves at the Gaia period and its aliases. Make one vetting sheet per star. Which 362 are new needs the paper's table (**UNVERIFIED** until we fetch it).

### Lane 4: Asteroid satellite wobble detections

- **Why open:** 1,200 detections on 718 asteroids are public, and the paper is "Expected 2027" (https://www.cosmos.esa.int/web/gaia/dr4-papers). `p_value` averages 16.7 (likely percent), so many detections are weak and need vetting.
- **Laptop fit:** Best of all lanes. `sso_observation` residuals come straight from TAP in about 5 s per asteroid. No DataLink needed.
- **Rigor:** Periodogram of `al_orbit_residual`. Nulls from time-scrambled residuals and from size-matched asteroids with no detection. Injection of synthetic wobbles.
- **Venue:** RNAAS. Binary-asteroid discovery reporting route (CBET or MPC) is **UNVERIFIED**.
- **First experiment:** Top 50 by `wobble_snr`. Plot residuals vs time and the periodogram, mark Gaia's `wobble_period`. Check which are already known binaries.

### Lane 5: Audit the 126-row BH table

- **Why:** The Gaia team asked for "an independent reanalysis" (https://arxiv.org/html/2612.04279). Only 126 sources, so epoch astrometry for all of them is about 1 to 2 hours of downloads. 41 rows were refuted for "bad bootstrap" and 29 sit at "uncertain".
- **Crowding:** Everyone will look at these. Value is in a careful public audit and any rescued "uncertain" system.
- **First experiment:** Download all 126. Refit with an open sampler. Reproduce each `refute_reason`. Plot sky-plane orbits with data for all 26 solid BHs on one page.

### Do not enter (for now)

- **Blind astrometric planet search:** most crowded area (section 3.2), and it needs millions of downloads.
- **Wide binaries / MOND:** contested, with a pre-registered protocol already out.
- **Hypervelocity stars:** needs RVs.

---

## 5. Open items to verify next

1. DR4 data model PDF: meaning of `nss_masses.flag`, how `m2` is derived, `gbms` row count (89.4 M) vs paper (13.1 M).
2. Whether parallel DataLink requests are allowed or throttled, and the DR4 per-request cap.
3. When epoch photometry DataLink recovers.
4. The list of 362 new TROI candidates (paper tables).
5. Recheck arXiv on Dec 4 for Dec 3 postings.

## Appendix: queries used (all on 2026-12-03)

```sql
SELECT COUNT(*) FROM gaiadr4.<table>
SELECT solution_type, COUNT(*) FROM gaiadr4.nss_two_body_orbit GROUP BY solution_type
SELECT origin, COUNT(*) FROM gaiadr4.gaia_exoplanet_candidates GROUP BY origin
SELECT confidence_level, COUNT(*) FROM gaiadr4.bh_two_body_orbit GROUP BY confidence_level
SELECT refute_reason, COUNT(*) FROM gaiadr4.bh_two_body_orbit GROUP BY refute_reason
SELECT COUNT(*) FROM gaiadr4.vari_compact_companion WHERE mod_min_mass_ratio_three_sigma > 1
SELECT COUNT(DISTINCT c.source_id) FROM gaiadr4.vari_compact_companion AS c
  JOIN gaiadr4.nss_two_body_orbit AS n ON c.source_id = n.source_id
SELECT COUNT(*) FROM gaiadr4.nss_masses
  WHERE m2_lower > 1.2 AND m1 < m2_lower AND m2 < 5 AND combination_method = 'ORBITAL_M1'
SELECT MIN(p_value), MAX(p_value), AVG(p_value) FROM gaiadr4.astrometric_satellite_detections
```

Note: this TAP service rejects `CASE WHEN` and `SUBSTRING`. Use separate `WHERE` counts and `LIKE`.
