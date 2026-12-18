# Figure captions

One line per figure: what to notice. Every figure is made by a script in `scripts/`.

- `example_sky_track.png` (scripts/example_source.py): TZ Ari moves 2 arcsec a year and loops 224 mas each year from parallax, yet once both are removed, a 0.5 mas ellipse from its planet is left. Each blue tick is one Gaia pass, and it only measures position along its own scan direction.
- `example_al_residuals.png` (scripts/example_source.py): Fit TZ Ari as a lone star and the leftovers follow the orbit model point by point (A). Fold them on 764 days and the orbit appears (B). Add the orbit and what remains is plain noise (C).
- `example_periodogram.png` (scripts/example_source.py): The tallest peak sits on Gaia's published period. The thicket of short-period spikes shows why a blind search must compare likelihoods, not just pick the first peak.
- `agis5p_reproduction.png` (scripts/validate_agis5p.py): Our single-star fit gives the same parallax and proper motion as Gaia's own catalogue to a small fraction of the error bar, so the model and its sign conventions are right.
- `gate_pulls.png` (scripts/gate_reproduce_nss.py): Fitting 21 Gaia orbits blind, our answers land within about a third of Gaia's error bar of theirs. The one a₀ outlier is a weak orbit where the eccentricity is unconstrained.
- `gate_ours_vs_gaia.png` (scripts/gate_reproduce_nss.py): Period and orbit size from our blind fit fall on the line of perfect agreement with Gaia from 61 to 1388 days and 0.07 to 1.9 mas.
- `injection_null_threshold.png` (scripts/injection_recovery.py): Shuffled-noise copies with no orbit almost never pass the dashed bar, and injected orbits pass it easily. But 3 of the 40 real stars (black ticks on the right) pass it too, all with multi-year periods, so real noise is not as tame as the shuffled copies.
- `injection_efficiency.png` (scripts/injection_recovery.py): Below the orange 50% line our search misses most orbits. Above it (an orbit about 1.3 to 1.6 times the per-pass noise), it finds them and gets the period right. Notice that the period is lost for orbits longer than the 4.8-year data span.

## Lane 1 probe

- `lane1/a_mmr_vs_period.png` (scripts/lane1_figures.py): the 366 strong candidates (red) pile up just above q = 3 at periods of 0.3 to 1.5 days, exactly where ordinary contact binaries live; ringed points are the 20 checked with TESS.
- `lane1/b_cmd.png` (scripts/lane1_figures.py): the strong candidates are mostly bright-ish F/G stars above the Kraft break (M_G < 4) and slightly evolved, the region DR4 newly opened up (DR3 kept to the main sequence).
- `lane1/c_tess_folds.png` (scripts/lane1_classify.py): look for flat-bottomed minima (total eclipses, so the companion shines and is large, not compact); every SPOC 2-min star has V-shaped or flat minima, while the sinusoid-like ones can still be low-inclination contact binaries.
- `lane1/c2_tess_folds_2P.png` (scripts/lane1_classify.py): folding at twice the period, consecutive orbits match, so the Gaia period really is the orbit (two minima per cycle), not half of it.

## Lane 4 probe

- `lane4/distributions.png` (scripts/lane4_catalog.py): Most DR4 asteroid wobbles are faint. The median SNR is 1.3, and 481 of 1,200 windows sit right of the orange line, meaning pure noise makes a wobble that strong at least 5% of the time.
- `lane4/known_vs_gaia_period.png` (scripts/lane4_catalog.py): For asteroids already known to have a moon, Gaia's wobble period lands on the true orbital period (gray band) for only 5 of 13.
- `lane4/outcomes.png` (scripts/lane4_periodogram.py): From the public per-transit residuals we find Gaia's signal again in 11 of the top 30 windows. Notice that 2 of 10 asteroids with no detection also look "significant", so our noise test is too lenient.
- `lane4/periodograms_top.png` (scripts/lane4_figures.py): The orange line is Gaia's period. Where it sits on the tallest blue peak, we see the same signal. Many top peaks sit at the far right, where the period is longer than the data span.
- `lane4/periodograms_known_control.png` (scripts/lane4_figures.py): Top two rows are known binaries. Our peak usually sits on Gaia's period (orange), but often not on the real orbit (aqua). The bottom rows are asteroids with no detection, and (930) shows the same long-period shape as the top detections.
- `lane4/worked_example.png` (scripts/lane4_figures.py): What a real wobble looks like: (31450) Stevepreston, a known binary, rises and falls 1.5 times in 84 hours, and folding on Gaia's 56.6 h period gives a clean wave close to its known 53.5 h orbit.
- `lane4/worked_example_top_snr.png` (scripts/lane4_figures.py): The highest-SNR "wobble" in DR4 is two clumps of points with a big wave drawn through the empty gap between them. Nothing in the data shows the dip, so this is not evidence of a moon.
