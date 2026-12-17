"""Lane 1 probe, step 2: counts and catalog-level contamination checks.

Reads data/lane1/cc_full.parquet (from lane1_fetch.py). Prints every number quoted in
docs/research/lane1-probe.md sections 1 and 2, and writes data/lane1/strong.csv.

Run: PYTHONPATH=. uv run python scripts/lane1_counts.py
"""
from __future__ import annotations

from pathlib import Path

from parallax.gaia import query

import numpy as np
import pandas as pd

D = Path(__file__).resolve().parents[1] / "data" / "lane1"


def a2_ceiling(q: float, f: float = 0.95, alpha: float = 1.3, C: float = 1.5) -> float:
    """Gomel et al. 2021a eq. 1 as written in DR4 doc 15.8.3, sin i = 1, Lbar/L0 = 1.

    E is Eggleton's (1983) Roche-lobe radius of the PRIMARY, whose mass ratio argument is
    M1/M2 = 1/q. C(q, f) is taken as about 1.5 near f = 0.95 per the doc text.
    """
    x = (1.0 / q) ** (1 / 3)
    E = 0.49 * x**2 / (0.6 * x**2 + np.log(1 + x))
    return alpha * f**3 * E**3 * q * C


def main() -> None:
    df = pd.read_parquet(D / "cc_full.parquet")
    n = len(df)
    q, q1, q3 = df.mod_min_mass_ratio, df.mod_min_mass_ratio_one_sigma, df.mod_min_mass_ratio_three_sigma
    print(f"rows: {n}")
    print(f"mMMR > 1: {(q > 1).sum()}  mMMR > 0.5: {(q > 0.5).sum()}")
    print(f"1-sigma lower bound > 1: {(q1 > 1).sum()}")
    print(f"3-sigma lower bound > 0.5: {(q3 > 0.5).sum()}  > 1: {(q3 > 1).sum()}")
    print("alpha values:", df.alpha.round(3).value_counts().head(8).to_dict())
    print(f"alpha != 1.3 (no solution at alpha 1.3): {(~np.isclose(df.alpha, 1.3)).sum()}")
    print(f"mMMR == 100 (capped): {np.isclose(q, 100).sum()}")
    print(f"has NSS orbit: {df.nss_types.notna().sum()}")
    print("NSS solution types (all):", df.nss_types.value_counts().head(10).to_dict())
    print(f"in vari_eclipsing_binary: {df.in_vari_eb.sum()}")
    print("vari_eclipsing_binary model_type (all):", df.eb_model_type.value_counts().to_dict())
    eb = df[df.nss_types.fillna("").str.contains("EclipsingBinary")]
    print(f"NSS EclipsingBinary fits: {len(eb)}; g_luminosity_ratio quantiles:",
          eb.g_luminosity_ratio.quantile([.1, .5, .9]).round(3).to_dict())
    print("classifier best class (all):", df.classifier_best_class_name.value_counts().head(8).to_dict())
    print(f"G < 14: {(df.phot_g_mean_mag < 14).sum()}  G < 13: {(df.phot_g_mean_mag < 13).sum()}")

    print("\nA2 ceiling check (Gaia assumptions): A2(q=1) = %.3f, A2(q=100) = %.3f" % (a2_ceiling(1), a2_ceiling(100)))

    s = df[q3 > 1].copy()
    print(f"\n== strong subset (3-sigma lower bound > 1): {len(s)}")
    print(f"P quantiles (d): {s.period.quantile([0, .1, .25, .5, .75, .9, 1]).round(3).to_dict()}")
    print(f"P < 0.5 d: {(s.period < 0.5).sum()}  P < 1 d: {(s.period < 1).sum()}  P > 2 d: {(s.period > 2).sum()}")
    print(f"G-band A2 quantiles (mag): {s.A2_g.quantile([.1, .5, .9]).round(3).to_dict()}")
    print(f"A2_g > 0.18 mag (above q=100 ceiling): {(s.A2_g > a2_ceiling(100)).sum()}")
    print(f"A1/A2 median {np.nanmedian(s.A1_g / s.A2_g):.3f}; A3/A2 median {np.nanmedian(s.A3_g / s.A2_g):.3f}")
    print(f"has NSS orbit: {s.nss_types.notna().sum()}")
    print("NSS types:", s.nss_types.value_counts().to_dict())
    print(f"in vari_eclipsing_binary: {s.in_vari_eb.sum()}")
    print("vari_eclipsing_binary model_type:", s.eb_model_type.value_counts().to_dict())
    seb = s[s.nss_types.fillna("").str.contains("EclipsingBinary")]
    print("NSS EB fits in strong subset:", len(seb), "g_luminosity_ratio q10/50/90:",
          seb.g_luminosity_ratio.quantile([.1, .5, .9]).round(3).to_dict(),
          "incl q10/50/90:", seb.nss_incl.quantile([.1, .5, .9]).round(1).to_dict(),
          "mass_ratio q10/50/90:", seb.nss_mass_ratio.quantile([.1, .5, .9]).round(2).to_dict())
    print(f"  of those, g_luminosity_ratio > 0.1 (luminous secondary): {(seb.g_luminosity_ratio > 0.1).sum()}")
    print(f"has DR3 match: {s.dr3_source_id.notna().sum()}; same id as DR3: {(s.dr3_source_id == s.source_id).sum()}")
    print("classifier best class:", s.classifier_best_class_name.value_counts().to_dict())
    print(f"G < 13: {(s.phot_g_mean_mag < 13).sum()}  G < 14: {(s.phot_g_mean_mag < 14).sum()}")
    print(f"ruwe > 1.4: {(s.ruwe > 1.4).sum()}")
    print(f"abs G < 4 (above Kraft break): {(s.abs_g < 4).sum()}  >= 4: {(s.abs_g >= 4).sum()}")

    rest = df[q3 <= 1]
    print("\n== comparison: rest of table")
    print(f"median P strong {s.period.median():.3f} d vs rest {rest.period.median():.3f} d")
    print(f"in vari_eb: strong {s.in_vari_eb.mean():.1%} vs rest {rest.in_vari_eb.mean():.1%}")
    print(f"NSS EclipsingBinary: strong {s.nss_types.fillna('').str.contains('Eclipsing').mean():.1%} "
          f"vs rest {rest.nss_types.fillna('').str.contains('Eclipsing').mean():.1%}")
    d3 = query("SELECT source_id, mod_min_mass_ratio, mod_min_mass_ratio_one_sigma, mod_min_mass_ratio_three_sigma "
              "FROM gaiadr3.vari_compact_companion")
    d3.columns = [c.lower() for c in d3.columns]
    print(f"\nDR3 vari_compact_companion rows: {len(d3)}; mMMR > 1: {(d3.mod_min_mass_ratio > 1).sum()}; "
          f"1-sigma lb > 1: {(d3.mod_min_mass_ratio_one_sigma > 1).sum()}; 3-sigma lb > 0.5: "
          f"{(d3.mod_min_mass_ratio_three_sigma > 0.5).sum()}; 3-sigma lb > 1: {(d3.mod_min_mass_ratio_three_sigma > 1).sum()}")
    in3 = df.dr3_source_id.isin(d3.source_id)
    print(f"DR4 candidates whose DR3 match was a DR3 candidate: all {in3.sum()} of {n}; strong {in3[q3 > 1].sum()} of {(q3 > 1).sum()}")
    lw = np.where(df.l > 180, df.l - 360, df.l)
    bulge = (np.abs(lw) < 20) & (np.abs(df.b) < 10)
    print(f"toward the bulge (|l|<20, |b|<10): strong {bulge[q3 > 1].mean():.1%} vs rest {bulge[q3 <= 1].mean():.1%}")
    s.sort_values("phot_g_mean_mag").to_csv(D / "strong.csv", index=False)


if __name__ == "__main__":
    main()
