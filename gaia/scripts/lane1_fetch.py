"""Lane 1 probe, step 1: pull every gaiadr4.vari_compact_companion row plus context.

Writes data/lane1/cc_full.parquet (one row per candidate, 6,224 expected) with:
  * all vari_compact_companion columns, harmonic arrays expanded into named columns
  * gaia_source: ra, dec, G, BP-RP, parallax, ruwe, ...
  * nss_two_body_orbit: solution_type, period, eccentricity, mass_function, eclipse fit
    params (one row per source; if a source had several NSS rows we keep all types
    joined by '+' in nss_types and the first row's numbers)
  * vari_eclipsing_binary: whether the Gaia EB pipeline also fit this source
  * vari_classifier_result: best class + prob_ell, prob_ew, prob_ea_eb
  * dr3_neighbourhood: best DR3 match (for SIMBAD/VSX lookups)
  * rvs_two_body_orbit / vari_rad_vel_statistics: RV amplitude info if any

Docs (fetched 2026-12-03):
  https://gea.esac.esa.int/archive/documentation/GDR4/Gaia_archive/chap_datamodel/sec_dm_variability/ssec_dm_vari_compact_companion.html
  https://gea.esac.esa.int/archive/documentation/GDR4/Data_analysis/chap_cu7var/sec_cu7var_cc/ssec_cu7var_cc_processing.html

Run: PYTHONPATH=. uv run python scripts/lane1_fetch.py
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from parallax.gaia import query

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "data" / "lane1"
OUT.mkdir(parents=True, exist_ok=True)

# Harmonic array order per the DR4 data model: [a1c, a2c, a3c, a1s, a2s, a3s]
HNAMES = ["a1c", "a2c", "a3c", "a1s", "a2s", "a3s"]


def expand(df: pd.DataFrame) -> pd.DataFrame:
    for band in ["g", "bp", "rp"]:
        for kind, col in [("", f"harmonic_model_params_{band}"), ("_err", f"harmonic_model_params_{band}_error")]:
            arr = np.vstack([np.asarray(v, dtype=float) if v is not None and len(v) == 6 else np.full(6, np.nan) for v in df[col]])
            for i, h in enumerate(HNAMES):
                df[f"{h}_{band}{kind}"] = arr[:, i]
        for k in (1, 2, 3):
            df[f"A{k}_{band}"] = np.hypot(df[f"a{k}c_{band}"], df[f"a{k}s_{band}"])
    return df.drop(columns=[c for c in df.columns if c.startswith("harmonic_model_params_")])


def by_ids(select: str, table: str, ids, chunk: int = 800) -> pd.DataFrame:
    """SELECT ... FROM table WHERE source_id IN (...) in chunks.

    Joins against the big variability tables time out (HTTP 408) on the sync TAP endpoint,
    so we send the 6,224 ids in small IN-lists instead (8 sequential queries per table).
    """
    ids = sorted(int(i) for i in ids)
    parts = []
    for i in range(0, len(ids), chunk):
        lst = ",".join(str(x) for x in ids[i : i + chunk])
        parts.append(query(f"SELECT {select} FROM gaiadr4.{table} AS t WHERE t.source_id IN ({lst})"))
    df = pd.concat(parts, ignore_index=True)
    df.columns = [c.lower() for c in df.columns]
    return df


def main() -> None:
    cc = query("SELECT * FROM gaiadr4.vari_compact_companion")
    cc.columns = [c.lower() for c in cc.columns]
    print("vari_compact_companion rows:", len(cc))
    cc = expand(cc)

    gs = query(
        """SELECT g.source_id, g.ra, g.dec, g.l, g.b, g.phot_g_mean_mag, g.bp_rp, g.parallax,
        g.parallax_error, g.parallax_over_error, g.ruwe, g.radial_velocity, g.phot_variable_flag,
        g.ipd_frac_multi_peak
        FROM gaiadr4.gaia_source AS g JOIN gaiadr4.vari_compact_companion AS c USING (source_id)"""
    )
    gs.columns = [c.lower() for c in gs.columns]

    nss = query(
        """SELECT o.source_id, o.solution_type, o.period AS nss_period, o.eccentricity AS nss_ecc,
        o.mass_function, o.semi_amplitude_primary, o.significance AS nss_significance,
        o.inclination AS nss_incl, o.fill_factor_primary, o.fill_factor_secondary,
        o.mass_ratio AS nss_mass_ratio, o.temperature_ratio, o.g_luminosity_ratio,
        o.eclipse_duration_primary, o.eclipse_duration_secondary, o.flags AS nss_flags
        FROM gaiadr4.nss_two_body_orbit AS o JOIN gaiadr4.vari_compact_companion AS c USING (source_id)"""
    )
    nss.columns = [c.lower() for c in nss.columns]
    print("nss_two_body_orbit rows matched:", len(nss), "distinct sources:", nss.source_id.nunique())
    nss_types = nss.groupby("source_id").solution_type.agg(lambda s: "+".join(sorted(map(str, s)))).rename("nss_types")
    nss1 = nss.drop_duplicates("source_id").drop(columns="solution_type")

    eb = by_ids("""t.source_id, t.model_type AS eb_model_type, t.global_ranking AS eb_global_ranking,
        t.frequency AS eb_frequency, t.derived_primary_ecl_depth AS eb_prim_depth,
        t.derived_secondary_ecl_depth AS eb_sec_depth, t.geom_model_cosine_half_period_amplitude AS eb_ellip_amp""", "vari_eclipsing_binary", cc.source_id)
    print("vari_eclipsing_binary rows matched:", len(eb))

    cl = by_ids("""t.source_id, t.classifier_name, t.classifier_best_class_name, t.classifier_best_class_prob,
        t.prob_ell, t.prob_ew, t.prob_ea_eb, t.prob_ecl""", "vari_classifier_result", cc.source_id)
    print("vari_classifier_result rows matched:", len(cl), "classifiers:", cl.classifier_name.value_counts().to_dict())
    # keep one row per source: the 'Ovr' classifier, which covers all 6,224 sources
    cl = cl[cl.classifier_name == "Ovr"].drop_duplicates("source_id")

    x3 = by_ids("""t.source_id, t.dr3_source_id, t.angular_distance AS dr3_sep_mas, t.magnitude_difference AS dr3_dmag,
        t.probable_match """, "dr3_neighbourhood", cc.source_id)
    x3 = x3.sort_values(["source_id", "dr3_sep_mas"]).drop_duplicates("source_id")
    # nullable int: a float column would round 19-digit ids (broke SIMBAD lookups once)
    x3["dr3_source_id"] = x3.dr3_source_id.astype("Int64")

    rvs = by_ids("""t.source_id, t.num_selected_rv, t.range_rv, t.std_dev_rv""", "vari_rad_vel_statistics", cc.source_id)
    print("vari_rad_vel_statistics rows matched:", len(rvs))

    df = (
        cc.merge(gs, on="source_id", how="left")
        .merge(nss1, on="source_id", how="left")
        .merge(nss_types, on="source_id", how="left")
        .merge(eb, on="source_id", how="left")
        .merge(cl, on="source_id", how="left")
        .merge(x3, on="source_id", how="left")
        .merge(rvs, on="source_id", how="left")
    )
    df["in_vari_eb"] = df.eb_model_type.notna()
    df["abs_g"] = df.phot_g_mean_mag + 5 * np.log10(df.parallax / 100.0)
    assert df.source_id.is_unique
    df.to_parquet(OUT / "cc_full.parquet")
    print("wrote", OUT / "cc_full.parquet", df.shape)


if __name__ == "__main__":
    main()
