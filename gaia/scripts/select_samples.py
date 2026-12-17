"""Pick the two source samples used by the gate and the injection-recovery test.

Deterministic (no random draws): re-running gives the same lists. Writes
results/gate_sample.csv and results/null_sample.csv.

Gate sample (~20): DR4 nss_two_body_orbit solution_type='Orbital', 50-1500 d.
  * TZ Ari and GJ 876 (known RV planets, requested by the lead)
  * every 'KnownOrbit' exoplanet candidate in range, plus the most significant
    'ExoProba' candidate (gaiadr4.gaia_exoplanet_candidates)
  * one source per (period bin x a0 bin) cell from a 1-in-20011 source_id slice of all
    Orbital solutions, lowest source_id in each cell

Null sample (~40): single-star-looking sources: AGIS 5-parameter astrometry
(astrometry_origin='all_source_astrometry', astrometric_params=95), ruwe < 1.1, no row in
nss_two_body_orbit, 10 per G-magnitude bin, from four separate sky patches.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from parallax.gaia import query

OUT = Path(__file__).resolve().parents[1] / "results"
OUT.mkdir(exist_ok=True)

NSS_COLS = """o.source_id, o.solution_type, o.period, o.period_error, o.eccentricity,
o.eccentricity_error, o.t_periastron, o.t_periastron_error, o.semi_major_axis,
o.semi_major_axis_error, o.parallax, o.parallax_error, o.pmra, o.pmdec, o.ra, o.dec,
o.astrometric_jitter, o.tuwe, o.significance, o.astrometric_n_good_obs_al,
o.rv_used_in_astrometry, o.inclination, o.arg_periastron, o.pos_ascending_node"""

TZ_ARI, GJ876 = 76868614540049408, 2603090003484152064


def gate_sample() -> pd.DataFrame:
    named = query(
        f"SELECT {NSS_COLS} FROM gaiadr4.nss_two_body_orbit AS o "
        f"WHERE o.solution_type='Orbital' AND o.source_id IN ({TZ_ARI}, {GJ876})"
    )
    named["group"] = "lead_named"
    named["label"] = named.SOURCE_ID.map({TZ_ARI: "TZ Ari", GJ876: "GJ 876"})

    exo = query(
        f"SELECT {NSS_COLS}, e.origin, e.known_system FROM gaiadr4.nss_two_body_orbit AS o "
        "JOIN gaiadr4.gaia_exoplanet_candidates AS e USING (source_id) "
        "WHERE o.solution_type='Orbital' AND o.period BETWEEN 50 AND 1500"
    )
    known = exo[exo.origin.str.contains("KnownOrbit")].sort_values("SOURCE_ID")
    best = exo[exo.origin == "ExoProba"].sort_values("significance", ascending=False).head(1)
    exo_pick = pd.concat([known, best])
    exo_pick["group"] = "exoplanet_candidates"
    exo_pick["label"] = exo_pick.known_system.fillna("").replace("", np.nan).fillna(exo_pick.origin)

    pool = query(
        f"SELECT {NSS_COLS} FROM gaiadr4.nss_two_body_orbit AS o "
        "WHERE o.solution_type='Orbital' AND o.period BETWEEN 50 AND 1500 "
        "AND MOD(o.source_id, 20011)=7"
    )
    pbins = [50, 200, 500, 1000, 1500.01]
    abins = [0, 0.3, 0.6, np.inf]
    pool["pb"] = np.digitize(pool.period, pbins)
    pool["ab"] = np.digitize(pool.semi_major_axis, abins)
    cells = pool.sort_values("SOURCE_ID").groupby(["pb", "ab"]).head(1)
    cells = cells.drop(columns=["pb", "ab"])
    cells["group"] = "random_slice"
    cells["label"] = "slice"

    g = pd.concat([named, exo_pick, cells], ignore_index=True)
    g = g.drop_duplicates("SOURCE_ID").rename(columns={"SOURCE_ID": "source_id"})
    keep = ["source_id", "group", "label"] + [c for c in g.columns if c not in ("source_id", "group", "label", "origin", "known_system")]
    return g[keep].reset_index(drop=True)


def null_sample() -> pd.DataFrame:
    # Four sky patches (200 level-12 HEALPix pixels each), chosen far apart.
    starts = [4253662767320507520, 1636148068921376768, 3000000000000000000, 5600000000000000000]
    rows = []
    for s in starts:
        a = s // 2**35 * 2**35
        d = query(
            "SELECT g.source_id, g.ra, g.dec, g.phot_g_mean_mag, g.ruwe, g.parallax, g.pmra, g.pmdec "
            "FROM gaiadr4.gaia_source AS g "
            f"WHERE g.source_id BETWEEN {a} AND {a + 200 * 2**35} "
            "AND g.astrometry_origin='all_source_astrometry' AND g.astrometric_params=95 "
            "AND g.ruwe < 1.1 AND g.phot_g_mean_mag < 18.5 "
            "AND NOT EXISTS (SELECT 1 FROM gaiadr4.nss_two_body_orbit AS o WHERE o.source_id=g.source_id)"
        )
        d = d.rename(columns={"SOURCE_ID": "source_id"})
        d["gbin"] = np.digitize(d.phot_g_mean_mag, [11, 13, 15, 17, 18.5])
        d = d[d.gbin.between(1, 4)]
        # Lowest source_ids per G bin: deterministic, 10 per bin spread over patches.
        rows.append(d.sort_values("source_id").groupby("gbin").head(3))
    n = pd.concat(rows, ignore_index=True).sort_values(["gbin", "source_id"])
    n = n.groupby("gbin").head(10).reset_index(drop=True)
    return n


if __name__ == "__main__":
    g = gate_sample()
    g.to_csv(OUT / "gate_sample.csv", index=False)
    print(g[["source_id", "group", "label", "period", "eccentricity", "semi_major_axis", "parallax", "significance"]].to_string())
    n = null_sample()
    n.to_csv(OUT / "null_sample.csv", index=False)
    print(n.groupby("gbin").size(), len(n))
