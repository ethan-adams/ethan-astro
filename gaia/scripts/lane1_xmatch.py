"""Lane 1 probe, step 5: known classifications from VSX and SIMBAD.

* VSX (VizieR B/vsx/vsx): one multi-position VizieR request for the whole strong subset
  (366 stars), 3 arcsec radius around the DR4 position.
* SIMBAD via Sesame, "Gaia DR3 <id>" for every TESS-probed star (about 20 requests,
  1 s apart). Records object type and other names.

CDS (unistra) endpoints answer "Page unavailable" today (2026-12-03), so both go to the
CfA VizieR mirror: https://vizier.cfa.harvard.edu .

Writes data/lane1/vsx_strong.csv and data/lane1/simbad_probed.csv.

Run: PYTHONPATH=. uv run python scripts/lane1_xmatch.py
"""
from __future__ import annotations

import re
import time
from pathlib import Path

import astropy.units as u
import numpy as np
import pandas as pd
import requests
from astropy.coordinates import SkyCoord
from astroquery.vizier import Vizier

D = Path(__file__).resolve().parents[1] / "data" / "lane1"
MIRROR = "vizier.cfa.harvard.edu"
SESAME = f"https://{MIRROR}/viz-bin/nph-sesame/-oxpI/S?"


def vsx(strong: pd.DataFrame) -> pd.DataFrame:
    v = Vizier(columns=["Name", "Type", "Period", "max", "min", "_r"], row_limit=-1)
    v.VIZIER_SERVER = MIRROR
    c = SkyCoord(strong.ra.values * u.deg, strong.dec.values * u.deg)
    res = v.query_region(c, radius=3 * u.arcsec, catalog="B/vsx/vsx")
    if not res:
        return pd.DataFrame()
    t = res[0].to_pandas()
    t["source_id"] = strong.source_id.values[t["_q"].values - 1]
    t = t.sort_values("_r").drop_duplicates("source_id")
    return t


def sesame(dr3_id: int) -> dict:
    r = requests.get(SESAME + f"Gaia%20DR3%20{dr3_id}", timeout=60)
    x = r.text
    otype = re.findall(r"<otype>(.*?)</otype>", x)
    aliases = re.findall(r"<alias>(.*?)</alias>", x)
    return dict(simbad_otype=otype[0] if otype else "", simbad_found=bool(otype),
                aliases="; ".join(a for a in aliases if not a.startswith("Gaia DR")))


def main() -> None:
    df = pd.read_parquet(D / "cc_full.parquet")
    strong = df[df.mod_min_mass_ratio_three_sigma > 1].reset_index(drop=True)
    t = vsx(strong)
    t.to_csv(D / "vsx_strong.csv", index=False)
    print(f"VSX matches within 3 arcsec: {len(t)} of {len(strong)} strong-subset stars")
    if len(t):
        t["Type"] = t.Type.str.strip()
        # Entries named "Gaia DR3 ..." were imported into VSX from Gaia's own DR3 variability
        # classification, so they are not independent of Gaia. Split them out.
        t["vsx_origin"] = np.where(t.Name.str.startswith("Gaia DR3"), "Gaia DR3 import",
                                   t.Name.str.extract(r"^([A-Za-z]+)")[0].fillna("other"))
        t.to_csv(D / "vsx_strong.csv", index=False)
        print("VSX types:", t.Type.value_counts().to_dict())
        print("VSX name origin:", t.vsx_origin.value_counts().to_dict())
        ind = t[t.vsx_origin != "Gaia DR3 import"]
        print(f"independent (non-Gaia) VSX entries: {len(ind)}; types:", ind.Type.value_counts().to_dict())
        n_ecl = ind.Type.isin(["E", "EC", "EW", "EB", "EA"]).sum()
        n_ell = (ind.Type == "ELL").sum()
        print(f"  independent E/EC/EW/EB/EA: {n_ecl} ({n_ecl / len(ind):.0%}); ELL: {n_ell} ({n_ell / len(ind):.0%})")

    # take DR3 ids from the parquet: a CSV round trip turns 19-digit ids into floats
    cls = pd.read_csv(D / "tess_classes.csv", usecols=["source_id"], dtype={"source_id": "int64"})
    cls = cls.merge(df[["source_id", "dr3_source_id"]], on="source_id", how="left")
    rows = []
    for r in cls.itertuples():
        dr3 = int(r.dr3_source_id) if pd.notna(r.dr3_source_id) else int(r.source_id)
        rec = dict(source_id=r.source_id, dr3_source_id=dr3)
        try:
            rec.update(sesame(dr3))
        except Exception as ex:
            rec.update(simbad_otype="", simbad_found=False, aliases=f"lookup failed: {ex}")
        rows.append(rec)
        time.sleep(1)
    s = pd.DataFrame(rows)
    vt = t[["source_id", "Name", "Type", "Period"]].rename(columns={"Name": "vsx_name", "Type": "vsx_type", "Period": "vsx_period"}) if len(t) else pd.DataFrame(columns=["source_id"])
    s = s.merge(vt, on="source_id", how="left")
    s.to_csv(D / "simbad_probed.csv", index=False)
    pd.set_option("display.width", 250)
    pd.set_option("display.max_colwidth", 70)
    print(s.to_string(index=False))


def combined_tally() -> None:
    """POST-HOC (not pre-registered): combine the TESS eye class with independent survey types.

    'Independent' = a VSX entry not imported from Gaia DR3 (OGLE, ASAS, ASAS-SN, ZTF, GDS...).
    SIMBAD otypes are not used here because SIMBAD ingests Gaia DR3 classifications too.
    """
    c = pd.read_csv(D / "tess_classes.csv", dtype={"source_id": "int64"})
    s = pd.read_csv(D / "simbad_probed.csv", dtype={"source_id": "int64"})
    m = c[["source_id", "eye_class", "eye_note"]].merge(s, on="source_id", how="left")
    indep = m.vsx_name.notna() & ~m.vsx_name.fillna("").str.startswith("Gaia DR3")
    m["indep_type"] = np.where(indep, m.vsx_type, "")
    ecl = m.indep_type.isin(["E", "EC", "EW", "EB", "EA", "ED", "ESD", "RRC|EC"])
    m["combined"] = np.select(
        [m.eye_class == "contact", (m.eye_class == "ellipsoidal") & ecl, m.eye_class == "ellipsoidal"],
        ["contact (TESS shape)", "contact/EB (survey type)", "ellipsoidal, not contradicted"],
        default=m.eye_class,
    )
    print(m[["source_id", "eye_class", "indep_type", "vsx_name", "simbad_otype", "combined"]].to_string(index=False))
    print("combined tally:", m.combined.value_counts().to_dict())
    usable = m[m.eye_class != "no_signal"]
    n_ce = usable.combined.str.startswith("contact").sum()
    print(f"contact or eclipsing (TESS shape or survey type): {n_ce} of {len(usable)} usable")
    m.to_csv(D / "combined_probe.csv", index=False)


if __name__ == "__main__":
    main()
    combined_tally()
