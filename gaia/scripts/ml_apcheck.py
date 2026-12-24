"""Be-star and hot-star check from Gaia DR4's own stellar parameters (XP spectra): H-alpha
pseudo-equivalent width (ap_xp.ew_espels_halpha, negative = emission), GSP-Phot temperature, and the
emission-line star class (ap_emission). A Be star mimics a slow, gentle lensing bump; LAMOST confirmed
one survivor (472928611431089920) as a Be star. Usage: ml_apcheck.py in.csv|parquet out.parquet"""
import sys, time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np, pandas as pd
from parallax import gaia


def q(adql):
    for k in range(8):
        try:
            d = gaia.query(adql); d.columns = [c.lower() for c in d.columns]; return d
        except Exception:
            if k == 7: raise
            time.sleep(30)


def ap(ids):
    ids = [int(i) for i in ids]
    ch = [",".join(map(str, ids[i:i + 300])) for i in range(0, len(ids), 300)]
    a = pd.concat([q("SELECT source_id, teff_gspphot, logg_gspphot, ebpminrp_gspphot, ew_espels_halpha, "
                     "ew_espels_halpha_uncertainty, flags_espels_halpha FROM gaiadr4.ap_xp "
                     f"WHERE source_id IN ({c})") for c in ch])
    e = pd.concat([q("SELECT source_id, classlabel_espels, classprob_espels_bestar FROM gaiadr4.ap_emission "
                     f"WHERE source_id IN ({c})") for c in ch])
    return pd.DataFrame({"source_id": ids}).merge(a, on="source_id", how="left").merge(e, on="source_id", how="left")


if __name__ == "__main__":
    src = sys.argv[1]
    c = pd.read_csv(src) if src.endswith(".csv") else pd.read_parquet(src)
    x = ap(c.source_id.unique()); x.to_parquet(sys.argv[2])
    print(x.round(2).to_string())
