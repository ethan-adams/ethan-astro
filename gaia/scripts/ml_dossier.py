"""Source-star dossier for shortlisted microlensing candidates: what the star behind the lens is,
and how far away. Pulls Gaia DR4 gaia_source (parallax, motion, RUWE, radial velocity) and
ap_xp (GSP-Phot and FLAME: temperature, gravity, radius, luminosity, mass, evolutionary stage,
distance, extinction), then derives:

  d_src_kpc   source distance: 1/parallax when parallax/error > 5, else GSP-Phot distance
  theta_star  source angular radius in micro-arcseconds (radius / distance)
  kind        dwarf / subgiant / giant from log g

Usage: ml_dossier.py [shortlist.csv] [out.parquet]   (defaults: tiers A and alerted)"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np, pandas as pd
from parallax import gaia

ROOT = gaia.ROOT.parent
SRC = ["parallax", "parallax_error", "parallax_over_error", "pmra", "pmdec", "pm", "ruwe", "astrometric_excess_noise",
       "ipd_frac_multi_peak", "blended", "unreliable_astrometry", "radial_velocity", "radial_velocity_error", "teff", "logg", "mh", "ag", "ebpminrp"]
AP = ["distance_gspphot", "distance_gspphot_lower", "distance_gspphot_upper", "radius_gspphot", "radius_flame", "lum_flame",
      "mass_flame", "age_flame", "evolstage_flame", "absmag_g_gspphot", "azero_gspphot", "libname_gspphot"]
PC_PER_KPC, MUAS_PER_RAD = 1000.0, 206264.806e6
RSUN_PC = 2.2546e-8


def fetch(ids):
    ch = [",".join(map(str, ids[i:i + 200])) for i in range(0, len(ids), 200)]
    s = pd.concat([gaia.query(f"SELECT source_id, {', '.join(SRC)} FROM gaiadr4.gaia_source WHERE source_id IN ({c})") for c in ch])
    a = pd.concat([gaia.query(f"SELECT source_id, {', '.join(AP)} FROM gaiadr4.ap_xp WHERE source_id IN ({c})") for c in ch])
    for d in (s, a): d.columns = [c.lower() for c in d.columns]
    return s.merge(a, on="source_id", how="left")


def main():
    src = sys.argv[1] if len(sys.argv) > 1 else str(ROOT / "data" / "ml_shortlist.csv")
    out = sys.argv[2] if len(sys.argv) > 2 else str(ROOT / "data" / "ext" / "dossier.parquet")
    t = pd.read_csv(src)
    if "bucket" in t: t = t[t.bucket.isin(["A", "alerted"])]
    d = t.merge(fetch([int(x) for x in t.source_id]), on="source_id", how="left")
    # A faint star's parallax can be spurious (4294222037608168320: 6.5 sigma, excess noise 0.70 mas, but its
    # PS1 colours say K dwarf at 3-5 kpc, not 0.5 kpc). Trust it at S/N > 10, or S/N > 5 with excess noise < 0.5 mas.
    good_plx = (d.parallax_over_error > 10) | ((d.parallax_over_error > 5) & (d.astrometric_excess_noise < 0.5))
    d["d_src_kpc"] = np.where(good_plx, 1.0 / d.parallax, d.distance_gspphot / PC_PER_KPC)
    d["d_src_from"] = np.where(good_plx, "parallax", np.where(d.distance_gspphot.notna(), "gspphot", ""))
    rad = d.radius_flame.fillna(d.radius_gspphot)
    d["theta_star_uas"] = rad * RSUN_PC / (d.d_src_kpc * PC_PER_KPC) * MUAS_PER_RAD
    d["kind"] = pd.cut(d.logg, [-9, 3.5, 4.0, 9], labels=["giant", "subgiant", "dwarf"]).astype(str)
    d.to_parquet(out)
    cols = ["source_id", "bucket", "phot_g_mean_mag", "tE", "parallax_over_error", "d_src_kpc", "d_src_from", "teff", "logg", "kind",
            "theta_star_uas", "ruwe", "ipd_frac_multi_peak", "radial_velocity"]
    with pd.option_context("display.width", 220):
        print(d[cols].round(2).to_string(index=False))


if __name__ == "__main__":
    main()
