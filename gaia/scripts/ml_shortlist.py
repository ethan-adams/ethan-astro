"""Final ranking of microlensing candidates. Joins every check and sorts each candidate into one bucket:

  known     already a published or catalogued microlensing event (Gaia DR3 list, VSX type Microlens,
            or a ZTF paper within 10 arcsec)
  alerted   Gaia Science Alerts flagged the brightening but never classified it
  dropped   evidence it is something else: VSX variable type, YSO probability, mid-IR excess,
            chromatic in ZTF, or the event needs unphysical blending
  A         new, and a second survey (ZTF or ASAS-SN) independently sees the bump
  B         new, other surveys consistent or have no data (most of the southern bulge)

Writes data/ml_shortlist.csv sorted by bucket then dchi2, and prints counts.
"""
import json, math, re, sys
from pathlib import Path
import numpy as np, pandas as pd

ROOT = Path(__file__).resolve().parents[2]
D, E = ROOT / "data", ROOT / "data" / "ext"

VARIABLE_VSX = re.compile(r"VSX: (L|RS|GCAS|YSO|FUOR|RR\w*|E\w*|ROT|RVB|M|SR\w*|UV|INS\w*|BY|CV|UG\w*|N\w*|SN\w*|AGN|QSO|BLLAC)\b")
MIN_YSO_PROB = 0.5
COLOUR_RANGE = (0.5, 2.0)   # g/r brightening ratio; lensing is achromatic, blending stretches it a little
COLOUR_MIN_SIG = 3.0
ART_WINDOW, ART_MAX_RATIO = (57980.0, 58050.0), 0.5  # late-2017 bulge G-band artifact epoch: stricter colour test there
                                                      # (removes 13 candidates, costs 4 of Gaia's 36 events in that window)
DR4_START, EDGE_DAYS = 56860.0, 60.0  # a peak this close to the first Gaia data has no visible rise
XP_MIN_G_LIFT, XP_MAX_RATIO = 0.2, 0.2  # Gaia-only colour test: G lifted but BP and RP flat. Costs 16% of
                                        # Gaia's own events with G lift > 0.2; removed the whole late-2017 bulge artifact cluster


# SIMBAD object types that brighten on their own: young stars, emission-line stars, eruptive and
# cataclysmic variables, novae, pulsators, eclipsing binaries, galaxies. "*" (plain star) is fine.
SIMBAD_MAX_SEP = 1.5
SIMBAD_IMPOSTOR = __import__("re").compile(r"^(Y\*O|Y\*\?|TT\*|TT\?|Or\*|Em\*|Be\*|Be\?|Ae\*|CV\*|CV\?|No\*|No\?|EB\*|RR\*|LP\*|LP\?|Mi\*|RV\*|AB\?|V\*|Ce\*|dS\*|Ir\*|Er\*|G|AGN|QSO|Sy1|Sy2|Bla|SN\*|SN\?)$")


def paper_positions():
    """(label, ra, dec) for events in the ZTF microlensing papers, via the same parser the matcher uses."""
    sys.argv = ["x", str(E / "papers"), "/dev/null"]
    src = (ROOT / "gaia" / "scripts" / "ext_ztf_papers_match.py").read_text().split("for k,v in tabs.items(): print")[0]
    ns = {}
    exec(compile(src, "papers", "exec"), ns)
    return [(k, a, b) for k, v in ns["tabs"].items() for _, a, b, _ in v], ns["sep"]


def main():
    m = pd.read_parquet(E / "combined_survivors.parquet")
    cat = pd.read_parquet(E / "catalogs_survivors.parquet")[["source_id", "known_ml", "gaiadr3_ml", "vsx_type", "marton_probs", "W1_W4", "W1_W2", "ps1_psf_minus_kron"]]
    ph = pd.read_parquet(E / "physical_survivors.parquet")[["source_id", "phys_ok", "tE_phys", "u0_phys"]]
    co = pd.read_parquet(E / "colour_survivors.parquet")[["source_id", "g_over_r", "sig_g", "sig_r"]]
    xp = pd.read_parquet(E / "xpcolour_survivors.parquet")[["source_id", "G", "bp_g", "rp_g"]].rename(columns={"G": "g_lift"})
    og = pd.read_parquet(E / "ogle_survivors.parquet")[["source_id", "ogle"]]
    sb = pd.read_parquet(E / "simbad_survivors.parquet")[["source_id", "simbad_id", "simbad_otype", "simbad_sep"]]
    sb.loc[sb.simbad_sep > SIMBAD_MAX_SEP, ["simbad_id", "simbad_otype"]] = ""  # too far to be the same star
    km = pd.read_parquet(E / "kmtnet_survivors.parquet")[["source_id", "kmt", "kmt_dt0"]]
    km.loc[km.kmt_dt0.abs() > 60, "kmt"] = ""  # same star, different time: not this event
    og = og.merge(km[["source_id", "kmt"]], on="source_id", how="left")
    t = m.merge(xp, on="source_id", how="left").merge(og, on="source_id", how="left").merge(cat, on="source_id", how="left").merge(ph, on="source_id", how="left").merge(co, on="source_id", how="left").merge(sb, on="source_id", how="left")

    pos, sep = paper_positions()
    t["paper"] = [next((k for k, a, b in pos if sep(r.ra, r.dec, a, b) < 10), "") for r in t.itertuples()]

    def yso(s):
        """Marton+2019 probability of YSO (Y) or extragalactic (E), larger of the two models (L, S)."""
        if not isinstance(s, str) or not s: return 0.0
        d = json.loads(s)
        return max(d.get(k, 0.0) for k in ("LY", "SY", "LE", "SE"))

    reason = []
    for r in t.itertuples():
        why = ""
        if r.out:
            why = "dropped: " + ("catalogue impostor" if r.catalog == "impostor" else "another survey contradicts")
        elif pd.notna(r.gaiadr3_ml) or "icrolens" in str(r.known_ml) or "icrolens" in str(r.vsx_type) or "icrolens" in str(r.reason) or r.paper or isinstance(r.ogle, str) and r.ogle or isinstance(r.kmt, str) and r.kmt:
            why = "known: " + (r.paper or (r.ogle if isinstance(r.ogle, str) and r.ogle else "") or (r.kmt if isinstance(r.kmt, str) and r.kmt else "")
                               or "Gaia DR3 or VSX microlensing")
        elif r.simbad_otype == "Lev":
            why = f"known: {r.simbad_id} (SIMBAD microlensing event)"
        elif isinstance(r.simbad_otype, str) and SIMBAD_IMPOSTOR.match(r.simbad_otype):
            why = f"dropped: SIMBAD {r.simbad_otype} ({r.simbad_id})"
        elif isinstance(r.alert, str) and r.alert or isinstance(r.gsa_name, str) and r.gsa_name:
            why = f"alerted: {r.gsa_name or r.alert}"
        elif VARIABLE_VSX.search(str(r.reason)):
            why = "dropped: VSX variable (" + VARIABLE_VSX.search(str(r.reason)).group(1) + ")"
        elif yso(r.marton_probs) >= MIN_YSO_PROB:
            why = f"dropped: YSO or galaxy probability {yso(r.marton_probs):.2f}"
        elif "mid-IR excess" in str(r.reason) or "AGN-like" in str(r.reason):
            why = "dropped: mid-IR excess or AGN colours"
        elif r.g_lift > XP_MIN_G_LIFT and max(r.bp_g, r.rp_g) < XP_MAX_RATIO:
            why = f"dropped: G-only brightening, BP and RP flat (ratio {max(r.bp_g, r.rp_g):.2f})"
        elif (abs((r.l + 180) % 360 - 180) < 20 and abs(r.b) < 12 and ART_WINDOW[0] < r.t0_mjd < ART_WINDOW[1]
              and r.g_lift > XP_MIN_G_LIFT and max(r.bp_g, r.rp_g) < ART_MAX_RATIO):
            why = f"dropped: late-2017 bulge artifact epoch, weak colour (ratio {max(r.bp_g, r.rp_g):.2f})"
        elif r.phys_ok is False or r.phys_ok == False:  # noqa: E712 (NaN means untested)
            why = "dropped: needs unphysical blending"
        elif pd.notna(r.g_over_r) and min(r.sig_g, r.sig_r) >= COLOUR_MIN_SIG and not COLOUR_RANGE[0] <= r.g_over_r <= COLOUR_RANGE[1]:
            why = f"dropped: chromatic in ZTF (g/r {r.g_over_r:.2f})"
        elif r.n_confirm >= 1 and r.t0_mjd < DR4_START + EDGE_DAYS:
            why = "B: confirmed elsewhere, but peak at the start of Gaia data (rise unseen)"
        elif r.n_confirm >= 1:
            why = "A: confirmed by " + " and ".join(s for s, v in (("ZTF", r.ztf), ("ASAS-SN", r.asassn)) if v == "confirms")
        else:
            why = "B: " + ("other surveys consistent" if "consistent" in (r.ztf, r.asassn) else "no other survey data")
        reason.append(why)
    t["verdict"] = reason
    t["bucket"] = t.verdict.str.split(":").str[0]
    order = {"A": 0, "B": 1, "alerted": 2, "known": 3, "dropped": 4}
    t = t.sort_values(["bucket", "dchi2"], key=lambda s: s.map(order) if s.name == "bucket" else -s)
    cols = ["source_id", "bucket", "verdict", "ra", "dec", "l", "b", "phot_g_mean_mag", "bp_rp", "t0_mjd", "tE", "u0", "fs_g",
            "tE_phys", "u0_phys", "dchi2", "n_days", "ztf", "asassn", "g_over_r", "g_lift", "bp_g", "rp_g", "ogle", "kmt", "catalog", "reason"]
    t[cols].to_csv(D / "ml_shortlist.csv", index=False)
    print(t.bucket.value_counts().reindex(order.keys()).fillna(0).astype(int).to_string())
    print(t.verdict.str.replace(r"\(.*", "", regex=True).value_counts().to_string())
    with pd.option_context("display.width", 200, "display.max_colwidth", 40):
        print(t[t.bucket.isin(["A", "alerted"])][["source_id", "bucket", "phot_g_mean_mag", "l", "b", "tE", "u0", "dchi2", "ztf", "asassn", "g_over_r", "verdict"]].to_string(index=False))


if __name__ == "__main__":
    main()
