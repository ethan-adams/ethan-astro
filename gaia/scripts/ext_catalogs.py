"""What is each microlensing survivor already known as? Catalogue look-ups to remove impostors.

Input  data/ml_survivors.csv (source_id, ra, dec, ...).
Cache  data/ext/catalogs/ : raw service responses, one file per candidate and service. Only valid
       responses are cached, so a re-run retries services that failed. Delete a file to refetch.
Output data/ext/catalogs_survivors.parquet : source_id, the matched catalogue values, label, reason.

Services (all free, no key):
  * SIMBAD TAP (CDS, then the CfA mirror): main_id, otype, sp_type within 3 arcsec.
  * VizieR ASU-TSV cone searches (CfA mirror, then CDS), 5 arcsec, two requests per star:
      A: B/vsx/vsx (AAVSO VSX), II/328/allwise, II/349/ps1, I/355/paramp (Gaia DR3 Apsis),
         V/156/dr7lrs (LAMOST DR7 LRS), J/A+A/674/A23 (Gaia DR3 microlensing events)
      B: J/ApJS/249/18 (ZTF periodic variables), II/366/catv2021 (ASAS-SN variables),
         J/AJ/156/241 (ATLAS variables), I/358/vclassre (Gaia DR3 variability classifier),
         I/356/qsocand + galcand (Gaia DR3 QSO/galaxy candidates), VII/294 (Milliquas v8),
         J/MNRAS/384/1277 (IPHAS H-alpha emitters), II/360 (Gaia DR2 x AllWISE YSO
         probabilities, Marton+2019), J/ApJS/247/44 (KELT Mira-like variables)
  * TNS is skipped: its search API needs a registered bot key; there is no unauthenticated route.

Downloads are untrusted: run with `uv run python -I gaia/scripts/ext_catalogs.py`. The parser only
splits tab-separated text; nothing from a response is evaluated.
"""
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import requests

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data"
CACHE = DATA / "ext" / "catalogs"
OUT = DATA / "ext" / "catalogs_survivors.parquet"
UA = {"User-Agent": "ethan-astro-catalog-vetting/1.0 (python-requests)"}
PAUSE = 1.5  # seconds between requests to one service

VIZIER = ["https://vizier.cfa.harvard.edu/viz-bin/asu-tsv", "https://vizier.cds.unistra.fr/viz-bin/asu-tsv"]
SIMBAD = ["https://simbad.cds.unistra.fr/simbad/sim-tap/sync", "https://simbad.cfa.harvard.edu/simbad/sim-tap/sync"]
BATCH = {
    "A": ["B/vsx/vsx", "II/328/allwise", "II/349/ps1", "I/355/paramp", "V/156/dr7lrs", "J/A+A/674/A23"],
    "B": ["J/ApJS/249/18/table2", "II/366/catv2021", "J/AJ/156/241/table4", "I/358/vclassre", "I/356/qsocand",
          "I/356/galcand", "VII/294/catalog", "J/MNRAS/384/1277/emitters", "II/360/catalog", "J/ApJS/247/44/table2"],
}
R_VIZ = 5.0  # cone radius, arcsec; tighter per-catalogue cuts are applied when labelling
R_SIM = 3.0
# Survey baselines (MJD) for time-domain classifications, and the classes a single slow bump
# could plausibly earn (no short period, no physical type such as YSO or GCAS).
WINDOWS = {"Gaia DR3": (56836, 57902), "ASAS-SN": (56000, 58500), "ATLAS": (57100, 58000), "ZTF": (58194, 58800)}
TD_TYPES = {"L", "LB", "LC", "LPV", "SR", "SRA", "SRB", "SRD", "IRR", "RS", "ROT", "VAR", "MISC", "S"}


# ---------------------------------------------------------------- fetching
def _get(url, params, timeout):
    try:
        r = requests.get(url, params=params, headers=UA, timeout=timeout)
    except requests.RequestException as ex:
        return None, f"{type(ex).__name__}"
    if r.status_code != 200:
        return None, f"HTTP {r.status_code}"
    return r.text, "ok"


def _valid_vizier(t):
    return t is not None and t.startswith("#") and "CatalogsExamined" in t and "#INFO\tError=" not in t


def _valid_simbad(t):
    return t is not None and t.splitlines()[:1] and t.splitlines()[0].replace('"', "").startswith("main_id")


def fetch_vizier(sid, ra, dec, key):
    f = CACHE / f"vizier{key}_{sid}.tsv"
    if f.exists():
        return f.read_text(), "cached"
    params = {"-source": " ".join(BATCH[key]), "-c": f"{ra:.7f} {dec:+.7f}", "-c.rs": str(R_VIZ),
              "-out.all": "", "-out.add": "_r", "-sort": "_r", "-out.max": "200"}
    why = "no mirror"
    for base in VIZIER:
        t, why = _get(base, params, 120)
        time.sleep(PAUSE)
        if _valid_vizier(t):
            f.write_text(t)
            return t, "fetched"
        why = why if t is None else "invalid response"
    return None, why


def simbad_alive():
    q = "SELECT main_id, otype FROM basic WHERE main_id = 'alf Lyr'"
    for base in SIMBAD:
        t, _ = _get(base, {"REQUEST": "doQuery", "LANG": "ADQL", "FORMAT": "csv", "QUERY": q}, 25)
        if _valid_simbad(t):
            return base
    return None


def fetch_simbad(sid, ra, dec, base):
    f = CACHE / f"simbad_{sid}.csv"
    if f.exists():
        return f.read_text(), "cached"
    if base is None:
        return None, "SIMBAD unreachable (CDS and CfA mirror)"
    q = ("SELECT main_id, otype, sp_type, ra, dec, "
         f"DISTANCE(POINT('ICRS', ra, dec), POINT('ICRS', {ra:.7f}, {dec:+.7f})) * 3600 AS sep "
         f"FROM basic WHERE CONTAINS(POINT('ICRS', ra, dec), CIRCLE('ICRS', {ra:.7f}, {dec:+.7f}, {R_SIM / 3600:.8f})) = 1 "
         "ORDER BY sep")
    t, why = _get(base, {"REQUEST": "doQuery", "LANG": "ADQL", "FORMAT": "csv", "QUERY": q}, 60)
    time.sleep(PAUSE)
    if _valid_simbad(t):
        f.write_text(t)
        return t, "fetched"
    return None, why if t is None else "invalid response"


# ---------------------------------------------------------------- parsing
def parse_asu(text):
    """Split a VizieR ASU-TSV response into {table name: DataFrame of strings}."""
    out, name, lines = {}, None, text.splitlines()
    i = 0
    while i < len(lines):
        ln = lines[i]
        if ln.startswith("#Name: ") and ln.count("/") >= 2:
            name = ln[7:].strip()
        elif ln.startswith("_r\t") and name:
            cols = ln.split("\t")
            i += 3  # skip units and dashes
            rows = []
            while i < len(lines) and lines[i].strip() and not lines[i].startswith("#"):
                v = [x.strip() for x in lines[i].split("\t")]
                rows.append((v + [""] * len(cols))[:len(cols)])
                i += 1
            df = pd.DataFrame(rows, columns=pd.Index(cols).where(~pd.Index(cols).duplicated(), [f"{c}_{k}" for k, c in enumerate(cols)]))
            out[name] = df
            continue
        i += 1
    return out


def num(x):
    try:
        return float(x)
    except (TypeError, ValueError):
        return np.nan


def first(tabs, name, rmax, sid=None):
    """Nearest row within rmax arcsec (for Gaia DR3 tables, prefer the row whose Source equals sid)."""
    df = tabs.get(name)
    if df is None or df.empty:
        return None
    if sid is not None and "Source" in df:
        m = df[df.Source == str(sid)]
        if len(m):
            return m.iloc[0]
    df = df[df._r.map(num) <= rmax]
    return df.iloc[0] if len(df) else None


def parse_simbad(text):
    if not text:
        return pd.DataFrame()
    from io import StringIO
    return pd.read_csv(StringIO(text), dtype=str, keep_default_na=False)


# ---------------------------------------------------------------- labelling
# SIMBAD otypes (short codes) that disqualify, and ones worth a note.
SIM_BAD = {"V*": "variable star", "Mi*": "Mira", "LP*": "long-period variable", "RR*": "RR Lyrae",
           "Ce*": "Cepheid", "cC*": "Cepheid", "EB*": "eclipsing binary", "Ir*": "irregular variable",
           "Er*": "eruptive variable", "Ro*": "rotating variable", "RS*": "RS CVn", "BY*": "BY Dra",
           "Fl*": "flare star", "Or*": "Orion variable", "TT*": "T Tauri", "Y*O": "YSO", "YSO": "YSO",
           "Y*?": "YSO candidate", "Ae*": "Herbig Ae/Be", "Em*": "emission-line star", "Be*": "Be star",
           "CV*": "cataclysmic variable", "No*": "nova", "SN*": "supernova", "QSO": "quasar", "AGN": "AGN",
           "Sy1": "Seyfert 1", "Sy2": "Seyfert 2", "BLL": "BL Lac", "Bla": "blazar", "G": "galaxy",
           "GiG": "galaxy", "Pu*": "pulsating variable", "dS*": "delta Scuti", "gD*": "gamma Dor",
           "El*": "ellipsoidal variable", "LM*": "", "WR*": "Wolf-Rayet", "s*r": "", "C*": "carbon star",
           "S*": "S star", "Psr": "pulsar", "XB*": "X-ray binary", "HXB": "X-ray binary", "LXB": "X-ray binary",
           "SB*": "", "AB*": "AGB star", "OH*": "OH/IR star", "pA*": "post-AGB star", "PN": "planetary nebula",
           "sg*": "", "HII": "HII region"}
SIM_BAD = {k: v for k, v in SIM_BAD.items() if v}
SIM_ML = {"Lev", "LeI", "gLe", "LeG"}  # microlensing event / lensing


def label_one(r, tabs, sim):
    m = {"source_id": r.source_id}
    imp, notes, known, dep = [], [], [], []
    ev = (r.t0_mjd - 2 * r.tE, r.t0_mjd + 2 * r.tE)

    def td(text, period, survey):
        """A time-domain classification. Without a short period it may have been triggered by the
        lensing bump itself when the event falls inside that survey's baseline, so it is then kept
        as a dependent note rather than independent evidence."""
        lo, hi = WINDOWS[survey]
        if np.isfinite(period) and period < 100:
            imp.append(text)
        elif ev[1] > lo and ev[0] < hi:
            dep.append(f"{text} [event inside {survey} baseline, may be the event itself]")
        else:
            imp.append(text)

    # SIMBAD
    m["simbad_status"] = sim["status"]
    s = sim["df"]
    if len(s):
        s0 = s.iloc[0]
        m.update(simbad_main_id=s0.main_id, simbad_otype=s0.otype, simbad_sptype=s0.sp_type,
                 simbad_sep=num(s0.sep), simbad_n=len(s))
        if s0.otype in SIM_ML:
            known.append(f"SIMBAD: {s0.main_id} ({s0.otype})")
        elif s0.otype in SIM_BAD:
            imp.append(f"SIMBAD: {SIM_BAD[s0.otype]} ({s0.main_id})")
        elif s0.otype not in ("*", ""):
            notes.append(f"SIMBAD: {s0.otype} ({s0.main_id})")
    # VSX
    v = first(tabs, "B/vsx/vsx", R_VIZ)
    if v is not None:
        m.update(vsx_name=v.Name, vsx_type=v.Type, vsx_period=num(v.Period), vsx_sep=num(v._r),
                 vsx_max=num(v["max"]), vsx_min=num(v["min"]))
        p = f" P={num(v.Period):.4g} d" if np.isfinite(num(v.Period)) else ""
        t = v.Type.upper()
        if "MICRO" in t or t.startswith("ML") or "LENS" in t:
            known.append(f"VSX: {v.Name} ({v.Type})")
        elif num(v._r) > 3.0:
            notes.append(f"VSX neighbour at {num(v._r):.1f}\": {v.Name} {v.Type}{p}")
        elif t in ("VAR", "MISC", "*", "") or t.endswith(":"):
            notes.append(f"VSX: {v.Name} type '{v.Type}' (unclassified){p}")
        elif t.rstrip(":") in TD_TYPES and v.Name.startswith(("Gaia DR3", "ASASSN-V")):
            td(f"VSX: {v.Type}{p} ({v.Name})", num(v.Period), "Gaia DR3" if v.Name.startswith("Gaia DR3") else "ASAS-SN")
        else:
            imp.append(f"VSX: {v.Type}{p} ({v.Name})")
    # Gaia DR3 microlensing (Wyrzykowski+2023)
    for k, df in tabs.items():
        if k.startswith("J/A+A/674/A23"):
            g = first(tabs, k, 1.0, r.source_id)
            if g is not None:
                nm = g.get("Name", g.get("Seq", ""))
                m["gaiadr3_ml"] = f"{k} {nm}".strip()
                known.append(f"Gaia DR3 microlensing event {nm}".strip())
                break
    # Gaia science alerts: the survivors table match, plus alerts that VSX lists at this position.
    # Their TNS names come from data/ext/gsa_alerts.csv (TNS itself needs an API key).
    alerts = {r.gsa_name} if isinstance(r.gsa_name, str) and r.gsa_name else set()
    if v is not None and num(v._r) <= 1.0 and v.Name[:4] == "Gaia" and v.Name[4:6].isdigit():
        alerts.add(v.Name)
    for al in sorted(alerts):
        g = GSA.get(al, {})
        m["gsa_alert"], m["tns_name"] = al, g.get("tns", "")
        known.append(f"Gaia alert {al} ({g.get('tns', '')}, GSA class '{g.get('cls', '')}': {g.get('com', '')})")
    # Survey variable catalogues
    z = first(tabs, "J/ApJS/249/18/table2", 2.0)
    if z is not None:
        m.update(ztf_id=z.get("ID", ""), ztf_type=z.get("Type", ""), ztf_period=num(z.get("Per")))
        td(f"ZTF periodic (Chen+2020): {z.get('Type', '')} P={num(z.get('Per')):.4g} d", num(z.get("Per")), "ZTF")
    a = first(tabs, "II/366/catv2021", 3.0)
    if a is not None:
        m.update(asassn_name=a.get("ASASSN-V", ""), asassn_type=a.get("Type", ""), asassn_period=num(a.get("Per")),
                 asassn_prob=num(a.get("Prob")))
        t = a.get("Type", "").upper()
        if t in ("VAR", ""):
            notes.append(f"ASAS-SN variable type {a.get('Type', '')}")
        else:
            txt = f"ASAS-SN: {a.get('Type', '')}" + (f" P={num(a.get('Per')):.4g} d" if np.isfinite(num(a.get('Per'))) else "")
            if t.rstrip(":") in TD_TYPES:
                td(txt, num(a.get("Per")), "ASAS-SN")
            else:
                imp.append(txt)
    at = first(tabs, "J/AJ/156/241/table4", 2.0)
    if at is not None:
        cl = at.get("Class", at.get("class", ""))
        m.update(atlas_id=at.get("ATOID", ""), atlas_class=cl)
        if cl.lower() in ("dubious", ""):
            notes.append(f"ATLAS variable, class '{cl or 'none'}'")
        else:
            td(f"ATLAS variable: {cl}", num(at.get("fp-period")) if cl.upper() not in ("LPV", "IRR") else np.nan, "ATLAS")
    gv = first(tabs, "I/358/vclassre", 1.0, r.source_id)
    if gv is not None:
        cl = gv.get("Class", gv.get("ClassSc", ""))
        sc = num(gv.get("ClassSc", gv.get("Score")))
        m.update(gaiadr3_vclass=cl, gaiadr3_vclass_score=sc)
        if cl and cl.upper() in TD_TYPES:
            td(f"Gaia DR3 variability classifier: {cl}" + (f" (score {sc:.2f})" if np.isfinite(sc) else ""), np.nan, "Gaia DR3")
        elif cl:
            imp.append(f"Gaia DR3 variability classifier: {cl}" + (f" (score {sc:.2f})" if np.isfinite(sc) else ""))
    k = first(tabs, "J/ApJS/247/44/table2", 3.0)
    if k is not None:
        m["kelt_mira"] = True
        imp.append("KELT Mira-like variable (Arnold+2020)")
    # Extragalactic
    mq = first(tabs, "VII/294/catalog", 2.0)
    if mq is not None:
        m.update(milliquas_name=mq.get("Name", ""), milliquas_type=mq.get("Type", ""))
        imp.append(f"Milliquas: {mq.get('Name', '')} type {mq.get('Type', '')}")
    for nm, lab in (("I/356/qsocand", "QSO"), ("I/356/galcand", "galaxy")):
        q = first(tabs, nm, 1.0, r.source_id)
        if q is not None:
            m[f"gaiadr3_{lab.lower()}cand"] = True
            notes.append(f"in Gaia DR3 {lab} candidate table (low purity in the plane)")
    # Emission line / YSO
    h = first(tabs, "J/MNRAS/384/1277/emitters", 3.0)
    if h is not None:
        m["iphas_halpha"] = h.get("IPHAS", h.get("Name", "yes"))
        imp.append("IPHAS H-alpha emitter (Witham+2008)")
    y = first(tabs, "II/360/catalog", 1.0)
    if y is not None:
        # LightGBM (L*) and SVM (S*) probabilities: E extragalactic, EG Galactic extended, MS main
        # sequence, Y YSO. Noisy in the plane, so a YSO needs both classifiers to agree.
        lp = {c: num(y.get(c)) for c in ("LE", "LEG", "LMS", "LY", "SE", "SEG", "SMS", "SY")}
        m["marton_probs"] = json.dumps({c: v for c, v in lp.items() if np.isfinite(v)}, sort_keys=True)
        ly, sy = lp["LY"], lp["SY"]
        if ly > 0.5 or sy > 0.5:  # never decisive alone: reddened plane giants score high too
            notes.append(f"Marton+2019 YSO probability LGBM {ly:.2f} / SVM {sy:.2f}")
    # LAMOST
    lm = first(tabs, "V/156/dr7lrs", 3.0)
    if lm is not None:
        cl, sc = lm.get("Class", ""), lm.get("SubClass", "")
        m.update(lamost_class=cl, lamost_subclass=sc)
        if cl.upper() in ("QSO", "GALAXY"):
            imp.append(f"LAMOST spectrum: {cl}")
        elif cl:
            notes.append(f"LAMOST: {cl} {sc}".strip())
    # AllWISE colours
    w = first(tabs, "II/328/allwise", 3.0)
    if w is not None:
        w1, w2, w3, w4 = (num(w.get(c)) for c in ("W1mag", "W2mag", "W3mag", "W4mag"))
        qph, ccf = w.get("qph", ""), w.get("ccf", "")
        m.update(allwise_id=w.get("AllWISE", ""), allwise_sep=num(w._r), W1=w1, W2=w2, W3=w3, W4=w4,
                 allwise_qph=qph, allwise_ccf=ccf, W1_W2=w1 - w2, W1_W4=w1 - w4)
        clean = len(ccf) >= 2 and ccf[:2] == "00"
        good = len(qph) >= 4
        if np.isfinite(w1 - w2) and good and qph[0] in "AB" and qph[1] in "AB" and w1 > 8.0 and clean:
            if w1 - w2 > 0.6:
                imp.append(f"AllWISE W1-W2={w1 - w2:.2f} AGN-like or dusty")
        elif np.isfinite(w1 - w2) and w1 - w2 > 0.6:
            notes.append(f"AllWISE W1-W2={w1 - w2:.2f} but photometry flagged/saturated (qph={qph}, ccf={ccf})")
        if np.isfinite(w1 - w4) and good and qph[3] in "AB" and len(ccf) >= 4 and ccf[3] == "0":
            if w1 - w4 > 2.0:
                imp.append(f"AllWISE W1-W4={w1 - w4:.2f} strong mid-IR excess (disc or dust shell)")
            elif w1 - w4 > 1.0:
                notes.append(f"AllWISE W1-W4={w1 - w4:.2f} mild mid-IR excess")
    # Pan-STARRS PSF minus Kron (galaxy test)
    p = first(tabs, "II/349/ps1", 1.5)
    if p is not None:
        ipsf, ikron = num(p.get("imag")), num(p.get("iKmag"))
        m.update(ps1_objid=p.get("objID", ""), ps1_imag=ipsf, ps1_iKmag=ikron, ps1_psf_minus_kron=ipsf - ikron)
        if np.isfinite(ipsf - ikron) and 14.5 < ipsf < 21 and ipsf - ikron > 0.05:
            notes.append(f"PS1 i PSF-Kron={ipsf - ikron:.2f} (extended, or a blended neighbour in a crowded field)")
    # Gaia DR3 Apsis
    ap = first(tabs, "I/355/paramp", 1.0, r.source_id)
    if ap is not None:
        teff, logg = num(ap.get("Teff")), num(ap.get("logg"))
        m.update(gspphot_teff=teff, gspphot_logg=logg, gspphot_dist=num(ap.get("Dist")), gspphot_A0=num(ap.get("A0")),
                 dsc_pqso=num(ap.get("PQSO")), dsc_pgal=num(ap.get("PGal")), dsc_pstar=num(ap.get("Pstar")))
        if np.isfinite(logg) and logg < 3.5:
            notes.append(f"Gaia GSP-Phot giant (Teff={teff:.0f} K, logg={logg:.2f})")
        if num(ap.get("PQSO")) > 0.5 or num(ap.get("PGal")) > 0.5:
            notes.append(f"Gaia DSC PQSO={num(ap.get('PQSO')):.2f} PGal={num(ap.get('PGal')):.2f}")

    m["known_ml"] = "; ".join(known)
    if imp:
        m["label"], m["reason"] = "impostor", "; ".join(imp + dep + known + notes)
    elif notes or known or dep:
        m["label"], m["reason"] = "note", "; ".join(known + dep + notes)
    else:
        m["label"], m["reason"] = "unknown_star", "no catalogue match"
    return m


GSA = {}


def main():
    CACHE.mkdir(parents=True, exist_ok=True)
    g = pd.read_csv(DATA / "ext" / "gsa_alerts.csv", skipinitialspace=True, dtype=str, keep_default_na=False)
    g.columns = [x.strip("#").strip() for x in g.columns]
    tcol = next((x for x in g.columns if "TNS" in x.upper()), None)
    GSA.update({x.Name: {"tns": getattr(x, tcol) if tcol else "", "cls": x.Class, "com": x.Comment}
                for x in g.itertuples(index=False)})
    c = pd.read_csv(DATA / "ml_survivors.csv", dtype={"source_id": "int64"}).sort_values("source_id")
    need_sim = any(not (CACHE / f"simbad_{s}.csv").exists() for s in c.source_id)
    sim_base = simbad_alive() if need_sim else SIMBAD[0]
    print(f"SIMBAD: {sim_base or 'unreachable'}", flush=True)
    rows = []
    for r in c.itertuples(index=False):
        tabs, st = {}, {}
        for key in BATCH:
            t, st[key] = fetch_vizier(r.source_id, r.ra, r.dec, key)
            if t:
                tabs.update(parse_asu(t))
        t, sst = fetch_simbad(r.source_id, r.ra, r.dec, sim_base)
        sim = {"df": parse_simbad(t), "status": sst if t else f"failed: {sst}"}
        m = label_one(r, tabs, sim)
        m["vizier_status"] = ",".join(f"{k}:{v}" for k, v in st.items())
        rows.append(m)
        print(f"{r.source_id} {m['label']:<12} {m['reason'][:110]}", flush=True)
    out = pd.DataFrame(rows)
    out.to_parquet(OUT, index=False)
    print(f"\nwrote {OUT}  {len(out)} rows")
    print(out.label.value_counts().to_string())
    bad = out.vizier_status.str.contains("A:(?!cached|fetched)|B:(?!cached|fetched)", regex=True).sum()
    print(f"VizieR failures: {bad}; SIMBAD ok: {(~out.simbad_status.str.startswith('failed')).sum()}/{len(out)}")


if __name__ == "__main__":
    sys.exit(main())
