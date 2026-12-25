"""SIMBAD cross-match: every catalogued object within 3 arcsec of each candidate, with its type and
bibliography count. The main CDS site was down for days (serving a fallback page); this uses the
IDIA mirror, falling back to CfA. Results cached per star under data/ext/simbad/.
Usage: ext_simbad.py candidates.csv out.parquet"""
import sys, time
from pathlib import Path
import pandas as pd, requests, io

ROOT = Path(__file__).resolve().parents[2]
CACHE = ROOT / "data" / "ext" / "simbad"; CACHE.mkdir(parents=True, exist_ok=True)
MIRRORS = ["https://simbad.idia.ac.za/simbad/sim-tap/sync", "https://simbad.cfa.harvard.edu/simbad/sim-tap/sync"]
RADIUS_ARCSEC = 3.0


def query(ra, dec):
    q = (f"SELECT main_id, otype, ra, dec, nbref, DISTANCE(POINT('ICRS', ra, dec), POINT('ICRS', {ra}, {dec})) * 3600 AS sep "
         f"FROM basic WHERE CONTAINS(POINT('ICRS', ra, dec), CIRCLE('ICRS', {ra}, {dec}, {RADIUS_ARCSEC / 3600})) = 1")
    for attempt in range(6):
        for url in MIRRORS:
            try:
                r = requests.post(url, data={"REQUEST": "doQuery", "LANG": "ADQL", "FORMAT": "csv", "QUERY": q}, timeout=90)
                if r.status_code == 200 and r.text.startswith("main_id"):
                    return r.text
            except requests.RequestException:
                pass
        time.sleep(20 * (attempt + 1))
    return None


def main():
    c = pd.read_csv(sys.argv[1])
    rows = []
    for i, r in enumerate(c.itertuples()):
        f = CACHE / f"{int(r.source_id)}.csv"
        if not f.exists():
            txt = query(r.ra, r.dec)
            if txt is None:
                print(f"[{i + 1}/{len(c)}] {r.source_id} failed", flush=True); continue
            f.write_text(txt); time.sleep(0.3)
        d = pd.read_csv(f)
        if d.empty:
            rows.append(dict(source_id=r.source_id, simbad_n=0, simbad_id="", simbad_otype="", simbad_sep=float("nan"), simbad_nbref=0))
        else:
            d = d.sort_values("sep").iloc[0]
            rows.append(dict(source_id=r.source_id, simbad_n=len(pd.read_csv(f)), simbad_id=d.main_id, simbad_otype=d.otype,
                             simbad_sep=d.sep, simbad_nbref=d.nbref))
        if (i + 1) % 100 == 0: print(f"[{i + 1}/{len(c)}]", flush=True)
    o = pd.DataFrame(rows); o.to_parquet(sys.argv[2])
    print(o.simbad_otype.replace("", "(none)").value_counts().head(25).to_string())


if __name__ == "__main__":
    main()
