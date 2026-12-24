"""Match candidates against OGLE-IV Early Warning System events (2014-2019, the Gaia DR4 span).
OGLE watches the Galactic bulge nightly and publishes every microlensing event it finds, so for a
bulge candidate: a match means the event is real but already known; no match while OGLE covers the
star means the Gaia bump is probably an artifact. Pages are cached under data/ext/ogle/.
Usage: ext_ogle.py candidates.csv out.parquet   (candidates need source_id, ra, dec, t0_mjd)"""
import re, sys, time
from pathlib import Path
import numpy as np, pandas as pd, requests

ROOT = Path(__file__).resolve().parents[2]
CACHE = ROOT / "data" / "ext" / "ogle"; CACHE.mkdir(parents=True, exist_ok=True)
YEARS = range(2014, 2020)
ROW = re.compile(r'TARGET="event">(\d{4}-BLG-\d{4})</A>\s*<TD>(\S+)\s*<TD[^>]*>\s*\d+\s*<TD>([\d:.]+)\s*<TD>([-+\d:.]+)\s*<TD>([\d.]+)\s*<TD>[^<]*<TD>([\d.]+)\s*<TD>([-\d.]+)')
MATCH_ARCSEC = 2.0


def sexa(s, hours):
    sgn = -1 if s.strip().startswith("-") else 1
    a, b, c = (abs(float(x)) for x in s.split(":"))
    return sgn * (a + b / 60 + c / 3600) * (15 if hours else 1)


def events():
    rows = []
    for y in YEARS:
        f = CACHE / f"ews{y}.html"
        if not f.exists() or f.stat().st_size < 10000:
            f.write_bytes(requests.get(f"https://ogle.astrouw.edu.pl/ogle4/ews/{y}/ews.html", timeout=120).content); time.sleep(1)
        for m in ROW.finditer(f.read_text(errors="ignore")):
            name, field, ra, dec, hjd, tau, umin = m.groups()
            rows.append(dict(ogle=f"OGLE-{name}", ra=sexa(ra, True), dec=sexa(dec, False), t0_mjd=float(hjd) - 2400000.5, tE=float(tau), u0=float(umin)))
    return pd.DataFrame(rows)


def main():
    c = pd.read_csv(sys.argv[1])
    e = events()
    print(f"OGLE events {YEARS.start}-{YEARS.stop - 1}: {len(e)}")
    er, ed = np.radians(e.ra.values), np.radians(e.dec.values)
    out = []
    for r in c.itertuples():
        a, d = np.radians(r.ra), np.radians(r.dec)
        s = np.degrees(np.arccos(np.clip(np.sin(d) * np.sin(ed) + np.cos(d) * np.cos(ed) * np.cos(er - a), -1, 1))) * 3600
        i = int(np.argmin(s))
        hit = s[i] < MATCH_ARCSEC
        out.append(dict(source_id=r.source_id, ogle=e.ogle[i] if hit else "", ogle_sep=s[i], ogle_dt0=(e.t0_mjd[i] - r.t0_mjd) if hit else np.nan,
                        ogle_tE=e.tE[i] if hit else np.nan, n_ogle_10arcmin=int((s < 600).sum())))
    o = pd.DataFrame(out); o.to_parquet(sys.argv[2])
    print(f"{(o.ogle != '').sum()} of {len(o)} matched within {MATCH_ARCSEC} arcsec")
    print(o[o.ogle != ""].to_string(index=False))


if __name__ == "__main__":
    main()
