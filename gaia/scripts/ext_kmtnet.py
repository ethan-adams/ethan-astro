"""Match candidates against KMTNet event lists (2015-2019; listpage.dat per season, cached under
data/ext/kmtnet/). KMTNet watches the bulge and the inner Galactic disk from three southern sites,
covering more sky than OGLE, so a bulge or inner-disk candidate missing here and from OGLE is
more likely new.
Usage: ext_kmtnet.py candidates.csv out.parquet   (candidates need source_id, ra, dec, t0_mjd)"""
import sys, time
from pathlib import Path
import numpy as np, pandas as pd, requests

ROOT = Path(__file__).resolve().parents[2]
CACHE = ROOT / "data" / "ext" / "kmtnet"; CACHE.mkdir(parents=True, exist_ok=True)
YEARS = range(2015, 2020)
MATCH_ARCSEC = 2.0


def sexa(s, hours):
    sgn = -1 if s.strip().startswith("-") else 1
    a, b, c = (abs(float(x)) for x in s.split(":"))
    return sgn * (a + b / 60 + c / 3600) * (15 if hours else 1)


def events():
    rows = []
    for y in YEARS:
        f = CACHE / f"listpage{y}.dat"
        if not f.exists() or f.stat().st_size < 1000:
            r = requests.get(f"https://kmtnet.kasi.re.kr/~ulens/event/{y}/listpage.dat", timeout=120)
            if r.status_code != 200: print(f"KMTNet {y}: HTTP {r.status_code}"); continue
            f.write_bytes(r.content); time.sleep(1)
        for line in f.read_text(errors="ignore").splitlines():
            p = line.split()
            if len(p) < 9 or not p[0].startswith("KMT-"): continue
            try:
                rows.append(dict(kmt=p[0], ra=sexa(p[4], True), dec=sexa(p[5], False), t0_mjd=float(p[6]) + 2450000 - 2400000.5,
                                 tE=float(p[7]), other=" ".join(p[14:])))
            except ValueError:
                pass
    return pd.DataFrame(rows)


def main():
    c = pd.read_csv(sys.argv[1])
    e = events()
    print(f"KMTNet events {YEARS.start}-{YEARS.stop - 1}: {len(e)}")
    er, ed = np.radians(e.ra.values), np.radians(e.dec.values)
    out = []
    for r in c.itertuples():
        a, d = np.radians(r.ra), np.radians(r.dec)
        s = np.degrees(np.arccos(np.clip(np.sin(d) * np.sin(ed) + np.cos(d) * np.cos(ed) * np.cos(er - a), -1, 1))) * 3600
        i = int(np.argmin(s)); hit = s[i] < MATCH_ARCSEC
        out.append(dict(source_id=r.source_id, kmt=e.kmt[i] if hit else "", kmt_sep=s[i],
                        kmt_dt0=(e.t0_mjd[i] - r.t0_mjd) if hit else np.nan, n_kmt_10arcmin=int((s < 600).sum())))
    o = pd.DataFrame(out); o.to_parquet(sys.argv[2])
    print(f"{(o.kmt != '').sum()} of {len(o)} matched within {MATCH_ARCSEC} arcsec")
    print(o[o.kmt != ""].to_string(index=False))


if __name__ == "__main__":
    main()
