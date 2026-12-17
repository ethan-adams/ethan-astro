"""Lane 1 probe, step 3a: TESS light curves for the brightest strong-subset candidates.

Strong subset = mod_min_mass_ratio_three_sigma > 1. Walk it from brightest G down, keep
the first N (default 20) that have a TESS light curve product at MAST, preferring
SPOC 2-min > TESS-SPOC FFI > QLP FFI, at most MAX_SECTORS sectors each.

Disk is nearly full, so each FITS file is read, reduced to arrays, saved as one small
data/lane1/tess/<source_id>.npz per star, and the raw FITS is deleted at once.
Writes data/lane1/tess_manifest.csv (what was searched, found, downloaded, bytes).

Run: PYTHONPATH=. uv run python scripts/lane1_tess.py [N]
"""
from __future__ import annotations

import shutil
import sys
import time
from pathlib import Path

import astropy.units as u
import lightkurve as lk
import numpy as np
import pandas as pd
from astropy.coordinates import SkyCoord

ROOT = Path(__file__).resolve().parents[1]
D = ROOT / "data" / "lane1"
OUTD = D / "tess"
TMP = D / "tmp_fits"
OUTD.mkdir(parents=True, exist_ok=True)

AUTHOR_PREF = ["SPOC", "TESS-SPOC", "QLP"]
MAX_SECTORS = 3
BYTE_BUDGET = 900e6  # stay under 1 GB total
RADIUS = 10 * u.arcsec


def pick_products(sr: lk.SearchResult, target_dist: float | None):
    t = sr.table.to_pandas()
    t["idx"] = range(len(t))
    # nearest TIC target only (avoid neighbours)
    if "distance" in t:
        dmin = t["distance"].min()
        t = t[t["distance"] <= dmin + 0.5]
    for author in AUTHOR_PREF:
        sub = t[t["author"] == author]
        if author == "SPOC":
            sub = sub[sub["exptime"] <= 120]
        if len(sub):
            sub = sub.sort_values("mission").drop_duplicates("mission")
            return author, sr[list(sub["idx"][:MAX_SECTORS])]
    return None, None


def reduce_lc(lc, author: str) -> dict:
    if author == "QLP":
        col = "sap_flux" if "sap_flux" in lc.colnames else "flux"
    else:
        col = "pdcsap_flux"
    f = np.asarray(lc[col].value, float)
    fe = np.asarray(lc["flux_err"].value, float) if "flux_err" in lc.colnames else np.full_like(f, np.nan)
    tt = np.asarray(lc.time.value, float)
    ok = np.isfinite(tt) & np.isfinite(f) & (f > 0)
    med = np.nanmedian(f[ok])
    return dict(
        time=tt[ok],
        flux=f[ok] / med,
        flux_err=fe[ok] / med,
        sector=np.full(ok.sum(), int(lc.meta.get("SECTOR", -1))),
        crowdsap=float(lc.meta.get("CROWDSAP", np.nan) or np.nan),
        col=col,
    )


def main(n_want: int = 20) -> None:
    df = pd.read_parquet(D / "cc_full.parquet")
    strong = df[df.mod_min_mass_ratio_three_sigma > 1].sort_values("phot_g_mean_mag")
    print("strong subset:", len(strong))
    rows, used_bytes, n_ok = [], 0.0, 0
    for r in strong.itertuples():
        if n_ok >= n_want or used_bytes > BYTE_BUDGET:
            break
        out = OUTD / f"{r.source_id}.npz"
        rec = dict(source_id=r.source_id, G=r.phot_g_mean_mag, author=None, n_sectors=0, bytes=0, note="")
        if out.exists():
            z = np.load(out, allow_pickle=True)
            rec.update(author=str(z["author"]), n_sectors=len(np.unique(z["sector"])), note="cached")
            rows.append(rec)
            n_ok += 1
            continue
        c = SkyCoord(r.ra * u.deg, r.dec * u.deg)
        for attempt in range(3):
            try:
                sr = lk.search_lightcurve(c, radius=RADIUS)
                break
            except Exception as ex:
                print("search failed", r.source_id, ex)
                time.sleep(5)
        else:
            rec["note"] = "search failed"
            rows.append(rec)
            continue
        author, prods = pick_products(sr, None)
        if author is None:
            rec["note"] = f"no SPOC/TESS-SPOC/QLP product ({len(sr)} other rows)"
            rows.append(rec)
            print(r.source_id, rec["note"])
            continue
        parts = []
        TMP.mkdir(exist_ok=True)
        for i in range(len(prods)):
            try:
                lc = prods[i].download(download_dir=str(TMP), quality_bitmask="default")
            except Exception as ex:
                print("download failed", r.source_id, ex)
                continue
            if lc is None:
                continue
            parts.append(reduce_lc(lc, author))
        nbytes = sum(p.stat().st_size for p in TMP.rglob("*") if p.is_file())
        shutil.rmtree(TMP, ignore_errors=True)
        used_bytes += nbytes
        if not parts:
            rec["note"] = "downloads failed"
            rows.append(rec)
            continue
        np.savez_compressed(
            out,
            time=np.concatenate([p["time"] for p in parts]),
            flux=np.concatenate([p["flux"] for p in parts]),
            flux_err=np.concatenate([p["flux_err"] for p in parts]),
            sector=np.concatenate([p["sector"] for p in parts]),
            crowdsap=np.array([p["crowdsap"] for p in parts]),
            author=author,
            flux_col=parts[0]["col"],
        )
        rec.update(author=author, n_sectors=len(parts), bytes=nbytes)
        rows.append(rec)
        n_ok += 1
        print(f"{n_ok:2d} {r.source_id} G={r.phot_g_mean_mag:.2f} {author} x{len(parts)} {nbytes/1e6:.1f} MB (total {used_bytes/1e6:.0f} MB)")
    man = pd.DataFrame(rows)
    man.to_csv(D / "tess_manifest.csv", index=False)
    print("kept", n_ok, "stars; downloaded", f"{used_bytes/1e6:.0f} MB")


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 20)
