"""Stream Gaia DR4 bulk epoch-photometry files and search every star for microlensing.

For each file: download it, screen every star with the fast first pass (parallax.mlsearch),
keep the stars that also pass the cheap shape cut (mlsearch.cheap) and fit a Paczynski
model to those (G band, with blending), save those stars'
features, fit and full light curves (all bands), then delete the file. Nothing large stays
on disk, and finished files are skipped, so the scan can stop and resume at any time.

    uv run python -I gaia/scripts/ml_scan.py LIST.txt [--workers 4]

LIST.txt has one bulk file path per line (as in data/ep_index.parquet). Output per file:
data/ml_scan/<file>.cand.parquet (one row per candidate) and .lc.parquet (their light curves),
plus a line in data/ml_scan/_stats.csv.
"""
from __future__ import annotations

import argparse, os, sys, time
from multiprocessing import Pool
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import numpy as np, pandas as pd, pyarrow.parquet as pq, requests
from parallax import microlens, mlsearch

BASE = "https://cdn.gea.esac.esa.int/Gaia/gdr4/Photometry/EpochPhotometry/"
OUT = ROOT.parent / "data" / "ml_scan"
TMP = ROOT.parent / "data" / "gaia_ep"
LC_COLS = ["source_id", "g_obs_time", "g_flux", "g_flux_error", "bp_obs_time", "bp_flux", "bp_flux_error",
           "rp_obs_time", "rp_flux", "rp_flux_error"]


def stem(rel: str) -> str:
    return rel.replace("data/", "").replace("/", "__").replace(".parquet", "")


def fit_one(sub: pd.DataFrame, feat_row) -> dict:
    cols = {c: sub[c].to_numpy(float) for c in LC_COLS[1:]}
    lc = microlens.clean(microlens.from_columns(cols))
    tp = feat_row.t_peak
    t0g = tp + np.array([-60, -20, -5, 0, 5, 20, 60.0])
    microlens.BLEND = True
    f = microlens.fit(lc, bands=("g",), t0_grid=t0g, tE_grid=np.geomspace(2, 800, 15),
                      u0_grid=np.array([0.02, 0.1, 0.3, 0.6, 1.0, 1.5]))
    if not f.get("ok"):
        return {}
    cov = microlens.coverage(lc, f["t0"], f["tE"])
    # achromaticity: refit BP and RP with the G event shape; their magnification must agree
    chroma = {}
    for b in ("bp", "rp"):
        t, fl, e = lc[b]
        if len(t) >= 10:
            A = microlens.magnification(np.hypot(f["u0"], (t - f["t0"]) / f["tE"]))
            Fs, Fb, c = microlens._linear(A, fl, e)
            w = 1 / e**2
            c0 = float((w * (fl - (w * fl).sum() / w.sum()) ** 2).sum())
            chroma[b] = (float(Fs / (Fs + Fb)) if Fs + Fb != 0 else np.nan, c0 - c, c / max(len(t) - 2, 1))
    return dict(t0=f["t0"], u0=f["u0"], tE=f["tE"], fs_g=f["fs"].get("g", np.nan), chi2_dof=f["chi2_dof"],
                dchi2=f["dchi2"], n_fit=f["n"], cov_rise=cov["rise"], cov_peak=cov["peak"], cov_fall=cov["fall"],
                fs_bp=chroma.get("bp", (np.nan,) * 3)[0], dchi2_bp=chroma.get("bp", (np.nan,) * 3)[1],
                chi2dof_bp=chroma.get("bp", (np.nan,) * 3)[2],
                fs_rp=chroma.get("rp", (np.nan,) * 3)[0], dchi2_rp=chroma.get("rp", (np.nan,) * 3)[1],
                chi2dof_rp=chroma.get("rp", (np.nan,) * 3)[2])


def process(rel: str) -> str:
    s = stem(rel)
    if (OUT / f"{s}.cand.parquet").exists():
        return f"skip {rel}"
    t_start = time.time()
    tmp = TMP / f"{s}.parquet"
    for attempt in range(6):
        try:
            with requests.get(BASE + rel, stream=True, timeout=120) as r:
                r.raise_for_status()
                t_att = time.time()
                with open(tmp, "wb") as fh:
                    for chunk in r.iter_content(1 << 22):
                        fh.write(chunk)
                        if time.time() - t_att > 240:  # stalled trickle: give up and retry
                            raise TimeoutError("download over 240 s")
            break
        except Exception as ex:
            time.sleep(5 * 2 ** attempt)
            if attempt == 5:
                return f"FAIL download {rel}: {ex}"
    t_dl = time.time() - t_start
    try:
        tb = pq.read_table(tmp, columns=LC_COLS)
        a = {c: tb.column(c).to_numpy(zero_copy_only=False) for c in LC_COLS}
        feat = mlsearch.features(a["source_id"].astype(np.int64), a["g_obs_time"].astype(float),
                                 a["g_flux"].astype(float), a["g_flux_error"].astype(float))
        first = feat[mlsearch.select(feat)].copy()
        first.to_parquet(OUT / f"{s}.first.parquet", compression="zstd")  # every first-pass survivor, features only
        sel = first[mlsearch.cheap(first)].copy()
        keep = np.isin(a["source_id"], sel.source_id.to_numpy())
        lcs = pd.DataFrame({c: a[c][keep] for c in LC_COLS})
        fits = []
        for row in sel.itertuples(index=False):
            fits.append(fit_one(lcs[lcs.source_id == row.source_id], row))
        sel = pd.concat([sel.reset_index(drop=True), pd.DataFrame(fits)], axis=1)
        sel["file"] = rel
        # keep light curves only for stars with a real signal, to bound disk use (~0.3 MB/file otherwise)
        strong = sel.source_id[sel.get("dchi2", pd.Series(dtype=float)).fillna(0) > 1000].to_numpy() if len(sel) else []
        lcs[lcs.source_id.isin(strong)].to_parquet(OUT / f"{s}.lc.parquet", compression="zstd")
        sel.to_parquet(OUT / f"{s}.cand.parquet", compression="zstd")
        n_star, n20 = len(feat), int((feat.n >= mlsearch.MIN_POINTS).sum())
    finally:
        tmp.unlink(missing_ok=True)
    line = f"{rel},{n_star},{n20},{len(sel)},{t_dl:.1f},{time.time() - t_start:.1f}\n"
    with open(OUT / "_stats.csv", "a") as fh:
        fh.write(line)
    return line.strip()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("list")
    ap.add_argument("--workers", type=int, default=4)
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    TMP.mkdir(parents=True, exist_ok=True)
    files = [l.strip() for l in open(args.list) if l.strip()]
    t0 = time.time()
    with Pool(args.workers) as pool:
        for i, msg in enumerate(pool.imap_unordered(process, files)):
            print(f"[{i + 1}/{len(files)} {time.time() - t0:.0f}s] {msg}", flush=True)


if __name__ == "__main__":
    main()
