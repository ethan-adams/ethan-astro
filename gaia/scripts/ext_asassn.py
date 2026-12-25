"""Independent check of Gaia DR4 microlensing survivors against ASAS-SN light curves.

Data sources (both free, anonymous, no login):
  * ASAS-SN Sky Patrol V3 (https://asassn-v3.ifa.hawaii.edu, API 3.1). Sky Patrol V2
    (pyasassn) was retired on 2026-12-01; its server now only returns a retirement notice.
    Lookups go Gaia DR4 source_id -> V3 star_id (epoch-corrected crossmatch), with a 5"
    cone search fallback. Light curves are pinned to one release (SERVE_ID) so reruns read
    identical data.
  * ASAS-SN Variable Stars Database (https://asas-sn.osu.edu/variables), HTML cone search
    (its CSV export ignores the cone), parsed for the nearest known variable.

Every download is cached raw under data/ext/asassn/ and treated as untrusted: parsed only
as CSV / JSON / regex over HTML, never executed. Run under `python -I`.

Method, per candidate brighter than G = 17.5:
  * keep ASAS-SN rows that pass the website's default quality mask (0x617), use fluxes (so
    nondetections of faint stars still count), bin to one point per night per band, and
    normalise each band by its median outside the event window |t - t0| <= 2 tE;
  * per-band noise = robust scatter of the nightly baseline bins (includes systematics);
  * fit y = 1 + offset_band + s * g(t), with g(t) = fs * (A(u(t)) - 1) the Gaia model's
    fractional brightening. s = 1 means ASAS-SN sees exactly the Gaia bump; ASAS-SN blending
    (neighbour light in its ~16" aperture) lowers the expected value to s_exp = 1 - crowding;
  * outside the window, average the nightly bins in chunks of about tE and look for
    repeat brightenings and for strong variability (microlensing does not repeat).

Verdicts: confirms / consistent / contradicts / no_data (rules in `verdict`).

    uv run python -I gaia/scripts/ext_asassn.py            # fetch (cached) + analyse + plot
    uv run python -I gaia/scripts/ext_asassn.py --offline  # cached data only
"""
from __future__ import annotations

import argparse
import html
import json
import re
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
SURV = ROOT / "data" / "ml_survivors.csv"
CACHE = ROOT / "data" / "ext" / "asassn"
OUT_PQ = ROOT / "data" / "ext" / "asassn_survivors.parquet"
OUT_PNG = ROOT / "data" / "ext" / "asassn_survivors.png"

API = "https://asassn-v3.ifa.hawaii.edu/v3"
SERVE_ID = "59a069d24cd114b7"  # Sky Patrol V3 stars release 85548276addd484b, read 2026-12-23
VARDB = "https://asas-sn.osu.edu/variables"
UA = {"User-Agent": "ethan-astro-research/0.1 (python-requests)"}
GMAX = 17.5
QMASK = 0x617          # website default: bad pixel, saturated, image not good, negative pixel, poor WCS, poor ZP fit
VAR_MATCH_ARCSEC = 10.0
V3_GAP = 2.2           # seconds between Sky Patrol requests (anonymous limit 30/min)
OSU_GAP = 6.0

_last = {"v3": 0.0, "osu": 0.0}
_quota = {"hit": False}  # once the daily allowance is spent, treat the rest of the run as offline (cache only)


# ---------------------------------------------------------------- fetching (cached)

def _get(url: str, path: Path, kind: str, offline: bool, params=None) -> tuple[int, bytes | None]:
    """GET once and cache the body (and status) on disk; later calls read the cache."""
    meta = path.with_suffix(path.suffix + ".status")
    if path.exists() and meta.exists():
        return int(meta.read_text().strip()), path.read_bytes()
    if offline or _quota["hit"]:
        return -1, None
    import requests
    for attempt in range(4):
        wait = (V3_GAP if kind == "v3" else OSU_GAP) - (time.time() - _last[kind])
        if wait > 0:
            time.sleep(wait)
        _last[kind] = time.time()
        r = requests.get(url, params=params, headers={**UA, "Accept-Encoding": "gzip"}, timeout=120)
        if r.status_code == 429 and "daily_quota" in r.text:
            _quota["hit"] = True
            print("ASAS-SN daily allowance reached; remaining stars use cached data only", flush=True)
            return -1, None
        if r.status_code in (429, 500, 502, 503, 504) and attempt < 3:
            time.sleep(min(float(r.headers.get("Retry-After", 30) or 30), 120) * (attempt + 1))
            continue
        break
    if r.status_code >= 500:  # server trouble after retries: leave uncached (star reads as no_data), retry next run
        print(f"ASAS-SN HTTP {r.status_code}, skipping {url}", flush=True)
        return -1, None
    if r.status_code not in (200, 404):
        raise RuntimeError(f"HTTP {r.status_code} for {url}: {r.text[:200]}")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(r.content)
    meta.write_text(str(r.status_code))
    return r.status_code, r.content


def fetch_star(sid: int, ra: float, dec: float, offline: bool) -> dict:
    """Gaia DR4 id -> V3 star (summary + reduced light curve) and the nearest known variable."""
    d = CACHE / str(sid)
    out = {"star_id": None, "match": "none", "summary": None, "lc_path": None, "var_html": None}
    st, body = _get(f"{API}/r/{SERVE_ID}/stars/gaia/dr4/{sid}", d / "gaia_lookup.json", "v3", offline)
    star = None
    if st == 200:
        m = json.loads(body).get("matches") or []
        if m:
            star, out["match"] = m[0], "gaia_dr4:" + str(m[0].get("quality"))
    if star is None and st != -1:
        st, body = _get(f"{API}/r/{SERVE_ID}/stars/cone", d / "cone5.json", "v3", offline,
                        params={"ra": f"{ra:.7f}", "dec": f"{dec:.7f}", "r": "5"})
        rows = json.loads(body).get("rows") or [] if st == 200 else []
        if rows:
            star = min(rows, key=lambda r: r["sep_arcsec"])
            out["match"] = f"cone:{star['sep_arcsec']:.1f}arcsec"
    if star is not None:
        out["star_id"] = int(star["star_id"])
        st, body = _get(f"{API}/r/{SERVE_ID}/stars/{out['star_id']}", d / "summary.json", "v3", offline)
        if st == 200:
            out["summary"] = json.loads(body)
        st, _ = _get(f"{API}/r/{SERVE_ID}/stars/{out['star_id']}/lc", d / "lc.csv", "v3", offline,
                     params={"format": "csv"})
        if st == 200:
            out["lc_path"] = d / "lc.csv"
    st, body = _get(VARDB, d / "vardb.html", "osu", offline,
                    params={"ra": f"{ra:.6f}", "dec": f"{dec:.6f}", "radius": "0.25"})  # arcmin
    if st == 200:
        out["var_html"] = body.decode("utf-8", "replace")
    return out


# ---------------------------------------------------------------- parsing

def read_lc(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path, comment="#", dtype={"camera": str, "field": str, "band": str})
    need = {"bjd", "flux", "flux_err", "quality", "band"}
    if not need.issubset(df.columns):
        raise ValueError(f"unexpected columns in {path}")
    df = df[["bjd", "flux", "flux_err", "mag", "quality", "detected", "camera", "band"]].copy()
    for c in ("bjd", "flux", "flux_err", "mag"):
        df[c] = pd.to_numeric(df[c], errors="coerce")
    df["quality"] = pd.to_numeric(df["quality"], errors="coerce").fillna(-1).astype(np.int64)
    df["mjd"] = df["bjd"] - 2400000.5
    return df


def parse_vardb(text: str | None) -> list[dict]:
    if not text:
        return []
    m = re.search(r"<tbody>(.*?)</tbody>", text, flags=re.S)
    if not m:
        return []
    out = []
    for tr in re.findall(r"<tr>(.*?)</tr>", m.group(1), flags=re.S):
        cells = [html.unescape(re.sub(r"<[^>]+>", "", c)).strip() for c in re.findall(r"<td[^>]*>(.*?)</td>", tr, flags=re.S)]
        if len(cells) < 9:
            continue
        try:
            out.append(dict(name=cells[0], other=cells[1], sep=float(cells[4]), vmag=_f(cells[5]),
                            amp=_f(cells[6]), period=cells[7], vclass=cells[8]))
        except ValueError:
            continue
    return sorted(out, key=lambda r: r["sep"])


def _f(s):
    try:
        return float(s)
    except ValueError:
        return np.nan


# ---------------------------------------------------------------- analysis

def magnification(u):
    u = np.abs(u)
    return (u * u + 2) / (u * np.sqrt(u * u + 4))


G_CAP = 3.0  # cap the model's fractional brightening (u0 -> 0 fits spike without limit)


def model_g(x, u0, fs):
    """Gaia model fractional brightening fs * (A - 1) at x = (t - t0) / tE, capped at G_CAP."""
    return np.minimum(fs * (magnification(np.hypot(max(u0, 1e-4), x)) - 1), G_CAP)


def event_halfwidth(u0, fs, frac=0.1):
    """Half-width in tE where the model brightening drops to `frac` of its peak (at least 2)."""
    x = np.linspace(0, 60, 6001)
    g = model_g(x, u0, fs)
    below = np.nonzero(g <= frac * g[0])[0]
    return float(max(2.0, x[below[0]] if len(below) else x[-1]))


def nightly(df: pd.DataFrame) -> pd.DataFrame:
    """One point per (band, night): median flux, mean time, count, median formal error."""
    df = df.assign(night=np.floor(df["mjd"]).astype(np.int64))
    g = df.groupby(["band", "night"], sort=True)
    return g.agg(t=("mjd", "mean"), f=("flux", "median"), fe=("flux_err", "median"), n=("flux", "size")).reset_index()


def robust_sigma(x):
    x = np.asarray(x, float)
    return 1.4826 * np.median(np.abs(x - np.median(x))) if len(x) else np.nan


def analyse(row, lc: pd.DataFrame | None, crowd_pct: float) -> dict:
    t0, tE, u0, fs = float(row.t0_mjd), float(row.tE), float(row.u0), float(row.fs_g)
    g_peak = model_g(0.0, u0, fs)
    s_exp = max(0.05, 1 - (crowd_pct if np.isfinite(crowd_pct) else 0) / 100)
    res = dict(exp_frac_peak=g_peak, exp_dmag_peak=-2.5 * np.log10(1 + g_peak) if g_peak > -1 else np.nan,
               crowd_pct=crowd_pct, s_exp=s_exp)
    if lc is None or len(lc) == 0:
        return res | dict(n_good=0)
    ok = ((lc["quality"] & QMASK) == 0) & np.isfinite(lc["flux"]) & np.isfinite(lc["flux_err"]) & (lc["flux_err"] > 0)
    ok &= np.isfinite(lc["mjd"])
    d = lc[ok]
    res |= dict(n_raw=int(len(lc)), n_good=int(len(d)), frac_saturated=float(((lc["quality"] & 2) > 0).mean()),
                mjd_first=float(d["mjd"].min()) if len(d) else np.nan, mjd_last=float(d["mjd"].max()) if len(d) else np.nan,
                n_pts_window=int((np.abs(d["mjd"] - t0) <= 2 * tE).sum()),
                frac_detected=float(d["detected"].mean()) if len(d) else np.nan,
                asassn_med_mag=float(np.nanmedian(d.loc[d["detected"] == 1, "mag"])) if (d["detected"] == 1).any() else np.nan)
    nb = nightly(d) if len(d) else pd.DataFrame(columns=["band", "night", "t", "f", "fe", "n"])
    nb["x"] = (nb["t"] - t0) / tE
    # "event" window for baseline and repeat logic: t0 +/- 2 tE, widened to where the model's brightening
    # falls to 10% of peak (large-u0, large-fs fits have wings far beyond 2 tE)
    xe = event_halfwidth(u0, fs)
    res["x_event"] = xe
    nb["win2"] = np.abs(nb["x"]) <= 2
    nb["win"] = np.abs(nb["x"]) <= xe
    # per-band normalisation by the baseline median; drop bands without a usable baseline
    # a band with no baseline (all inside the event window) is normalised by its own median: its level is
    # then free (the per-band offset in the fit absorbs it) and only its shape constrains the bump
    parts = []
    for b, sub in nb.groupby("band"):
        if len(sub) < 10:
            continue
        has_base = (~sub["win"]).sum() >= 10
        ref = sub[~sub["win"]] if has_base else sub
        f0 = np.median(ref["f"])
        if not np.isfinite(f0) or f0 <= 0:
            continue
        y = sub["f"] / f0
        sig = robust_sigma(y[~sub["win"]] if has_base else y)
        floor = np.median(sub["fe"] / f0 / np.sqrt(sub["n"]))
        parts.append(sub.assign(y=y, sig=max(sig, floor), excess=sig / floor if floor > 0 else np.nan, f0=f0,
                                has_base=has_base))
    if not parts:
        return res | dict(n_nights=int(len(nb)), n_nights_window=int(nb["win"].sum()))
    nb = pd.concat(parts, ignore_index=True)
    nb["g"] = model_g(nb["x"].to_numpy(), u0, fs)
    win = nb["win2"].to_numpy()
    z = ((nb["y"] - 1) / nb["sig"]).to_numpy()
    res |= dict(n_nights=int(len(nb)), n_nights_window=int(win.sum()),
                n_nights_peak=int((np.abs(nb["x"]) <= 0.5).sum()),
                n_nights_halfmax=
                int((model_g(nb["x"].to_numpy(), u0, fs) >= 0.5 * g_peak).sum()) if g_peak > 0 else 0,
                bands=",".join(sorted(nb["band"].unique())),
                base_sigma=float(np.median(nb.groupby("band")["sig"].first())),
                excess_scatter=float(np.nanmax(nb.groupby("band")["excess"].first())))
    if win.any():
        yw = nb.loc[win, "y"]
        res |= dict(med_win_frac=float(np.median(yw) - 1),
                    med_win_dmag=float(-2.5 * np.log10(np.median(yw))) if np.median(yw) > 0 else np.nan,
                    n_bright3_win=int((z[win] > 3).sum()),
                    frac_bright3_win=float((z[win] > 3).mean()))
    base = (~nb["win"] & nb["has_base"]).to_numpy()
    res["frac_bright3_base"] = float((z[base] > 3).mean()) if base.any() else np.nan

    # matched filter: y = 1 + offset_band + s * g(t)
    bands = sorted(nb["band"].unique())
    X = np.column_stack([(nb["band"] == b).to_numpy(float) for b in bands] + [nb["g"].to_numpy()])
    w = 1 / nb["sig"].to_numpy()
    yv = nb["y"].to_numpy() - 1
    if np.abs(nb["g"]).max() * w.max() > 0:
        beta, *_ = np.linalg.lstsq(X * w[:, None], yv * w, rcond=None)
        cov = np.linalg.pinv((X * w[:, None]).T @ (X * w[:, None]))
        r = (yv - X @ beta) * w
        chi2dof = float(r @ r / max(len(r) - X.shape[1], 1))
        ss = float(np.sqrt(cov[-1, -1]) * max(1.0, np.sqrt(chi2dof)))
        res |= dict(s_fit=float(beta[-1]), s_err=ss, s_snr=float(beta[-1] / ss), exp_snr=float(s_exp / ss),
                    s_ratio=float(beta[-1] / s_exp), fit_chi2dof=chi2dof)

    # outside the window: chunks of ~tE, looking for repeats and strong variability
    width = float(np.clip(tE, 30, 150))
    # a later brightening counts as a repeat if it is 5 sigma and at least half the predicted bump,
    # or 10% in flux for large predicted bumps (any 10% flare means a variable star)
    thr = max(min(0.5 * g_peak * s_exp, 0.10), 0.02)
    gap = max(2.0 * width, 200.0)  # bridges one seasonal gap
    edge = xe * tE + gap  # chunks near the event window: wing / shape mismatch, not a repeat
    reps, adj, chunk_rows = [], [], []
    for b, sub in nb[~nb["win"] & nb["has_base"]].groupby("band"):
        k = np.floor((sub["t"] - sub["t"].min()) / width).astype(int)
        for _, c in sub.groupby(k):
            if len(c) < 5:
                continue
            chunk_rows.append((b, float(c["t"].mean()), float(c["y"].mean() - 1), float(c["sig"].iloc[0] / np.sqrt(len(c)))))
    if chunk_rows:
        ch = pd.DataFrame(chunk_rows, columns=["band", "t", "m", "e"])
        # red-noise floor: a repeat must also stand 5x above the typical chunk-to-chunk scatter of its band
        red = ch.groupby("band")["m"].transform(robust_sigma)
        ch["e_eff"] = np.maximum(ch["e"], red)
        hot = ch[(ch["m"] > 5 * ch["e_eff"]) & (ch["m"] > thr)].copy()
        hot["dt"] = (hot["t"] - t0).abs()
        # excess chunks touching the event window, or chained to one that does, are its wings (shape mismatch)
        near = set()
        for side in (-1, 1):
            reach = edge
            for i, h in hot[np.sign(hot["t"] - t0) == side].sort_values("dt").iterrows():
                if h["dt"] < reach:
                    near.add(i)
                    reach = h["dt"] + gap
        adj = [float(h["t"]) for i, h in hot.iterrows() if i in near]
        reps = [float(h["t"]) for i, h in hot.iterrows() if i not in near]
        far = ch.drop(index=list(near))  # variability is judged away from the event and its wings
        dev = far["m"] - far.groupby("band")["m"].transform("median")
        res |= dict(n_chunks=int(len(far)), var_chi2dof=float(((dev / far["e"]) ** 2).mean()) if len(far) else np.nan,
                    var_amp=float(np.percentile(far["m"], 95) - np.percentile(far["m"], 5)) if len(far) >= 3 else np.nan)
    # merge repeats that touch each other into episodes
    reps = sorted(reps)
    episodes = 0
    for i, t in enumerate(reps):
        if i == 0 or t - reps[i - 1] > 1.5 * width:
            episodes += 1
    res |= dict(n_repeat=episodes, repeat_mjd=",".join(f"{t:.0f}" for t in reps), repeat_thr=thr,
                n_edge_excess=len(adj))
    res["_nb"] = nb
    return res


def verdict(m: dict) -> tuple[str, str]:
    """Rules, applied in order. Returns (verdict, reason)."""
    v, why = _verdict(m)
    if v == "contradicts" and m.get("s_snr", 0) >= 4 and m.get("s_ratio", 0) >= 0.3 and not why.startswith("peak"):
        why += f"; the Gaia-window bump itself is seen ({m['s_snr']:.0f} sigma, s/s_exp {m['s_ratio']:.2f})"
    return v, why


def _verdict(m: dict) -> tuple[str, str]:
    if m.get("vclass"):
        return "contradicts", f"known ASAS-SN variable {m['vname']} class {m['vclass']} at {m['vsep']:.1f}\""
    if not m.get("star_id") or m.get("n_nights", 0) < 20 or not np.isfinite(m.get("s_err", np.nan)):
        why = "no V3 star" if not m.get("star_id") else f"{m.get('n_good', 0)} good points"
        return "no_data", why
    if m.get("frac_saturated", 0) > 0.5:
        return "no_data", f"saturated in ASAS-SN ({100 * m['frac_saturated']:.0f}% of rows)"
    if m.get("crowd_pct", 0) >= 70:
        return "no_data", f"blended: {m['crowd_pct']:.0f}% of ASAS-SN aperture flux is from neighbours"
    if m.get("n_repeat", 0) >= 1:
        return "contradicts", f"{m['n_repeat']} brightening episode(s) outside window (MJD {m['repeat_mjd'].split(',')[0]})"
    amp = m.get("var_amp", np.nan)
    if m.get("var_chi2dof", 0) > 15 and amp > max(0.05, 0.3 * m["exp_frac_peak"] * m["s_exp"]):
        return "contradicts", f"strong variability outside window (chunk chi2/dof {m['var_chi2dof']:.0f}, range {amp:.2f})"
    if m["exp_snr"] >= 5 and m["s_ratio"] < 0.3 and m.get("n_nights_halfmax", 0) >= 3:
        return "contradicts", (f"peak covered, bump should be {m['exp_snr']:.0f} sigma, seen s/s_exp = {m['s_ratio']:.2f}"
                               f" +/- {m['s_err'] / m['s_exp']:.2f}")
    if m["exp_snr"] >= 5 and m["s_ratio"] < 0.3:
        return "consistent", (f"model peak falls between ASAS-SN nights ({m.get('n_nights_halfmax', 0)} at half max); "
                              f"wings show s/s_exp = {m['s_ratio']:.2f} +/- {m['s_err'] / m['s_exp']:.2f}")
    if m.get("n_edge_excess", 0) and m["s_snr"] >= 4:
        return "consistent", (f"bump seen ({m['s_snr']:.1f} sigma, s/s_exp = {m['s_ratio']:.2f}) but brightening runs "
                              "past the model window: shape mismatch")
    wander = m.get("var_amp", 0) > m["exp_frac_peak"] * m["s_exp"]
    if m["s_snr"] >= 4 and wander:
        return "consistent", (f"bump seen ({m['s_snr']:.1f} sigma, s/s_exp = {m['s_ratio']:.2f}) but the baseline wanders "
                              f"as much ({m['var_amp']:.2f} vs predicted {m['exp_frac_peak'] * m['s_exp']:.2f})")
    if m["s_snr"] >= 4 and 0.3 <= m["s_ratio"] <= 5 and m.get("n_bright3_win", 0) >= 2:
        return "confirms", f"bump seen at {m['s_snr']:.1f} sigma, s/s_exp = {m['s_ratio']:.2f}, {m['n_bright3_win']} nights >3 sigma"
    if m["exp_snr"] < 3:
        return "consistent", f"flat, no repeat; bump below ASAS-SN reach (expected {m['exp_snr']:.1f} sigma)"
    return "consistent", f"flat, no repeat; s/s_exp = {m['s_ratio']:.2f} +/- {m['s_err'] / m['s_exp']:.2f} (expected {m['exp_snr']:.1f} sigma)"


# ---------------------------------------------------------------- plot

def plot(rows: list[dict], surv: pd.DataFrame, path: Path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    n = len(rows)
    ncol = 5
    nrow = int(np.ceil(n / ncol))
    fig, axes = plt.subplots(nrow, ncol, figsize=(4.2 * ncol, 2.9 * nrow), squeeze=False)
    colors = {"confirms": "#1a7f37", "consistent": "#57606a", "contradicts": "#cf222e", "no_data": "#9a6700"}
    for ax, m in zip(axes.flat, rows):
        r = surv.loc[surv.source_id == m["source_id"]].iloc[0]
        nb = m.get("_nb")
        xe = m.get("x_event", 2.0)
        if xe > 2:
            ax.axvspan(r.t0_mjd - xe * r.tE, r.t0_mjd + xe * r.tE, color="#f3f3f3", zorder=0)
        ax.axvspan(r.t0_mjd - 2 * r.tE, r.t0_mjd + 2 * r.tE, color="#fff1c2", zorder=0)
        ax.axvline(r.t0_mjd, color="#d4a72c", lw=0.8, zorder=1)
        ax.axvspan(56860, 58850, ymin=0, ymax=0.03, color="#0969da", alpha=0.5)  # Gaia DR4 span
        if nb is not None and len(nb):
            for b, c in (("V", "#8250df"), ("g", "#1f6feb")):
                s = nb[nb["band"] == b]
                if len(s):
                    yy = np.where(s["y"] > 0.05, s["y"], 0.05)
                    ax.plot(s["t"], -2.5 * np.log10(yy), ".", ms=1.6, color=c, alpha=0.6, label=b, zorder=2)
            # Gaia model, scaled by the ASAS-SN blending expectation
            tt = np.linspace(r.t0_mjd - 1.2 * xe * r.tE, r.t0_mjd + 1.2 * xe * r.tE, 600)
            gg = model_g((tt - r.t0_mjd) / r.tE, r.u0, r.fs_g)
            ax.plot(tt, -2.5 * np.log10(np.clip(1 + m["s_exp"] * gg, 0.05, None)), "-", color="#cf222e", lw=0.9, zorder=3)
            sig = m.get("base_sigma", 0.1)
            lo = min(-2.5 * np.log10(1 + max(m["s_exp"] * m["exp_frac_peak"], 0)) - 0.05, -4 * sig)
            ax.set_ylim(5 * sig + 0.02, lo)  # inverted: brighter is up
            ax.set_xlim(56000, 61400)
        else:
            ax.text(0.5, 0.5, m.get("why", "no data"), transform=ax.transAxes, ha="center", va="center", fontsize=8)
            ax.invert_yaxis()
        ax.set_title(f"{m['source_id']}  G={r.phot_g_mean_mag:.1f}\n{m['verdict']}", fontsize=8,
                     color=colors[m["verdict"]])
        ax.tick_params(labelsize=6)
        ax.text(0.01, 0.02, m.get("why", "")[:70], transform=ax.transAxes, fontsize=5, color="#24292f", va="bottom")
    for ax in axes.flat[n:]:
        ax.axis("off")
    fig.suptitle("ASAS-SN Sky Patrol V3 nightly bins (Δmag vs baseline; V purple, g blue). Yellow: t0 ± 2 tE; grey: model wings to 10% of peak. "
                 "Red: Gaia model × ASAS-SN blend factor", fontsize=10)
    fig.tight_layout(rect=(0, 0, 1, 0.985))
    fig.savefig(path, dpi=110)
    plt.close(fig)


# ---------------------------------------------------------------- main

def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--offline", action="store_true", help="use cached downloads only")
    args = ap.parse_args(argv)
    if not sys.flags.isolated:
        print("warning: run with python -I (downloads are untrusted)", file=sys.stderr)
    surv = pd.read_csv(SURV)
    cand = surv[surv.phot_g_mean_mag < GMAX].sort_values("source_id").reset_index(drop=True)
    print(f"{len(cand)} of {len(surv)} survivors brighter than G={GMAX}")
    CACHE.mkdir(parents=True, exist_ok=True)
    rows = []
    for i, r in cand.iterrows():
        sid = int(r.source_id)
        f = fetch_star(sid, float(r.ra), float(r.dec), args.offline)
        lc = read_lc(f["lc_path"]) if f["lc_path"] else None
        crowd = np.nan
        if f["summary"]:
            for a in (f["summary"].get("crowding") or {}).get("apertures") or []:
                if a.get("radius_pix") == f["summary"].get("default_aperture"):
                    crowd = float(a.get("percent", np.nan))
        m = dict(source_id=sid, G=float(r.phot_g_mean_mag), t0_mjd=float(r.t0_mjd), tE=float(r.tE), u0=float(r.u0),
                 fs_g=float(r.fs_g), star_id=f["star_id"], match=f["match"])
        m |= analyse(r, lc, crowd)
        var = [v for v in parse_vardb(f["var_html"]) if v["sep"] <= VAR_MATCH_ARCSEC]
        m |= dict(vname=var[0]["name"] if var else "", vclass=var[0]["vclass"] if var else "",
                  vsep=var[0]["sep"] if var else np.nan, vperiod=var[0]["period"] if var else "",
                  vamp=var[0]["amp"] if var else np.nan)
        m["verdict"], m["why"] = verdict(m)
        rows.append(m)
        print(f"[{i + 1:2d}/{len(cand)}] {sid} G={r.phot_g_mean_mag:5.2f} {m['verdict']:11s} {m['why']}", flush=True)
    df = pd.DataFrame([{k: v for k, v in m.items() if not k.startswith("_")} for m in rows])
    df["serve_id"] = SERVE_ID
    df.to_parquet(OUT_PQ, index=False)
    plot(rows, surv, OUT_PNG)
    print(df["verdict"].value_counts().to_string())
    print(f"wrote {OUT_PQ.relative_to(ROOT)} and {OUT_PNG.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
