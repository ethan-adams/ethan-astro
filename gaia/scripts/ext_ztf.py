"""Independent check of Gaia DR4 microlensing survivors against ZTF public light curves (IRSA).

For each candidate in data/ml_survivors.csv: download the ZTF g and r light curves (cached raw under
data/ext/ztf/), measure whether ZTF covers the event, whether it sees the predicted brightening, and
whether the star does anything else (microlensing never repeats). Assign one verdict:

  confirms     ZTF covers the peak and sees a brightening at the right time with similar amplitude
  consistent   ZTF quiet and flat outside the event, no repeat (peak not covered, or covered but too
               shallow to test)
  contradicts  a separate brightening episode, strong ongoing variability, or ZTF covers the peak of a
               testable event and sees nothing
  no_data      too few ZTF points

Event window. The Gaia fits often sit at large u0 with a huge (unphysical) source fraction fs, so the
bump is a low-amplitude wing whose half-width is much larger than tE. The window used for verdicts is
therefore +/- 2 * t_half, where t_half is the time from t0 at which the predicted brightening (in mag)
falls to half its peak value, floored at tE. Coverage of the literal t0 +/- 2 tE window is reported too.

Usage: uv run python -I gaia/scripts/ext_ztf.py [--offline]
Downloads are untrusted data: they are only parsed as CSV with pandas, never executed.
"""
from __future__ import annotations

import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
SURV = ROOT / "data" / "ml_survivors.csv"
CACHE = ROOT / "data" / "ext" / "ztf"
OUT = ROOT / "data" / "ext" / "ztf_survivors.parquet"
FIG = ROOT / "data" / "ext" / "ztf_survivors.png"
URL = ("https://irsa.ipac.caltech.edu/cgi-bin/ZTF/nph_light_curves?POS=CIRCLE%20{ra:.7f}%20{dec:.7f}%20{rad}"
       "&BANDNAME=g,r&FORMAT=csv&BAD_CATFLAGS_MASK=32768")
WORKERS = 4
RAD = 0.0004             # deg (1.44"), primary query
RAD_WIDE = 0.0014        # deg (5"), fallback when the primary query is empty
MATCH_WIDE = 2.0         # arcsec: fallback objects must have a median position this close
BANDS = ("zg", "zr")

# rules (all in magnitudes unless stated)
MIN_POINTS = 20          # total good points for any verdict
MIN_BAND = 15            # points for a band to count
SAT_MAG = 12.5           # ZTF baseline brighter than this: saturation risk, band not trusted
COVER_MIN = 3            # points inside t0 +/- t_half (on >= 2 nights) to call the peak covered
EPISODE_DMAG = 0.15      # a separate brightening episode is >= this bright, or >= EPISODE_REL x the
EPISODE_REL = 0.7        # predicted Gaia peak if that is smaller (a repeat of the same size is just as
EPISODE_MIN = 0.08       # damning), but never below EPISODE_MIN; ...
EPISODE_Z = 5.0          # ... and this many sigma, in 10-day bin medians, ...
EPISODE_BIN = 10.0
EPISODE_BINS = 2         # ... in at least this many bins within EPISODE_SPAN days
EPISODE_SPAN = 60.0
FAINT_MAG = 19.8         # band baseline fainter than this: near the ZTF limit, scatter rule not applied
VAR_RANGE = 0.15         # 5-95% range of 20-day binned medians outside the window: ongoing variability
VAR_NOISE = 3.0          # ... and that range must also exceed this many x the point scatter (noisy bands)
EPISODE_BUFFER = 3.0     # episodes are only searched beyond t0 +/- this x t_half (event tails excluded)
VAR_EXCESS = 0.08        # intrinsic scatter beyond errors
TESTABLE_SNR = 5.0       # predicted peak brightening / noise needed to test a covered peak
CONFIRM_RATIO = 0.6      # observed / predicted in-window brightening for "confirms"
MIN_TEST_DMAG = 0.03     # predicted in-window brightening below this is untestable (ZTF systematics)
NULL_RATIO = 0.25        # below this (and covered, testable) the peak was missed


def magnification(u):
    u = np.abs(u)
    return (u * u + 2) / (u * np.sqrt(u * u + 4))


def pred_dmag(t, t0, tE, u0, fs):
    """Predicted brightening (positive = brighter, mag) of the Gaia G fit at times t."""
    A = magnification(np.hypot(u0, (np.asarray(t, float) - t0) / tE))
    with np.errstate(invalid="ignore", divide="ignore"):
        return 2.5 * np.log10(np.clip(fs * A + 1 - fs, 1e-6, None))


def t_half(t0, tE, u0, fs):
    """Days from t0 at which the predicted brightening falls to half its peak, but never less than tE
    (for small u0 the magnitude half-width of the spike is far narrower than the event)."""
    peak = pred_dmag(t0, t0, tE, u0, fs)
    dt = np.linspace(0, 50 * tE * max(1.0, u0), 20001)
    d = pred_dmag(t0 + dt, t0, tE, u0, fs)
    i = np.argmax(d <= peak / 2)
    return max(float(dt[i]) if i > 0 else float(tE), float(tE))


# ---------------------------------------------------------------- download

def fetch(row) -> str:
    st = fetch_one(row, CACHE / f"{int(row.source_id)}.csv", RAD)
    if st != "failed" and n_rows(CACHE / f"{int(row.source_id)}.csv") == 0:
        st += "+wide:" + fetch_one(row, CACHE / f"{int(row.source_id)}_wide.csv", RAD_WIDE)
    return st


def n_rows(path) -> int:
    with open(path) as f:
        return sum(1 for _ in f) - 1


def fetch_one(row, path, rad) -> str:
    import requests
    if path.exists() and path.stat().st_size > 0:
        return "cached"
    url = URL.format(ra=row.ra, dec=row.dec, rad=rad)
    for k in range(5):
        try:
            r = requests.get(url, timeout=900)
            if r.status_code == 200 and r.text.startswith("oid,"):
                tmp = path.with_suffix(".part")
                tmp.write_text(r.text)
                tmp.rename(path)
                return "ok"
            err = f"http {r.status_code}: {r.text[:80]!r}"
        except Exception as ex:  # network errors: retry with backoff
            err = repr(ex)[:120]
        time.sleep(20 * 2 ** k)
    print(f"  FAILED {int(row.source_id)}: {err}", flush=True)
    return "failed"


def fetch_all(c: pd.DataFrame):
    CACHE.mkdir(parents=True, exist_ok=True)
    with ThreadPoolExecutor(WORKERS) as ex:
        for i, (row, st) in enumerate(zip(c.itertuples(), ex.map(fetch, c.itertuples()))):
            print(f"[{i + 1}/{len(c)}] {int(row.source_id)} {st}", flush=True)


# ---------------------------------------------------------------- analysis

def read(path) -> pd.DataFrame:
    d = pd.read_csv(path, usecols=["oid", "mjd", "mag", "magerr", "catflags", "filtercode", "ra", "dec"], dtype=str)
    for k in ("mjd", "mag", "magerr", "catflags", "ra", "dec"):
        d[k] = pd.to_numeric(d[k], errors="coerce")
    return d[(d.catflags == 0) & np.isfinite(d.mag) & (d.magerr > 0) & d.filtercode.isin(BANDS)]


def load(sid, ra=None, dec=None) -> pd.DataFrame | None:
    """Good ZTF points. If the 1.44" query was empty, use the 5" fallback, keeping per band only the
    object whose median position is nearest the Gaia position and within MATCH_WIDE arcsec."""
    path = CACHE / f"{int(sid)}.csv"
    if not path.exists():
        return None
    d = read(path)
    wide = CACHE / f"{int(sid)}_wide.csv"
    if d.empty and wide.exists() and ra is not None:
        w = read(wide)
        if not w.empty:
            pos = w.groupby(["filtercode", "oid"])[["ra", "dec"]].median()
            sep = 3600 * np.hypot((pos.ra - ra) * np.cos(np.radians(dec)), pos.dec - dec)
            keep = sep[sep <= MATCH_WIDE].reset_index().sort_values(0).groupby("filtercode").head(1)
            d = w[w.oid.isin(keep.oid)]
    return d.sort_values("mjd").reset_index(drop=True)


def normalise(d: pd.DataFrame, out_mask: np.ndarray) -> pd.DataFrame:
    """Per band, put every ZTF object id (field/ccd) on the zero point of the largest one, using
    medians outside the event window. Ids with too few outside points are dropped."""
    parts = []
    for b in BANDS:
        db = d[d.filtercode == b].copy()
        if db.empty:
            continue
        ob = out_mask[db.index]
        counts = db[ob].groupby("oid").size()
        if counts.empty:
            continue
        ref = counts.idxmax()
        ref_med = db[ob & (db.oid == ref).to_numpy()].mag.median()
        for oid, g in db.groupby("oid"):
            go = ob[(db.oid == oid).to_numpy()]
            if go.sum() < 5:
                continue
            g = g.copy()
            g["mag"] = g.mag - g.mag[go].median() + ref_med
            parts.append(g)
    return pd.concat(parts).sort_values("mjd") if parts else d.iloc[:0]


def episodes(t, dm, rsig, thresh):
    """Separate brightening episodes outside the event window, on 10-day bins (>= 3 points each, so
    single outliers do not count): >= EPISODE_BINS bins within EPISODE_SPAN days whose median is
    brighter than baseline by `thresh` mag and EPISODE_Z sigma. Returns [(start, end, peak dmag)]."""
    if len(t) == 0:
        return []
    b = pd.DataFrame({"bin": np.floor(t / EPISODE_BIN), "t": t, "dm": dm}).groupby("bin")
    g = pd.DataFrame({"t": b.t.median(), "dm": b.dm.median(), "n": b.size()})
    g = g[g.n >= 3]
    hit = g[(g.dm >= thresh) & (g.dm / (rsig / np.sqrt(g.n)) >= EPISODE_Z)]
    th, dh = hit.t.to_numpy(), hit.dm.to_numpy()
    eps, start = [], 0
    for i in range(1, len(th) + 1):
        if i == len(th) or th[i] - th[i - 1] > EPISODE_SPAN:
            if i - start >= EPISODE_BINS:
                eps.append((float(th[start]), float(th[i - 1]), float(dh[start:i].max())))
            start = i
    return eps


def band_metrics(db: pd.DataFrame, t0, w, pred, peak):
    t, m, e = db.mjd.to_numpy(), db.mag.to_numpy(), db.magerr.to_numpy()
    out = np.abs(t - t0) > 2 * w
    core = np.abs(t - t0) <= w
    r = dict(n=len(t), n_out=int(out.sum()), n_core=int(core.sum()),
             n_core_nights=int(len(np.unique(np.floor(t[core])))))
    if out.sum() < MIN_BAND:
        return r
    base = np.median(m[out])
    rsig = 1.4826 * np.median(np.abs(m[out] - base))
    err = np.median(e[out])
    excess = float(np.sqrt(max(rsig ** 2 - err ** 2, 0.0)))
    bins = np.floor(t[out] / 20.0)
    bmed = pd.Series(m[out]).groupby(bins).median()
    bcnt = pd.Series(m[out]).groupby(bins).size()
    bmed = bmed[bcnt >= 3]
    vrange = float(np.percentile(bmed, 95) - np.percentile(bmed, 5)) if len(bmed) >= 5 else np.nan
    sig = np.sqrt(e ** 2 + rsig ** 2)
    dm = base - m
    z = dm / sig
    thresh = max(min(EPISODE_DMAG, EPISODE_REL * peak), EPISODE_MIN)
    far = np.abs(t - t0) > EPISODE_BUFFER * w
    eps = episodes(t[far], dm[far], rsig, thresh)
    r.update(base=float(base), rsig=float(rsig), err=float(err), excess=excess, vrange=vrange,
             n_episodes=len(eps), episode_peak=max((x[2] for x in eps), default=np.nan),
             episode_t=eps[0][0] if eps else np.nan)
    if core.sum():
        p = pred(t[core])
        r.update(obs_core=float(np.median(dm[core])), pred_core=float(np.median(p)),
                 n_bright3=int((z[core] > 3).sum()), noise_core=float(np.sqrt(rsig ** 2 + err ** 2) / np.sqrt(core.sum())))
    return r


def analyse(row) -> dict:
    t0, tE, u0, fs = row.t0_mjd, row.tE, row.u0, row.fs_g
    w = t_half(t0, tE, u0, fs)
    peak = float(pred_dmag(t0, t0, tE, u0, fs))
    res = dict(source_id=int(row.source_id), ra=row.ra, dec=row.dec, G=row.phot_g_mean_mag, t0_mjd=t0, tE=tE, u0=u0, fs_g=fs,
               pred_peak_dmag=peak, t_half=w)
    d = load(row.source_id, row.ra, row.dec)
    if d is None or len(d) == 0:
        res.update(n_g=0, n_r=0, verdict="no_data", reason="no ZTF points")
        return res
    res["wide_match"] = bool(read(CACHE / f"{int(row.source_id)}.csv").empty)
    d = normalise(d, (np.abs(d.mjd.to_numpy() - t0) > 2 * w))
    res["ztf_first"], res["ztf_last"] = (float(d.mjd.min()), float(d.mjd.max())) if len(d) else (np.nan, np.nan)
    res["covers_2tE"] = bool(len(d) and ((d.mjd - t0).abs() <= 2 * tE).sum() >= COVER_MIN)
    res["covers_2thalf"] = bool(len(d) and ((d.mjd - t0).abs() <= 2 * w).sum() >= COVER_MIN)
    pred = lambda tt: pred_dmag(tt, t0, tE, u0, fs)
    per = {}
    for b in BANDS:
        mb = band_metrics(d[d.filtercode == b], t0, w, pred, peak)
        per[b] = mb
        for k, v in mb.items():
            res[f"{b[1]}_{k}"] = v
    res["n_g"], res["n_r"] = per["zg"].get("n", 0), per["zr"].get("n", 0)
    res["verdict"], res["reason"] = verdict(res, per, peak)
    return res


def verdict(res, per, peak):
    good = {b: m for b, m in per.items() if m.get("n_out", 0) >= MIN_BAND and "base" in m}
    if res["n_g"] + res["n_r"] < MIN_POINTS or not good:
        return "no_data", f"{res['n_g'] + res['n_r']} ZTF points"
    trusted = {b: m for b, m in good.items() if m["base"] >= SAT_MAG}
    sat = not trusted
    use = trusted or good
    res["saturated"] = sat
    # repeat brightenings: require the episode in a trusted band
    rep = [(b, m) for b, m in use.items() if m["n_episodes"] > 0]
    if rep and not sat:
        b, m = rep[0]
        return "contradicts", f"separate {m['episode_peak']:.2f} mag brightening in {b} at MJD {m['episode_t']:.0f}"
    var = [(b, m) for b, m in use.items() if m["base"] < FAINT_MAG
           and ((np.isfinite(m["vrange"]) and m["vrange"] > max(VAR_RANGE, VAR_NOISE * m["rsig"]))
                or m["excess"] > VAR_EXCESS)]
    if var and not sat:
        b, m = var[0]
        return "contradicts", f"ongoing variability in {b}: binned range {m['vrange']:.2f}, excess scatter {m['excess']:.3f}"
    covered = [(b, m) for b, m in use.items() if m["n_core"] >= COVER_MIN and m["n_core_nights"] >= 2]
    # ZTF's ~2" PSF blends more light than Gaia's, which dilutes the amplitude differently per band,
    # so the band with the best match counts for "confirms" and every testable band must fail for a null
    tests = []
    for b, m in covered:
        snr = m["pred_core"] / max(m["noise_core"], 1e-3)
        ratio = m["obs_core"] / m["pred_core"] if m["pred_core"] > 0 else np.nan
        if snr >= TESTABLE_SNR and m["pred_core"] >= MIN_TEST_DMAG:
            tests.append((ratio, snr, b, m))
    if tests:
        ratio, snr, b, m = max(tests, key=lambda x: x[0])
        res["peak_snr"], res["peak_ratio"], res["peak_band"] = snr, ratio, b
        if ratio >= CONFIRM_RATIO and m["n_bright3"] >= 3 and not sat:
            return "confirms", f"{b} peak {m['obs_core']:.2f} vs predicted {m['pred_core']:.2f} mag"
        if ratio < NULL_RATIO:
            return "contradicts", f"{b} covers peak: {m['obs_core']:.2f} vs predicted {m['pred_core']:.2f} mag"
    faint = all(m["base"] >= FAINT_MAG for m in use.values())
    tag = " (saturated, weak)" if sat else " (near ZTF limit, weak)" if faint else ""
    ext = "peak covered but untestable or partial" if covered else "peak before ZTF"
    return "consistent", f"flat after event, {ext}{tag}"


# ---------------------------------------------------------------- figure

FIG_MAX = 120


def figure(c: pd.DataFrame, r: pd.DataFrame):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    r = r[r.verdict != "no_data"].head(FIG_MAX)  # one panel per star; past ~100 the page is unreadable
    n = len(r)
    ncol = 6
    nrow = int(np.ceil(n / ncol))
    fig, axes = plt.subplots(nrow, ncol, figsize=(4.2 * ncol, 2.6 * nrow))
    col = {"confirms": "tab:green", "consistent": "black", "contradicts": "tab:red", "no_data": "gray"}
    for ax, row in zip(axes.flat, r.itertuples()):
        w = row.t_half
        ax.axvspan(row.t0_mjd - 2 * w, row.t0_mjd + 2 * w, color="gold", alpha=0.25, lw=0)
        ax.axvline(row.t0_mjd, color="orange", lw=0.8)
        d = load(row.source_id, row.ra, row.dec)
        if d is not None and len(d):
            d = normalise(d, np.abs(d.mjd.to_numpy() - row.t0_mjd) > 2 * w)
        if d is not None and len(d):
            ref = None
            for b, cc in (("zr", "tab:red"), ("zg", "tab:green")):
                db = d[d.filtercode == b]
                if db.empty:
                    continue
                med = db.mag[np.abs(db.mjd - row.t0_mjd) > 2 * w].median()
                ref = med if ref is None else ref
                ax.errorbar(db.mjd, db.mag - med + ref, db.magerr, fmt=".", ms=2, lw=0.3, color=cc, alpha=0.5)
            if ref is None:
                continue
            lo, hi = np.percentile(d.mag - d.groupby("filtercode").mag.transform("median") + ref, [0.5, 99.5])
            ax.set_ylim(max(hi + 0.1, lo + 0.4), lo - 0.1)
            ax.set_xlim(min(58150, row.t0_mjd - 2 * w - 50), max(d.mjd.max(), 58200) + 50)
        ax.set_title(f"{row.source_id}  G={row.G:.1f}\n{row.verdict}: {row.reason[:48]}", fontsize=7,
                     color=col[row.verdict])
        ax.tick_params(labelsize=6)
    for ax in axes.flat[n:]:
        ax.axis("off")
    fig.suptitle("ZTF r (red) and g (green, shifted onto r) for Gaia DR4 microlensing survivors; "
                 "gold = t0 +/- 2 t_half, orange = Gaia t0", fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, 0.985))
    fig.savefig(FIG, dpi=90)


def main():
    c = pd.read_csv(SURV)
    if "--offline" not in sys.argv:
        fetch_all(c)
    r = pd.DataFrame([analyse(row) for row in c.itertuples()])
    OUT.parent.mkdir(parents=True, exist_ok=True)
    r.to_parquet(OUT, index=False)
    figure(c, r)
    print(r.verdict.value_counts().to_string())
    pd.set_option("display.width", 200)
    print(r[["source_id", "G", "t0_mjd", "t_half", "n_g", "n_r", "verdict", "reason"]].to_string(index=False))


if __name__ == "__main__":
    main()
