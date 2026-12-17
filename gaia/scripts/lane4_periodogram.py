"""Lane 4 probe, step 3b: independent periodograms of the per-observation AL residuals.

Implements the pre-registered test in docs/research/lane4-probe.md Sec. 1 on the windows in
results/lane4_sample.csv. For each window: fetch sso_observation for the asteroid (TAP, one
query, cached), build the per-transit AL residual series, run a generalised Lomb-Scargle,
and calibrate the peak with 2000 time-scrambled copies.

Writes:
  results/lane4_periodograms.csv     one row per window: our period, FAP, outcome
  results/lane4_periodogram_summary.json
  data/lane4/pgram_<source_id>.npz   periodogram curves (for the figures)
  data/lane4/series_<source_id>.parquet   per-transit series used

Run: PYTHONPATH=. uv run python scripts/lane4_periodogram.py
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
from astropy.timeseries import LombScargle

from parallax.gaia import query

ROOT = Path(__file__).resolve().parents[1]
D = ROOT / "data" / "lane4"
RES = ROOT / "results"
SEED = 20261203
N_SCRAMBLE = 2000
FAP_CUT = 0.01
WINDOW_D = 10.0
MIN_TRANSITS = 6
N_CTRL = 10
SCAN_F = 4.0  # 1/day, Gaia's 6 h spin

COLS = ("transit_id, epoch, al_orbit_residual, ra_error_random, dec_error_random, "
        "ra_dec_correlation_random, ra_error_systematic, dec_error_systematic, "
        "ra_dec_correlation_systematic, position_angle_scan, obs_rejected_by_fit")


def observations(source_id: int) -> pd.DataFrame:
    adql = f"SELECT {COLS} FROM gaiadr4.sso_observation WHERE source_id = {int(source_id)}"
    for attempt in range(4):  # polite retries: the shared archive sometimes stalls a request
        try:
            o = query(adql, timeout=90)
            break
        except Exception as ex:  # noqa: BLE001
            print(f"  TAP retry {attempt + 1} for {source_id}: {type(ex).__name__}", flush=True)
            time.sleep(10 * (attempt + 1))
    else:
        raise RuntimeError(f"TAP failed for {source_id}")
    o.columns = [c.lower() for c in o.columns]
    return o


def sigma_al(a, d, rho, pa_deg):
    """Project an (RA*, Dec) error ellipse on the along-scan direction at position angle pa."""
    th = np.radians(pa_deg)
    v = a**2 * np.sin(th) ** 2 + d**2 * np.cos(th) ** 2 + 2 * rho * a * d * np.sin(th) * np.cos(th)
    return np.sqrt(np.clip(v, 0, None))


def per_transit(o: pd.DataFrame) -> pd.DataFrame:
    o = o[~o.obs_rejected_by_fit.astype(bool)].copy()
    o["s_r"] = sigma_al(o.ra_error_random, o.dec_error_random, o.ra_dec_correlation_random,
                        o.position_angle_scan)
    o["s_s"] = sigma_al(o.ra_error_systematic, o.dec_error_systematic,
                        o.ra_dec_correlation_systematic, o.position_angle_scan)
    g = o.groupby("transit_id").agg(t=("epoch", "mean"), y=("al_orbit_residual", "mean"),
                                    n=("al_orbit_residual", "size"), s_r=("s_r", "median"),
                                    s_s=("s_s", "median"))
    g["dy"] = np.sqrt(g.s_r**2 / g.n + g.s_s**2)
    return g.reset_index().sort_values("t").reset_index(drop=True)


def clip(w: pd.DataFrame) -> pd.DataFrame:
    med = w.y.median()
    mad = 1.4826 * np.median(np.abs(w.y - med))
    if mad == 0:
        return w
    return w[np.abs(w.y - med) <= 5 * mad]


def densest_window(g: pd.DataFrame) -> float:
    t = g.t.to_numpy()
    counts = [np.sum((t >= ti) & (t <= ti + WINDOW_D)) for ti in t]
    return float(t[int(np.argmax(counts))])


def periodogram(t, y, dy, rng):
    span = t.max() - t.min()
    fmin, fmax = 1 / (3 * span), 24 / 3.0  # periods 3 h .. 3 x span
    freq = np.arange(fmin, fmax, 1 / (10 * span))
    ls = LombScargle(t, y, dy)
    power = ls.power(freq)
    k = int(np.argmax(power))
    pmax = power[k]
    null = np.empty(N_SCRAMBLE)
    for i in range(N_SCRAMBLE):
        idx = rng.permutation(len(y))
        null[i] = LombScargle(t, y[idx], dy[idx]).power(freq).max()
    fap = (1 + np.sum(null >= pmax)) / (1 + N_SCRAMBLE)
    amp = np.hypot(*ls.model_parameters(freq[k])[1:3])
    return freq, power, freq[k], pmax, fap, amp, null


def period_match(p_ours, p_gaia, p_err):
    tol = max(0.10 * p_gaia, 2 * p_err)
    if abs(p_ours - p_gaia) <= tol:
        return "match"
    fg = 24 / p_gaia
    for k in (1, 2):
        for fa in (fg + k * SCAN_F, abs(fg - k * SCAN_F)):
            if fa > 0 and abs(p_ours - 24 / fa) <= max(0.10 * 24 / fa, 2 * p_err):
                return "alias"
    return "none"


def main() -> None:
    s = pd.read_csv(RES / "lane4_sample.csv", dtype={"transit_id": "Int64"})
    rng = np.random.default_rng(SEED)
    rows = []
    n_ctrl_done = 0
    for _, r in s.iterrows():
        if r.group == "CONTROL" and n_ctrl_done >= N_CTRL:
            continue
        t0 = time.time()
        g = per_transit(observations(r.source_id))
        if r.group == "CONTROL":
            start = densest_window(g)
        else:
            hit = g[g.transit_id == int(r.transit_id)]
            if hit.empty:
                rows.append(dict(group=r.group, source_id=r.source_id, number_mp=r.number_mp,
                                 outcome="transit_id not found"))
                continue
            start = float(hit.t.iloc[0])
        w = g[(g.t >= start - 1e-6) & (g.t <= start + WINDOW_D)]
        w = clip(w)
        row = dict(group=r.group, source_id=int(r.source_id), number_mp=int(r.number_mp),
                   denomination=r.denomination, cls=r.cls, gaia_period_h=r.wobble_period,
                   gaia_period_err_h=r.wobble_period_error, gaia_snr=r.wobble_snr,
                   gaia_p_value_pct=r.p_value, gaia_amp_mas=r.wobble_amplitude,
                   n_transits=len(w), span_d=float(w.t.max() - w.t.min()) if len(w) else 0.0,
                   t_start=start)
        if len(w) < MIN_TRANSITS:
            row["outcome"] = "insufficient"
            rows.append(row)
            continue
        if r.group == "CONTROL":
            n_ctrl_done += 1
        t, y, dy = w.t.to_numpy(), w.y.to_numpy(), w.dy.to_numpy()
        freq, power, fbest, pmax, fap, amp, null = periodogram(t, y, dy, rng)
        p_ours = 24 / fbest
        row.update(our_period_h=p_ours, our_power=pmax, fap=fap, our_amp_mas=amp,
                   null_p99=float(np.quantile(null, 0.99)),
                   rms_mas=float(np.std(y)), median_dy_mas=float(np.median(dy)))
        if r.group == "CONTROL":
            row["outcome"] = "significant" if fap < FAP_CUT else "not significant"
        else:
            pm = period_match(p_ours, r.wobble_period, r.wobble_period_error)
            row["period_match"] = pm
            if fap >= FAP_CUT:
                row["outcome"] = "not re-detected"
            elif pm == "match":
                row["outcome"] = "re-detected"
            else:
                row["outcome"] = "significant, other period"
            # Also: our power at Gaia's period, to see whether Gaia's peak exists at all.
            ls = LombScargle(t, y, dy)
            row["our_power_at_gaia_period"] = float(ls.power(np.array([24 / r.wobble_period]))[0])
        np.savez_compressed(D / f"pgram_{int(r.source_id)}.npz", freq=freq, power=power,
                            null_p99=row["null_p99"])
        w.to_parquet(D / f"series_{int(r.source_id)}.parquet")
        rows.append(row)
        print(f"{r.group:7s} ({int(r.number_mp)}) n={len(w)} ours={p_ours:.1f}h "
              f"gaia={r.wobble_period:.1f}h FAP={fap:.4f} -> {row['outcome']} "
              f"[{time.time() - t0:.0f}s]", flush=True)

    out = pd.DataFrame(rows)
    out.to_csv(RES / "lane4_periodograms.csv", index=False)
    summ = {}
    for grp, sub in out.groupby("group"):
        summ[grp] = {k: int(v) for k, v in sub.outcome.value_counts().items()}
        summ[grp]["n"] = int(len(sub))
        if "period_match" in sub:
            summ[grp]["alias_matches"] = int((sub.period_match == "alias").sum())
            summ[grp]["period_match_any_fap"] = int((sub.period_match == "match").sum())
    (RES / "lane4_periodogram_summary.json").write_text(json.dumps(summ, indent=2))
    print(json.dumps(summ, indent=2))


if __name__ == "__main__":
    main()
