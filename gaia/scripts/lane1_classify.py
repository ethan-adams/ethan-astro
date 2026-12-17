"""Lane 1 probe, step 3b/4c: fold TESS at the Gaia period, measure shape, classify.

For each data/lane1/tess/<source_id>.npz (from lane1_tess.py):
  1. Detrend per sector (P < 3 d only): divide by a running mean whose window is a whole
     number of orbital periods (>= 1 d), so the periodic signal averages out of the trend.
  2. Refine the period PER SECTOR: Lomb-Scargle within +-1% of 2/P_gaia (the ellipsoidal
     frequency), P = 2 / f_peak; each sector is phased on its own (sectors are years apart,
     so one period cannot hold phase across the gaps). P_tess = median over sectors. Also record the strongest LS peak over 0.05 to 20 c/d.
  3. Fold at P_tess, deeper minimum (from a 6-harmonic fit) at phase 0. Bin to 100 bins.
  4. Shape numbers defined in docs/research/lane1-probe.md section 0 (pre-registered):
     ptp, A1..A4, min_ratio, max_diff, frac_low. Same numbers from the Gaia G-band
     harmonic model for comparison, plus the Gaia RP-band A2 converted to flux.
  5. Auto class from the pre-registered thresholds, and the eye class from EYE below
     (filled in after looking at figures/lane1/c_tess_folds.png; notes say why).

Writes data/lane1/tess_classes.csv, figures/lane1/c_tess_folds.png (fold at P with the Gaia
model overlaid) and figures/lane1/c2_tess_folds_2P.png (fold at 2P, alternate cycles).

Run: PYTHONPATH=. uv run python scripts/lane1_classify.py
"""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from astropy.timeseries import LombScargle

ROOT = Path(__file__).resolve().parents[1]
D = ROOT / "data" / "lane1"
F = ROOT / "figures" / "lane1"
F.mkdir(parents=True, exist_ok=True)
NB = 100
NH = 6

# Eye classes, assigned from the fold grid AFTER the auto metrics were computed.
# Keys: source_id -> (class, note). Classes: ellipsoidal, contact, detached_eb, other, no_signal.
# Assigned 2026-12-03 from figures/lane1/c_tess_folds.png and c2_tess_folds_2P.png.
# "?" in a note marks a call I am not confident in. "Ellipsoidal-looking" cannot rule out a
# low-inclination contact binary from photometry alone (see the doc).
EYE: dict[int, tuple[str, str]] = {
    4040625109527562368: ("ellipsoidal", "? near-sinusoid, equal minima; minima a little narrower than maxima"),
    4043797922160263680: ("ellipsoidal", "? rounded, unequal minima (1.37) as the Gaia model predicts; P = 1.41 d"),
    4085327502741101568: ("contact", "flat-bottomed shallower minimum = total eclipse of a luminous companion"),
    3795442709482393344: ("contact", "P = 0.30 d, strong O'Connell effect (maxima differ by 23% of ptp)"),
    6027696569384871936: ("ellipsoidal", "clean near-sinusoid, equal minima and maxima"),
    4104939599099758208: ("ellipsoidal", "? near-sinusoid, minima slightly pointed"),
    4039991820838276352: ("other", "P = 5.6 d, QLP SAP not detrendable at this period; cycles disagree in 2P fold"),
    5960768506334930560: ("contact", "? O'Connell effect 16% of ptp; rest of shape smooth"),
    4040161871519069312: ("ellipsoidal", "clean near-sinusoid; but OGLE calls it EC (contact), see cross-check"),
    4052279073855819648: ("contact", "SPOC 2-min: V-shaped minima, rounded maxima, TESS ptp 0.34"),
    6030258775082093312: ("ellipsoidal", "clean near-sinusoid, equal minima and maxima"),
    4123267255379797376: ("contact", "SPOC 2-min: flat-bottomed minimum = total eclipse"),
    6029118517214215424: ("ellipsoidal", "? near-sinusoid, minima slightly pointed"),
    4077771349599543680: ("contact", "SPOC 2-min: V-shaped minima, rounded maxima"),
    4053084633622950784: ("contact", "SPOC 2-min: flat-bottomed minimum = total eclipse"),
    6769626438624892288: ("ellipsoidal", "P = 22 d, one sector (about 1.2 orbits); unequal minima 1.56 vs Gaia 1.42; M_G = 0.4 (evolved)"),
    4041552204024092032: ("ellipsoidal", "? low S/N single QLP sector; OGLE calls it E (eclipsing)"),
    4050881246551825408: ("contact", "SPOC 2-min: flat-bottomed minimum = total eclipse, TESS ptp 0.51"),
    4039055449245744896: ("no_signal", "all 3 QLP sectors dominated by scattered-light systematics"),
    5931796001411431808: ("no_signal", "all 3 QLP sectors dominated by systematics (P = 22 d)"),
}


def detrend(t, f, sec, P):
    out = f.copy()
    if P >= 3:
        return out
    n = max(1, int(np.ceil(1.0 / P)))
    w = n * P
    for s in np.unique(sec):
        m = sec == s
        tt, ff = t[m], f[m]
        # running mean over exactly w days, evaluated at each point
        idx_lo = np.searchsorted(tt, tt - w / 2)
        idx_hi = np.searchsorted(tt, tt + w / 2)
        cs = np.concatenate([[0], np.cumsum(ff)])
        mean = (cs[idx_hi] - cs[idx_lo]) / np.maximum(idx_hi - idx_lo, 1)
        # near gaps/edges the window is not a full cycle: fall back to sector median there
        cover = (tt[np.minimum(idx_hi - 1, len(tt) - 1)] - tt[idx_lo]) / w
        mean = np.where(cover > 0.9, mean, np.median(ff))
        out[m] = ff / mean
    return out


def design(ph, nh=NH):
    cols = [np.ones_like(ph)]
    for k in range(1, nh + 1):
        cols += [np.cos(2 * np.pi * k * ph), np.sin(2 * np.pi * k * ph)]
    return np.vstack(cols).T


def harm_amps(c):
    return [np.hypot(c[2 * k - 1], c[2 * k]) for k in range(1, NH + 1)]


def shape_numbers(curve: np.ndarray) -> dict:
    """curve: flux on a uniform phase grid with the deeper minimum at index 0."""
    n = len(curve)
    # the second minimum: lowest point in phase 0.3..0.7; maxima: highest in 0.05..0.45 and 0.55..0.95
    ph = np.arange(n) / n
    i2 = np.argmin(np.where((ph > 0.3) & (ph < 0.7), curve, np.inf))
    m1 = np.max(np.where((ph > 0.05) & (ph < 0.45), curve, -np.inf))
    m2 = np.max(np.where((ph > 0.55) & (ph < 0.95), curve, -np.inf))
    mx = 0.5 * (m1 + m2)
    d1, d2 = mx - curve[0], mx - curve[i2]
    ptp = curve.max() - curve.min()
    mid = 0.5 * (curve.max() + curve.min())
    return dict(
        ptp=ptp,
        min_ratio=max(d1, d2) / max(min(d1, d2), 1e-9),
        max_diff=abs(m1 - m2) / ptp,
        frac_low=float(np.mean(curve < mid)),
        min2_phase=ph[i2],
    )


def gaia_model(row, band="g", n=1000):
    ph = np.arange(n) / n
    a = [row[f"a{k}{t}_{band}"] for t in "cs" for k in (1, 2, 3)]
    a1c, a2c, a3c, a1s, a2s, a3s = a
    w = 2 * np.pi * ph
    dm = a1c * np.cos(w) + a2c * np.cos(2 * w) + a3c * np.cos(3 * w) + a1s * np.sin(w) + a2s * np.sin(2 * w) + a3s * np.sin(3 * w)
    flux = 10 ** (-0.4 * dm)
    flux /= flux.mean()
    i0 = np.argmin(flux)
    return np.roll(flux, -i0)


def auto_class(r) -> str:
    if r["snr"] < 3:
        return "no_signal"
    if r["A1/A2"] > 1.0:
        return "other"
    if r["frac_low"] < 0.3:
        return "detached_eb"
    if r["A4/A2"] >= 0.1 or r["frac_low"] < 0.45:
        return "contact"
    if r["max_diff"] < 0.1 and 1.0 <= r["min_ratio"] <= 1.6 and 0.45 <= r["frac_low"] <= 0.55:
        return "ellipsoidal"
    return "other"


def analyse(sid: int, row: pd.Series) -> dict | None:
    z = np.load(D / "tess" / f"{sid}.npz", allow_pickle=True)
    t, f, sec = z["time"], z["flux"], z["sector"]
    o = np.argsort(t)
    t, f, sec = t[o], f[o], sec[o]
    Pg = float(row.period)
    f = detrend(t, f, sec, Pg)
    # Per-sector cleaning. QLP SAP flux carries scattered-light ramps and spikes up to 1000x
    # in some sectors. (1) clip points more than 6 robust sigma from the sector median;
    # (2) drop a whole sector whose 1-99 percentile range still exceeds 0.8 in relative
    # flux (no binary in this sample should vary that much; such sectors are systematics).
    keep = np.zeros(len(f), bool)
    dropped = []
    for sct in np.unique(sec):
        m = sec == sct
        med = np.median(f[m])
        mad = 1.4826 * np.median(np.abs(f[m] - med))
        k = m & (np.abs(f - med) < 6 * mad + 1e-6)
        lo, hi = np.percentile(f[k], [1, 99])
        if hi - lo > 0.8 or k.sum() < 200:
            dropped.append(int(sct))
            continue
        keep |= k
    if not keep.any():
        eye = EYE.get(sid, ("", ""))
        return dict(source_id=sid, unusable=True, G=row.phot_g_mean_mag, P_gaia=float(row.period),
                    author=str(z["author"]), sectors_dropped=",".join(map(str, dropped)),
                    auto_class="no_signal", eye_class=eye[0], eye_note=eye[1],
                    dr3_source_id=row.dr3_source_id, mmr=row.mod_min_mass_ratio,
                    mmr_3sig=row.mod_min_mass_ratio_three_sigma)
    t, f, sec = t[keep], f[keep], sec[keep]
    # Sectors can be years apart, so a single period cannot be trusted to keep phase across
    # the gaps (alias peaks). Phase each sector on its own: refine P within +-1% of the
    # Gaia value on that sector, fit 6 harmonics, put its deeper minimum at phase 0.
    grid = np.arange(1000) / 1000
    ph = np.zeros_like(t)
    ph2 = np.zeros_like(t)
    Ps = []
    for sct in np.unique(sec):
        m = sec == sct
        fq = np.linspace(2 / Pg * 0.99, 2 / Pg * 1.01, 4000)
        Ps_ = 2 / fq[np.argmax(LombScargle(t[m], f[m]).power(fq))]
        Ps.append(Ps_)
        p0 = ((t[m] - t[m][0]) / Ps_) % 1
        cs, *_ = np.linalg.lstsq(design(p0), f[m], rcond=None)
        sh = grid[np.argmin(design(grid) @ cs)]
        ph[m] = (p0 - sh) % 1
        ph2[m] = (((t[m] - t[m][0]) / Ps_ - sh) / 2) % 1
    P = float(np.median(Ps))
    ls = LombScargle(t, f)
    fb, pb = ls.autopower(minimum_frequency=0.05, maximum_frequency=20, samples_per_peak=10)
    Pdom = 1 / fb[np.argmax(pb)]
    c, *_ = np.linalg.lstsq(design(ph), f, rcond=None)
    model = design(grid) @ c
    shift = grid[np.argmin(model)]
    ph = (ph - shift) % 1
    ph2 = (ph2 - shift / 2) % 1
    model = np.roll(model, -np.argmin(model))
    resid = f - design(ph) @ np.linalg.lstsq(design(ph), f, rcond=None)[0]
    sig_pt = 1.4826 * np.median(np.abs(resid - np.median(resid)))
    edges = np.linspace(0, 1, NB + 1)
    bi = np.digitize(ph, edges) - 1
    binned = np.array([np.median(f[bi == j]) if np.any(bi == j) else np.nan for j in range(NB)])
    binned = pd.Series(binned).interpolate(limit_direction="both").to_numpy()
    amps = harm_amps(np.linalg.lstsq(design(ph), f, rcond=None)[0])
    sn = shape_numbers(binned)
    snm = shape_numbers(model)
    gm = gaia_model(row, "g")
    gsn = shape_numbers(gm[::10])
    # 2P fold for alternate-cycle check
    bi2 = np.digitize(ph2, np.linspace(0, 1, 2 * NB + 1)) - 1
    b2 = np.array([np.median(f[bi2 == j]) if np.any(bi2 == j) else np.nan for j in range(2 * NB)])
    alt = np.nanmax(np.abs(b2[:NB] - b2[NB:])) / max(sn["ptp"], 1e-9)
    snr = amps[1] / (sig_pt * np.sqrt(2 / len(f)))
    rec = dict(
        source_id=sid,
        G=row.phot_g_mean_mag,
        bp_rp=row.bp_rp,
        abs_g=row.abs_g,
        P_gaia=Pg,
        P_tess=P,
        dP_rel=(P - Pg) / Pg,
        P_dominant_ls=Pdom,
        dom_over_Pgaia=Pdom / Pg,
        author=str(z["author"]),
        sectors=",".join(map(str, np.unique(sec))),
        sectors_dropped=",".join(map(str, dropped)),
        n_pts=len(f),
        crowdsap_min=float(np.nanmin(z["crowdsap"])) if np.isfinite(z["crowdsap"]).any() else np.nan,
        mmr=row.mod_min_mass_ratio,
        mmr_3sig=row.mod_min_mass_ratio_three_sigma,
        A2_gaia_G_mag=row.A2_g,
        A2_gaia_RP_flux=row.A2_rp * 0.921 if np.isfinite(row.A2_rp) else np.nan,
        A1=amps[0], A2=amps[1], A3=amps[2], A4=amps[3],
        snr=snr,
        **{"A1/A2": amps[0] / amps[1], "A3/A2": amps[2] / amps[1], "A4/A2": amps[3] / amps[1]},
        ptp=sn["ptp"],
        min_ratio=sn["min_ratio"],
        max_diff=sn["max_diff"],
        frac_low=sn["frac_low"],
        frac_low_model=snm["frac_low"],
        alt_cycle_diff=alt,
        gaia_min_ratio=gsn["min_ratio"],
        gaia_max_diff=gsn["max_diff"],
        gaia_frac_low=gsn["frac_low"],
        in_vari_eb=bool(row.in_vari_eb),
        eb_model_type=row.eb_model_type,
        nss_types=row.nss_types,
        dr3_source_id=row.dr3_source_id,
    )
    rec["amp_ratio_tess_over_gaiaRP"] = rec["A2"] / rec["A2_gaia_RP_flux"]
    rec["auto_class"] = auto_class(rec)
    eye = EYE.get(sid)
    rec["eye_class"] = eye[0] if eye else ""
    rec["eye_note"] = eye[1] if eye else ""
    rec["_plot"] = dict(ph=ph, f=f, binned=binned, model=model, gm=gm, b2=b2)
    return rec


def main() -> None:
    df = pd.read_parquet(D / "cc_full.parquet").set_index("source_id")
    man = pd.read_csv(D / "tess_manifest.csv")
    ids = [int(s) for s in man.source_id[man.author.notna()]]
    recs = [analyse(s, df.loc[s]) for s in ids]
    bad = [r for r in recs if r.get("unusable")]
    for b in bad:
        print("no usable sector:", b["source_id"], "dropped", b["sectors_dropped"])
    recs = [r for r in recs if not r.get("unusable")]
    out = pd.DataFrame([{k: v for k, v in r.items() if k != "_plot"} for r in recs] + bad)
    out.to_csv(D / "tess_classes.csv", index=False)
    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", 40)
    cols = ["source_id", "G", "P_gaia", "dP_rel", "dom_over_Pgaia", "author", "snr", "ptp", "A2", "A2_gaia_RP_flux",
            "A1/A2", "A3/A2", "A4/A2", "min_ratio", "gaia_min_ratio", "max_diff", "frac_low", "alt_cycle_diff", "sectors", "sectors_dropped", "auto_class", "eye_class"]
    print(out[cols].round(3).to_string(index=False))
    print(out[["source_id", "eye_class", "eye_note"]].to_string(index=False))
    print("\nauto tally:", out.auto_class.value_counts().to_dict())
    if (out.eye_class != "").any():
        print("eye tally:", out.eye_class.value_counts().to_dict())
        print("eye == auto:", int((out.eye_class == out.auto_class).sum()), "of", len(out))
        print("eye x auto:\n", pd.crosstab(out.eye_class, out.auto_class))
        print("confident eye calls (no '?'):", out[~out.eye_note.str.startswith("?")].eye_class.value_counts().to_dict())
        sp = out[out.author == "SPOC"]
        print("SPOC 2-min subset eye tally:", sp.eye_class.value_counts().to_dict())

    n = len(recs) + len(bad)
    ncol = 4
    nrow = int(np.ceil(n / ncol))
    for kind, fname in [("P", "c_tess_folds.png"), ("2P", "c2_tess_folds_2P.png")]:
        fig, axs = plt.subplots(nrow, ncol, figsize=(4.2 * ncol, 2.9 * nrow), squeeze=False)
        for ax, r in zip(axs.flat, recs):
            p = r["_plot"]
            lab = (r["eye_class"] + ("?" if r["eye_note"].startswith("?") else "")) if r["eye_class"] else f"auto: {r['auto_class']}"
            if kind == "P":
                if len(p["ph"]) > 6000:
                    sel = np.random.default_rng(0).choice(len(p["ph"]), 6000, replace=False)
                else:
                    sel = slice(None)
                ax.plot(p["ph"][sel], p["f"][sel], ",", color="#9aa3ad", alpha=0.5, rasterized=True)
                x = (np.arange(NB) + 0.5) / NB
                ax.plot(x, p["binned"], ".", color="k", ms=3, label="TESS binned")
                gx = np.arange(len(p["gm"])) / len(p["gm"])
                ax.plot(gx, p["gm"] - p["gm"].mean() + np.mean(p["binned"]), color="#d1495b", lw=1.2, label="Gaia G model")
                gy = p["gm"] - p["gm"].mean() + np.mean(p["binned"])
                lo = min(np.nanmin(p["binned"]), gy.min())
                hi = max(np.nanmax(p["binned"]), gy.max())
                pad = 0.25 * (hi - lo) + 1e-3
                ax.set_ylim(lo - pad, hi + pad)
                ax.set_xlabel("orbital phase (P)", fontsize=7)
            else:
                x = (np.arange(2 * NB) + 0.5) / (2 * NB)
                ax.plot(x[:NB], p["b2"][:NB], ".", color="k", ms=3, label="cycle 1")
                ax.plot(x[NB:], p["b2"][NB:], ".", color="#1b4965", ms=3, label="cycle 2")
                ax.set_xlabel("phase over 2P (two orbits)", fontsize=7)
            ax.set_title(f"{r['source_id']}\nP={r['P_gaia']:.4f} d  G={r['G']:.1f}  [{lab}]", fontsize=8)
            ax.tick_params(labelsize=6)
        for ax, b in zip(list(axs.flat)[len(recs):], bad):
            ax.text(0.5, 0.5, f"no usable TESS data\n(QLP sectors {b['sectors_dropped']}\nall systematics-dominated)",
                    ha="center", va="center", fontsize=8, transform=ax.transAxes)
            ax.set_xticks([])
            ax.set_yticks([])
            ax.set_title(f"{b['source_id']}\nP={b['P_gaia']:.4f} d  G={b['G']:.1f}  [{b['eye_class']}]", fontsize=8)
        for ax in list(axs.flat)[n:]:
            ax.axis("off")
        axs.flat[0].legend(fontsize=6, loc="lower right", frameon=False)
        head = ("TESS light curves folded at the Gaia orbital period (deeper minimum at phase 0); red = Gaia G-band model"
                if kind == "P" else "TESS folded at twice the Gaia period: two consecutive orbits should look the same")
        fig.suptitle(head, fontsize=11)
        fig.supylabel("relative flux", fontsize=9)
        fig.tight_layout()
        fig.savefig(F / fname, dpi=150)
        plt.close(fig)
    print("wrote", F / "c_tess_folds.png", F / "c2_tess_folds_2P.png")


if __name__ == "__main__":
    main()
