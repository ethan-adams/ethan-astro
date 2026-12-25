"""Figures for the microlensing write-up, written to gaia/figures/writeup/.
lensing.png   how a lens brightens and shifts a background star
sky.png       where the shortlisted events are on the sky
gallery.png   twelve new tier A events, zoomed on the event
check.png     our Einstein angles against Gaia's own, for 15 known events
targets.png   predicted lens-source separation over time for the follow-up targets
Usage: ml_writeup_figs.py"""
import sys
from pathlib import Path
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent)); sys.path.insert(0, str(HERE))
import numpy as np, pandas as pd, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from parallax import gaia, microlens
import ext_ztf, ext_asassn

DATA = gaia.ROOT.parent / "data"; OUT = gaia.ROOT / "figures" / "writeup"; OUT.mkdir(parents=True, exist_ok=True)
INK, ACC, MUTE, SKY = "#1b1f2a", "#d81b72", "#9aa3b2", "#2f6fb0"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 11, "axes.edgecolor": "#c9ced8", "axes.labelcolor": INK,
                     "xtick.color": "#5b6375", "ytick.color": "#5b6375", "axes.spines.top": False, "axes.spines.right": False,
                     "figure.facecolor": "white", "savefig.facecolor": "white"})
U0S = [(0.1, ACC), (0.4, SKY), (0.9, "#e3a21a")]


def lensing():
    fig, ax = plt.subplots(1, 3, figsize=(15, 4.6), gridspec_kw=dict(width_ratios=[1, 1.35, 1]))
    a = ax[0]; th = np.linspace(0, 2 * np.pi, 200)
    a.plot(np.cos(th), np.sin(th), color=MUTE, ls="--", lw=1); a.text(0.72, 0.8, "Einstein\nring", color="#5b6375", fontsize=9)
    a.plot(0, 0, "*", ms=22, color="#f2b705", mec=INK, mew=0.6); a.text(0.08, -0.22, "background star", fontsize=9, color=INK)
    for u0, c in U0S:
        a.annotate("", xy=(1.6, u0), xytext=(-1.6, u0), arrowprops=dict(arrowstyle="->", color=c, lw=2))
        a.text(-1.6, u0 + 0.06, f"lens path, misses by {u0}", fontsize=8, color=c)
    a.set_xlim(-1.7, 1.7); a.set_ylim(-1.3, 1.3); a.set_aspect("equal"); a.axis("off")
    a.set_title("1. A lens drifts past a distant star", loc="left", fontsize=12, color=INK)
    b = ax[1]; t = np.linspace(-3, 3, 600)
    for u0, c in U0S:
        b.plot(t, microlens.magnification(np.hypot(u0, t)), color=c, lw=2.2)
    b.set_xlabel("time (in units of the event timescale tE)"); b.set_ylabel("brightness (times normal)")
    b.set_yscale("log"); b.set_yticks([1, 2, 5, 10]); b.set_yticklabels(["1", "2", "5", "10"])
    b.set_title("2. The star brightens, smooth and symmetric", loc="left", fontsize=12, color=INK)
    b.text(0.25, 9, "closer pass, bigger spike", color=ACC, fontsize=9)
    c_ = ax[2]; t = np.linspace(-40, 40, 4000)
    for u0, c in U0S:
        uE, uN = t, np.full_like(t, u0); k = 1 / (uE ** 2 + uN ** 2 + 2)
        c_.plot(uE * k, uN * k, color=c, lw=2.2)
    c_.plot(0, 0, "*", ms=14, color="#f2b705", mec=INK, mew=0.6)
    c_.set_aspect("equal"); c_.set_xlabel("sideways shift (Einstein angles)"); c_.set_ylabel("shift (Einstein angles)")
    c_.set_title("3. Its position wobbles a little", loc="left", fontsize=12, color=INK)
    fig.tight_layout(); fig.savefig(OUT / "lensing.png", dpi=110); plt.close(fig)


def sky():
    t = pd.read_csv(DATA / "ml_shortlist.csv")
    fig = plt.figure(figsize=(13, 6.2)); a = fig.add_subplot(111, projection="aitoff")
    lr = lambda l: -np.radians(((l + 180) % 360) - 180)
    for bk, kw in (("B", dict(s=6, c="#c3c9d4", label="tier B (weaker evidence)")),
                   ("known", dict(s=22, c=SKY, marker="s", label="already known events (recovered)")),
                   ("alerted", dict(s=26, c="#e3a21a", marker="D", label="alerted by Gaia, never followed up")),
                   ("A", dict(s=90, c=ACC, marker="*", edgecolors=INK, linewidths=0.4, label="tier A: new, strong (47)"))):
        d = t[t.bucket == bk]; a.scatter(lr(d.l), np.radians(d.b), zorder=3 if bk == "A" else 2, **kw)
    a.set_xticklabels([f"{x}°" for x in (150, 120, 90, 60, 30, 0, 330, 300, 270, 240, 210)], fontsize=8, color="#5b6375")
    a.grid(alpha=0.3); a.legend(loc="lower center", bbox_to_anchor=(0.5, -0.2), ncol=2, fontsize=9, frameon=False)
    a.annotate("Galactic centre", xy=(0, 0), xytext=(0, np.radians(-30)), ha="center", fontsize=9, color=INK,
               arrowprops=dict(arrowstyle="->", color=INK, lw=0.8))
    fig.tight_layout(); fig.savefig(OUT / "sky.png", dpi=110); plt.close(fig)


def gallery(ids):
    s = pd.read_csv(DATA / "ml_survivors.csv").set_index("source_id")
    ph = pd.read_parquet(DATA / "ext" / "physical_survivors.parquet").set_index("source_id")
    v = pd.read_parquet(DATA / "ml_vet_sofar.parquet").set_index("source_id")
    fig, axs = plt.subplots(3, 4, figsize=(15, 9))
    for ax, sid in zip(axs.flat, ids):
        r, p = s.loc[sid], ph.loc[sid]; w = max(4 * p.tE_phys, 60)
        stem = v.loc[sid, "file"].replace("data/", "").replace("/", "__").replace(".parquet", "")
        lc = pd.read_parquet(DATA / "ml_scan" / f"{stem}.lc.parquet"); lc = lc[lc.source_id == sid]
        t, f = lc.g_obs_time.to_numpy(float) + 55197.0, lc.g_flux.to_numpy(float); ok = np.isfinite(t) & (f > 0)
        t, m = t[ok], -2.5 * np.log10(f[ok]); base = np.median(m[np.abs(t - r.t0_mjd) > w])
        z = ext_ztf.load(sid, r.ra, r.dec)
        if z is not None and len(z):
            for band, col in (("zg", "#2a9d8f"), ("zr", "#e76f51")):
                d = z[(z.filtercode == band) & (np.abs(z.mjd - r.t0_mjd) < 2.5 * w)]
                dd = z[(z.filtercode == band) & (np.abs(z.mjd - r.t0_mjd) > w)]
                if len(d) < 5 or len(dd) < 5: continue
                ax.plot(d.mjd - r.t0_mjd, d.mag - np.median(dd.mag), ".", ms=3, color=col, alpha=0.6)
        pth = DATA / "ext" / "asassn" / str(sid) / "lc.csv"
        if pth.exists():
            try:
                a = ext_asassn.read_lc(pth); a = a[(a.quality == 0) & (a.flux > 0)]
                d = a[np.abs(a.mjd - r.t0_mjd) < 2.5 * w]; dd = a[np.abs(a.mjd - r.t0_mjd) > w]
                if len(d) > 5 and len(dd) > 5:
                    mm = -2.5 * np.log10(d.flux); ax.plot(d.mjd - r.t0_mjd, mm - np.median(-2.5 * np.log10(dd.flux)), ".", ms=2, color="#7b6cd9", alpha=0.35)
            except Exception:
                pass
        sel = np.abs(t - r.t0_mjd) < 2.5 * w
        ax.plot(t[sel] - r.t0_mjd, m[sel] - base, "o", ms=4, color=INK, zorder=5)
        tt = np.linspace(-2.5 * w, 2.5 * w, 800)
        mod = -2.5 * np.log10(microlens.magnification(np.hypot(p.u0_phys, tt / p.tE_phys))); ax.plot(tt, mod, color=ACC, lw=1.6, zorder=4)
        ax.set_ylim(0.3, min(mod.min(), (m[sel] - base).min()) - 0.15); ax.set_xlim(-2.5 * w, 2.5 * w)
        yr = 2000 + (r.t0_mjd - 51544.5) / 365.25
        ax.set_title(f"{sid}\nG {r.phot_g_mean_mag:.1f}, peak {yr:.1f}, tE {p.tE_phys:.0f} d", fontsize=8.5, loc="left", color=INK)
        ax.tick_params(labelsize=8)
    for ax in axs[-1]: ax.set_xlabel("days from peak", fontsize=9)
    for ax in axs[:, 0]: ax.set_ylabel("brighter (mag)", fontsize=9)
    fig.tight_layout(); fig.savefig(OUT / "gallery.png", dpi=105); plt.close(fig)


def check():
    o = pd.read_parquet(gaia.ROOT / "results" / "ml_astrolens_known.parquet").merge(
        pd.read_parquet(DATA / "ext" / "astrolens_known_in.parquet")[["source_id", "thetaE_gaia", "thetaE_gaia_err"]], on="source_id")
    fig, a = plt.subplots(figsize=(6.4, 5.6)); mx = 1.15 * max(o.thetaE_gaia.max(), (o.theta_E / 1.25).max())
    a.plot([0, mx], [0, mx], color=MUTE, lw=1, ls="--"); a.text(mx * 0.62, mx * 0.55, "perfect agreement", color="#5b6375", fontsize=9, rotation=38)
    a.errorbar(o.thetaE_gaia, o.theta_E / 1.25, xerr=o.thetaE_gaia_err, yerr=o.theta_E_err / 1.25, fmt="o", color=SKY, ms=7, lw=1)
    a.set_xlim(0, mx); a.set_ylim(0, mx); a.set_xlabel("Gaia team's Einstein angle (mas)"); a.set_ylabel("our measurement (mas)")
    a.set_title("Our wobble method on 15 known events", loc="left", fontsize=12, color=INK)
    fig.tight_layout(); fig.savefig(OUT / "check.png", dpi=110); plt.close(fig)


def targets():
    f = pd.read_csv(gaia.ROOT / "results" / "ml_followup_resolvable.csv").head(3)
    fig, a = plt.subplots(figsize=(9, 5)); yrs = np.linspace(2015, 2035, 200)
    for (_, r), c in zip(f.iterrows(), [ACC, SKY, "#e3a21a"]):
        th, th_e = [float(x) for x in r.thetaE_mas.split("+-")]
        mu, mu_lo, mu_hi = r.mu_rel_masyr, r.mu_rel_masyr * (1 - th_e / th), r.mu_rel_masyr * (1 + th_e / th)
        d = np.clip(yrs - r.peak, 0, None)
        a.fill_between(yrs, d * mu_lo, d * mu_hi, color=c, alpha=0.15); a.plot(yrs, d * mu, color=c, lw=2.2, label=f"{r.source_id} (G {r.G})" + ("  blended, very uncertain" if r.fs < 0.2 else ""))
    a.axhspan(0, 60, color="#eef0f4", zorder=0); a.text(2015.3, 30, "too close to separate", color="#5b6375", fontsize=9)
    a.axhline(60, color=MUTE, lw=1); a.text(2015.3, 66, "Keck / VLT adaptive optics, JWST: about 60 mas", color="#5b6375", fontsize=9)
    a.axvline(2027, color=INK, lw=0.8, ls=":"); a.text(2027.2, 395, "2027", fontsize=9, color=INK)
    a.set_xlim(2015, 2035); a.set_ylim(0, 420); a.set_xticks(range(2015, 2036, 5)); a.set_xlabel("year"); a.set_ylabel("lens to star separation (mas)")
    a.legend(frameon=False, fontsize=9, loc="upper left"); a.set_title("When a big telescope can see the lens on its own", loc="left", fontsize=12, color=INK)
    fig.tight_layout(); fig.savefig(OUT / "targets.png", dpi=110); plt.close(fig)


if __name__ == "__main__":
    lensing(); sky(); check(); targets()
    A = pd.read_csv(DATA / "ml_shortlist.csv"); A = A[A.bucket == "A"]
    want = [5860226830983258112, 3080710501610459776, 2143471976747794176, 4312500490714787200, 4294222037608168320,
            4154406141833036416, 2004068848837810048, 4504445705863711232, 2024931978890655232, 4120367259100252288,
            4294205918563978240, 2088993821291038464]
    gallery([x for x in want if x in set(A.source_id)][:12])
