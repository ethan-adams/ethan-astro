"""Teaching figures for the writeup: what difference imaging does, and the prediction test."""
import json, sys, warnings
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.path import Path
from reproject import reproject_interp
from romanscan import diffim
from romanscan.movers import exposure_key
warnings.filterwarnings("ignore")
OUT = sys.argv[1]
L2 = "data/roman/l2/"
arcs = json.load(open(L2 + "arcs.json"))["arcs"]
sets = {s: json.load(open(L2 + s)) for s in ("gc_61325_F106.json", "gc_61325_F129.json", "gc_61325_F158.json")}
cache = {}
def get(e):
    if e["obs_id"] not in cache:
        cache[e["obs_id"]] = diffim._load(L2 + e["obs_id"] + "_cal.asdf")
    return cache[e["obs_id"]]
def inside(sr, ra, dec):
    v = np.array([float(q) for q in sr.replace("POLYGON", "").replace("ICRS", "").split()]).reshape(-1, 2)
    return Path(v).contains_point((ra, dec))
def stamps(setname, t, ra, dec, half=40):
    """direct, template, difference cutouts centred on (ra, dec) in the exposure nearest time t"""
    exps = [e for e in sets[setname] if inside(e["s_region"], ra, dec)]
    T = min(exps, key=lambda e: abs(get(e)["t"] - t))
    tt = get(T); px, py = tt["wcs"].all_world2pix(ra, dec, 0); px, py = int(round(float(px))), int(round(float(py)))
    sl = (slice(py - half, py + half + 1), slice(px - half, px + half + 1))
    w = tt["wcs"][sl[0], sl[1]]
    direct = tt["sub"][sl]
    stack = []
    for O in exps:
        if exposure_key(O["obs_id"]) == exposure_key(T["obs_id"]):
            continue
        o = get(O)
        a, f = reproject_interp((o["sub"], o["wcs"]), w, shape_out=direct.shape, order="bilinear")
        a[f < 0.99] = np.nan; stack.append(a)
    tmpl = np.nanmedian(np.stack(stack), axis=0)
    return direct, tmpl, direct - tmpl, len(stack)
def show(ax, img, title, lo=None, hi=None, circle=None):
    if lo is None:
        lo, hi = np.nanpercentile(img, [5, 99.5])
    ax.imshow(img, origin="lower", cmap="gray", vmin=lo, vmax=hi, interpolation="nearest")
    if circle:
        c = img.shape[0] // 2
        ax.add_patch(plt.Circle((c, c), circle, fill=False, ec="#ff5c8a", lw=2))
    ax.set_title(title, color="white", fontsize=13, pad=6); ax.set_xticks([]); ax.set_yticks([])
plt.rcParams["figure.facecolor"] = "#0a2540"

if "--pred" not in sys.argv:
  pass
# 1. difference imaging on 439905
a = next(x for x in arcs if x["known"] and "439905" in x["known"])
i = 1
d, tm, df, n = stamps("gc_61325_F106.json", a["t"][i], a["ra"][i], a["dec"][i])
lo, hi = np.nanpercentile(d, [5, 99.5])
fig, ax = plt.subplots(1, 3, figsize=(12, 4.3))
show(ax[0], d, "1. One 60 s exposure", lo, hi, 7)
show(ax[1], tm, f"2. Template: median of {n} others", lo, hi, 7)
show(ax[2], df, "3. Subtract: only the mover is left", lo, hi, 7)
fig.tight_layout(); fig.savefig(OUT + "/diffim.png", dpi=110); plt.close(fig)

# 2. prediction test: known 403861 vs an unknown arc, both predicted into F158
def predict(arc, setname):
    t = np.array(arc["t"]); pr = np.polyfit(t - t.mean(), arc["ra"], 1); pd_ = np.polyfit(t - t.mean(), arc["dec"], 1)
    e = [x for x in sets[setname] if inside(x["s_region"], np.polyval(pr, 0), np.polyval(pd_, 0))] or sets[setname]
    for ex in sets[setname]:
        te = get(ex)["t"]; r, dd = np.polyval(pr, te - t.mean()), np.polyval(pd_, te - t.mean())
        if inside(ex["s_region"], r, dd):
            return te, r, dd, (te - t.max()) * 24, (te - t.mean()) * 24
F158 = list(np.load(L2 + "gc_61325_F158_diff.npz", allow_pickle=True)["res"])
known = next(x for x in arcs if x["known"] and "403861" in x["known"])
unk = next(x for x in arcs if not x["known"] and abs(x["rate_arcsec_hr"] - 43.51) < 0.1)
fig, ax = plt.subplots(1, 2, figsize=(8.4, 4.9))
for k, (arc, lab) in enumerate([(known, "Known asteroid 403861 (JPL: at the +)"), (unk, "Unknown arc")]):
    te, r, dd, dt, dtm = predict(arc, "gc_61325_F158.json")
    d, tm, df, n = stamps("gc_61325_F158.json", te, r, dd, half=40)
    sig = 1.4826 * np.nanmedian(np.abs(df - np.nanmedian(df)))
    lo, hi = -3 * sig, 10 * sig
    tol_px = (0.5 + 0.6 * dtm) / 0.11  # the loose tolerance that let the false match in
    show(ax[k], df, f"{lab}\npredicted {dt:.1f} h after its last sighting", lo, hi, circle=tol_px)
    ax[k].plot([40], [40], "+", color="#8fd3ff", ms=14, mew=2)
    # the trailed residual detection nearest the prediction, if any
    res = [x for x in F158 if abs(x["t"] - te) < 1e-4]
    best = None
    for x in res:
        sep_ = np.hypot((x["ra"] - r) * np.cos(np.radians(dd)), x["dec"] - dd) * 3600
        ok = (x["elong"] >= 1.3) & (sep_ < 0.5 + 0.6 * dtm)
        if ok.any():
            j = np.argmin(np.where(ok, sep_, 1e9)); best = (sep_[j], x["ra"][j], x["dec"][j])
    print(lab, "trailed detection in circle:", best)
    if best:
        tt = None
        for e in sets["gc_61325_F158.json"]:
            if e["obs_id"] in cache and abs(cache[e["obs_id"]]["t"] - te) < 1e-4 and inside(e["s_region"], r, dd):
                tt = cache[e["obs_id"]]
        px0, py0 = tt["wcs"].all_world2pix(r, dd, 0); px1, py1 = tt["wcs"].all_world2pix(best[1], best[2], 0)
        ax[k].annotate("false match", (40 + px1 - px0, 40 + py1 - py0), (40 + px1 - px0 + 14, 40 + py1 - py0 - 22), color="#ff5c8a",
                       fontsize=12, arrowprops=dict(arrowstyle="->", color="#ff5c8a", lw=1.8))
fig.tight_layout(); fig.savefig(OUT + "/prediction.png", dpi=110); plt.close(fig)
print("ok")
