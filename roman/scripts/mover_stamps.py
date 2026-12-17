"""Stamps of each exposure around known-asteroid predicted positions (for a visual check)."""
import json, os, sys
import numpy as np
from PIL import Image, ImageDraw
from romanscan import movers, known

set_path, out_png = sys.argv[1], sys.argv[2]
exp = json.load(open(set_path)); folder = os.path.dirname(set_path)
loaded = []
for e in exp:
    data, err, dq, w, meta = movers.load_exposure(os.path.join(folder, e["obs_id"] + "_cal.asdf"))
    loaded.append((e, data, w, 0.5 * (meta["t_start"] + meta["t_end"])))
tmid = float(np.mean([l[3] for l in loaded]))
rows = known.parse(known.known_in_field(tmid, 266.999, -28.948, half_width_deg=0.15))
stamps = []
for r in sorted(rows, key=lambda r: float(r["vmag"] or 99)):
    for e, data, w, t in loaded:
        dt_h = (t - tmid) * 24
        ra = r["ra"] + float(r["rate_ra"]) * dt_h / 3600 / np.cos(np.radians(r["dec"]))
        dec = r["dec"] + float(r["rate_dec"]) * dt_h / 3600
        x, y = w.invert(ra, dec)
        if not (np.isfinite(x) and 40 < x < 4048 and 40 < y < 4048):
            continue
        x, y = int(round(float(x))), int(round(float(y)))
        s = data[y - 40:y + 41, x - 40:x + 41]
        lo, hi = np.nanpercentile(s, [10, 99.5])
        im = Image.fromarray((np.clip((s - lo) / (hi - lo + 1e-9), 0, 1) * 255).astype(np.uint8)[::-1]).resize((243, 243), Image.NEAREST).convert("RGB")
        d = ImageDraw.Draw(im); d.ellipse((121 - 12, 121 - 12, 121 + 12, 121 + 12), outline=(0, 255, 0))
        d.text((3, 3), f"{r['name'][:18]} V{r['vmag']}", fill=(0, 255, 0)); d.text((3, 228), e["obs_id"][-10:], fill=(0, 255, 0))
        stamps.append(im)
S = Image.new("RGB", (243 * 6, 243 * ((len(stamps) + 5) // 6)))
for i, im in enumerate(stamps):
    S.paste(im, ((i % 6) * 243, (i // 6) * 243))
S.save(out_png); print(len(stamps), "stamps")
