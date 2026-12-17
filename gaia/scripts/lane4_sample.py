"""Lane 4 probe, step 3a: fix the TOP / KNOWN / CONTROL samples (pre-registered in
docs/research/lane4-probe.md Sec. 1). Deterministic: seed 20261203.

Needs lane4_fetch.py and lane4_catalog.py. Writes results/lane4_sample.csv with one row per
window: group, source_id, number_mp, t0 transit_id (None for controls), Gaia period, etc.

Run: PYTHONPATH=. uv run python scripts/lane4_sample.py
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from parallax.gaia import query

ROOT = Path(__file__).resolve().parents[1]
D = ROOT / "data" / "lane4"
RES = ROOT / "results"
SEED = 20261203
N_TOP, N_KNOWN, N_CTRL = 30, 10, 10


def main() -> None:
    ast = pd.read_csv(RES / "lane4_asteroids.csv")  # best-SNR window per asteroid + class
    top = ast.sort_values("wobble_snr", ascending=False).head(N_TOP).assign(group="TOP")
    known = (ast[(ast.cls == "confirmed") & ~ast.source_id.isin(top.source_id)]
             .sort_values("wobble_snr", ascending=False).head(N_KNOWN).assign(group="KNOWN"))

    # Controls: numbered asteroids with no detection row, H-matched to random TOP members.
    det_ids = set(pd.read_parquet(D / "detections.parquet").source_id)
    h = top.extrapolated_mag.dropna()
    pool = query(
        "SELECT source_id, number_mp, denomination, extrapolated_mag, n_observations "
        "FROM gaiadr4.sso_source WHERE number_mp > 0 AND n_observations > 300 "
        f"AND extrapolated_mag BETWEEN {h.min() - 0.3:.2f} AND {h.max() + 0.3:.2f}"
    )
    pool.columns = [c.lower() for c in pool.columns]
    pool = pool[~pool.source_id.isin(det_ids)].sort_values("source_id").reset_index(drop=True)
    rng = np.random.default_rng(SEED)
    picks = []
    targets = rng.choice(h.to_numpy(), size=N_CTRL * 3, replace=True)  # spares if a fetch fails
    used = set()
    for hm in targets:
        cand = pool[~pool.source_id.isin(used)]
        cand = cand.iloc[(cand.extrapolated_mag - hm).abs().argsort()[:20]]
        r = cand.iloc[rng.integers(len(cand))]
        used.add(r.source_id)
        picks.append(dict(source_id=r.source_id, number_mp=r.number_mp,
                          denomination=r.denomination, extrapolated_mag=r.extrapolated_mag,
                          target_h=hm, group="CONTROL", cls="control"))
    ctrl = pd.DataFrame(picks)
    ctrl["ctrl_rank"] = np.arange(len(ctrl))

    cols = ["group", "source_id", "number_mp", "denomination", "cls", "transit_id",
            "wobble_period", "wobble_period_error", "confidence_interval_period",
            "wobble_amplitude", "wobble_snr", "p_value", "radius", "extrapolated_mag",
            "spin_period"]
    # 1e17 transit ids must never pass through float64 (it drops the last digits).
    for df in (top, known):
        df["transit_id"] = df.transit_id.astype("Int64")
    ctrl["transit_id"] = pd.array([pd.NA] * len(ctrl), dtype="Int64")
    s = pd.concat([top, known, ctrl], ignore_index=True)
    s = s[cols + [c for c in s.columns if c not in cols]]
    s.to_csv(RES / "lane4_sample.csv", index=False)
    print(s.groupby("group").size())
    print(f"control pool {len(pool)} asteroids, H {h.min():.2f}-{h.max():.2f}")


if __name__ == "__main__":
    main()
