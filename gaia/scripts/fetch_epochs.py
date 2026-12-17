"""Download (and cache) DR4 epoch astrometry for the gate and null samples.

Polite by construction: at most 3 requests in flight, 5 ids per request (the server answers with
a zip of per-source VOTables), retries with backoff, cached sources are skipped.
"""
from pathlib import Path

import pandas as pd

from parallax.gaia import epoch

RES = Path(__file__).resolve().parents[1] / "results"

if __name__ == "__main__":
    ids = []
    for f in ["gate_sample.csv", "null_sample.csv"]:
        ids += [int(s) for s in pd.read_csv(RES / f).source_id]
    got = epoch(ids, batch=5, workers=3)
    missing = [s for s in ids if s not in got]
    print(f"have {len(got)}/{len(ids)}; missing {missing}")
