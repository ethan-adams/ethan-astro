"""Fetch Gaia DR4 epoch photometry for every event in gaiadr4.vari_microlensing (the control set)."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import pandas as pd
from parallax import gaia

ml = pd.read_parquet(gaia.ROOT / "data" / "ml_known.parquet")
got = gaia.epoch(ml.source_id.astype(int).tolist(), "EPOCH_PHOTOMETRY", batch=50, workers=3)
print("done", len(got), "of", len(ml))
