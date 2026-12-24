"""Progress bar for the whole-sky microlensing scan: uv run python gaia/scripts/ml_progress.py"""
from pathlib import Path
import pandas as pd
D = Path(__file__).resolve().parents[2] / "data"
s = pd.read_csv(D / "ml_scan" / "_stats.csv", header=None, names=["f", "n", "n20", "cand", "dl", "tot"])
N = 33470
last = [l for l in (D / "ml_all.log").read_text().split("\n") if l.startswith("[")][-1]
rate = int(last.split("/")[0][1:]) / float(last.split()[1].rstrip("s]"))
p = len(s) / N
print(f"[{'#' * int(p * 40):-<40}] {len(s)}/{N} files ({p:.1%}), {s.n.sum() / 1e6:,.0f}M stars screened, "
      f"about {(N - len(s)) / rate / 3600:.0f} h left")
