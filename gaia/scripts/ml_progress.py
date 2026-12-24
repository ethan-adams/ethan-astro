"""Progress bar for the whole-sky microlensing scan: uv run python gaia/scripts/ml_progress.py"""
from pathlib import Path
import pandas as pd
D = Path(__file__).resolve().parents[2] / "data"
s = pd.read_csv(D / "ml_scan" / "_stats.csv", header=None, names=["f", "n", "n20", "cand", "dl", "tot"])
N = 33470
# rate over the latest run only: the counter restarts at each resume, and skipped files finish instantly
lines = [l for l in (D / "ml_all.log").read_text().split("\n") if l.startswith("[")]
run = []
for l in lines:
    n, el = int(l.split("/")[0][1:]), float(l.split()[1].rstrip("s]"))
    run = [] if run and n < run[-1][0] else run
    run.append((n, el))
(n0, e0), (n1, e1) = run[min(len(run) - 1, 50)], run[-1]
rate = (n1 - n0) / max(e1 - e0, 1)
p = len(s) / N
print(f"[{'#' * int(p * 40):-<40}] {len(s)}/{N} files ({p:.1%}), {s.n.sum() / 1e6:,.0f}M stars screened, "
      f"about {(N - len(s)) / rate / 3600:.0f} h left")
