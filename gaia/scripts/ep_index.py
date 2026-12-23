"""Index the Gaia DR4 bulk epoch-photometry files: source_id range of every row group.

Reads only each parquet footer (two small HTTP range requests per file), so the 7.1 TB
archive is indexed in minutes. Output: data/ep_index.parquet with one row per row group."""
import io, struct, sys, time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import pandas as pd, pyarrow.parquet as pq, requests

ROOT = Path(__file__).resolve().parents[1]
BASE = "https://cdn.gea.esac.esa.int/Gaia/gdr4/Photometry/EpochPhotometry/"
files = [l.split("\t") for l in (ROOT / "data" / "ep_file_sizes.txt").read_text().split("\n") if l.strip()]
S = requests.Session()

def one(item):
    rel, size = item[0].lstrip("./"), int(item[1])
    for attempt in range(5):
        try:
            n = struct.unpack("<i", S.get(BASE + rel, headers={"Range": "bytes=-8"}, timeout=60).content[:4])[0]
            md = pq.read_metadata(io.BytesIO(b"PAR1" + S.get(BASE + rel, headers={"Range": f"bytes=-{n + 8}"}, timeout=60).content))
            out = []
            for g in range(md.num_row_groups):
                rg = md.row_group(g)
                st = next(rg.column(i) for i in range(rg.num_columns) if rg.column(i).path_in_schema == "source_id").statistics
                out.append(dict(file=rel, size=size, rg=g, rows=rg.num_rows, sid_min=st.min, sid_max=st.max))
            return out
        except Exception as ex:
            time.sleep(2 ** attempt)
    return [dict(file=rel, size=size, rg=-1, rows=0, sid_min=-1, sid_max=-1)]

t = time.time(); rows = []
with ThreadPoolExecutor(16) as ex:
    for i, r in enumerate(ex.map(one, files)):
        rows += r
        if i % 2000 == 0:
            print(i, len(files), f"{time.time() - t:.0f}s", flush=True)
d = pd.DataFrame(rows)
d.to_parquet(ROOT / "data" / "ep_index.parquet")
print("done", len(files), "files", (d.rg < 0).sum(), "failed", f"{time.time() - t:.0f}s")
