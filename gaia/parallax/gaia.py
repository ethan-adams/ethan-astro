"""Thin, cached access to the Gaia DR4 archive (TAP for tables, DataLink for epoch data).

Everything is remote. Results are cached under data/cache/ so re-running an analysis is
free and reproducible offline:

* TAP results: data/cache/tap_<hash>.parquet, keyed by a hash of the ADQL text.
* Epoch products: data/cache/<retrieval_type>_<source_id>.vot, the raw VOTable the
  DataLink server returned for that one source (byte-for-byte, so nothing is lost).

The archive is slow and shared (about 40 s per epoch-astrometry source the week of
release), so epoch() is polite: sequential by default, at most 3 requests in flight,
retries with exponential backoff, and it never re-downloads a cached source.
"""
from __future__ import annotations

import hashlib
import io
import re
import time
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pandas as pd
import requests
from astropy.io.votable import parse
from astropy.io.votable.exceptions import VOTableSpecError
from astropy.table import Table

TAP = "https://gea.esac.esa.int/tap-server/tap"
DATALINK = "https://gea.esac.esa.int/data-server/data"
RELEASE = "Gaia DR4"
ROOT = Path(__file__).resolve().parents[1]
CACHE = ROOT / "data" / "cache"
CACHE.mkdir(parents=True, exist_ok=True)


def _key(*parts: str) -> str:
    return hashlib.sha1("|".join(parts).encode()).hexdigest()[:16]


def _tap_post(adql: str, fmt: str, timeout: int, retries: int = 8) -> bytes:
    """POST a sync query. The archive often answers 502/503/504 for a while: back off and retry."""
    import time
    for attempt in range(retries):
        try:
            r = requests.post(
                f"{TAP}/sync",
                data={"REQUEST": "doQuery", "LANG": "ADQL", "FORMAT": fmt, "QUERY": adql},
                timeout=timeout,
            )
        except (requests.ConnectionError, requests.Timeout):
            if attempt == retries - 1: raise
            time.sleep(min(30 * (attempt + 1), 180)); continue
        if r.status_code in (502, 503, 504) and attempt < retries - 1:
            time.sleep(min(30 * (attempt + 1), 180)); continue
        r.raise_for_status()
        return r.content


def _parse_tap(blob: bytes) -> pd.DataFrame:
    vot = parse(io.BytesIO(blob))
    for info in vot.resources[0].infos if vot.resources else []:
        if info.name == "QUERY_STATUS" and info.value == "ERROR":
            raise RuntimeError(f"ADQL error: {info.content}")
    return vot.get_first_table().to_table().to_pandas()


def query(adql: str, *, cache: bool = True, timeout: int = 300) -> pd.DataFrame:
    """Run a synchronous ADQL query against gaiadr4 and return a DataFrame.

    Some DR4 columns are 2-D char arrays (e.g. nss_two_body_orbit.original_solution_types
    has arraysize "50x*") that astropy cannot decode in BINARY2. When that happens we
    re-request the plain TABLEDATA serialisation and read those columns as plain strings.
    """
    path = CACHE / f"tap_{_key(adql)}.parquet"
    if cache and path.exists():
        return pd.read_parquet(path)
    try:
        df = _parse_tap(_tap_post(adql, "votable", timeout))
    except VOTableSpecError:
        blob = _tap_post(adql, "votable_plain", timeout)
        blob = re.sub(rb'arraysize="\d+x\*?"', b'arraysize="*"', blob)
        df = _parse_tap(blob)
    if cache:
        df.to_parquet(path)
    return df


def columns(table: str) -> pd.DataFrame:
    return query(
        "SELECT column_name, datatype, unit, description FROM tap_schema.columns "
        f"WHERE table_name='gaiadr4.{table}'"
    )


# ---------------------------------------------------------------------------------------
# DataLink epoch products
# ---------------------------------------------------------------------------------------


def epoch_path(source_id: int, retrieval_type: str = "EPOCH_ASTROMETRY") -> Path:
    return CACHE / f"{retrieval_type.lower()}_{int(source_id)}.vot"


def _datalink_post(ids: list[int], retrieval_type: str, timeout: int) -> bytes:
    r = requests.post(
        DATALINK,
        data={
            "ID": ",".join(str(int(s)) for s in ids),
            "RETRIEVAL_TYPE": retrieval_type,
            "DATA_STRUCTURE": "DATAMODEL_STANDARD",
            "FORMAT": "votable",
            "RELEASE": RELEASE,
        },
        timeout=timeout,
    )
    r.raise_for_status()
    if r.content.lstrip()[:5].lower() == b"<html":
        raise RuntimeError(f"DataLink returned an HTML error page: {r.text[:400]}")
    return r.content


def _source_id_of(votable_bytes: bytes) -> list[int]:
    """Source ids announced in the PARAMs of a DataLink VOTable (one per TABLE)."""
    return [int(m) for m in re.findall(rb'name="source_id"[^>]*value="(\d+)"', votable_bytes)]


def split_datalink(blob: bytes) -> dict[int, bytes]:
    """Split a DataLink response into one raw VOTable per source.

    Handles the three shapes the service can return: a zip of per-source files, a single
    VOTable for one source, or one VOTable holding several RESOURCE/TABLE blocks (one per
    source). In the multi-table case each block is re-wrapped as a standalone VOTable.
    """
    out: dict[int, bytes] = {}
    if blob[:2] == b"PK":
        with zipfile.ZipFile(io.BytesIO(blob)) as z:
            for name in z.namelist():
                out.update(split_datalink(z.read(name)))
        return out
    ids = _source_id_of(blob)
    if len(ids) <= 1:
        if ids:
            out[ids[0]] = blob
        return out
    # Multi-table VOTable: cut at RESOURCE boundaries and re-wrap each one.
    head_end = blob.index(b"<RESOURCE")
    head = blob[:head_end]
    for res in re.findall(rb"<RESOURCE.*?</RESOURCE>", blob, flags=re.S):
        sids = _source_id_of(res)
        if len(sids) == 1:
            out[sids[0]] = head + res + b"\n</VOTABLE>\n"
    return out


def _fetch(ids: list[int], retrieval_type: str, retries: int, timeout: int) -> dict[int, Path]:
    delay = 10.0
    for attempt in range(retries + 1):
        try:
            parts = split_datalink(_datalink_post(ids, retrieval_type, timeout))
            got: dict[int, Path] = {}
            for sid, data in parts.items():
                p = epoch_path(sid, retrieval_type)
                p.write_bytes(data)
                got[sid] = p
            return got
        except Exception as ex:  # network, 5xx, timeouts
            if attempt == retries:
                print(f"[gaia.epoch] giving up on {ids}: {ex}")
                return {}
            print(f"[gaia.epoch] {ids} failed ({type(ex).__name__}: {str(ex)[:120]}); retry in {delay:.0f}s")
            time.sleep(delay)
            delay *= 2
    return {}


def epoch(
    source_ids: list[int],
    retrieval_type: str = "EPOCH_ASTROMETRY",
    *,
    batch: int = 1,
    workers: int = 1,
    retries: int = 4,
    timeout: int = 600,
) -> dict[int, Path]:
    """Fetch per-transit epoch products via DataLink and return {source_id: cached path}.

    Cached sources are never re-requested. batch > 1 sends several ids per request (the
    response is split per source); workers <= 3 caps parallel requests.
    """
    workers = max(1, min(int(workers), 3))
    out: dict[int, Path] = {}
    todo = []
    for sid in dict.fromkeys(int(s) for s in source_ids):
        p = epoch_path(sid, retrieval_type)
        if p.exists() and p.stat().st_size > 0:
            out[sid] = p
        else:
            todo.append(sid)
    chunks = [todo[i : i + batch] for i in range(0, len(todo), batch)]
    if workers == 1:
        for i, c in enumerate(chunks):
            t0 = time.time()
            out.update(_fetch(c, retrieval_type, retries, timeout))
            print(f"[gaia.epoch] {i + 1}/{len(chunks)} {c} {time.time() - t0:.0f}s")
    else:
        with ThreadPoolExecutor(workers) as ex:
            for got in ex.map(lambda c: _fetch(c, retrieval_type, retries, timeout), chunks):
                out.update(got)
    return out


def read_epoch(path: Path | str) -> tuple[Table, dict]:
    """Read one cached epoch VOTable. Returns (table, params) with params like ra0, dec0."""
    vot = parse(str(path))
    tab = vot.get_first_table()
    params = {p.name: p.value for p in tab.params}
    t = tab.to_table()
    return t, params
