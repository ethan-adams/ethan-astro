"""Lane 4 probe, step 1: pull the DR4 asteroid-satellite tables and the known-binary lists.

Writes small files under data/lane4/ (gitignored):
  detections.parquet   gaiadr4.astrometric_satellite_detections, all rows (1,200)
  phys_model.parquet   gaiadr4.astrometric_satellite_phys_model, all rows (719)
  sso_source.parquet   sso_source rows (name, H, spin period) for the 718 detected asteroids
  johnston_confirmed.csv   one row per (primary, companion) from Johnston's summary table
  johnston_reports.csv     unconfirmed / suggested companions ("Other reports" page)

External pages are downloaded once into data/lane4/ext/ and parsed from there:
  https://www.johnstonsarchive.net/astro/astmoontable.html     (confirmed, updated 2026-11-27)
  https://www.johnstonsarchive.net/astro/asteroidmoonsq.html   (other reports, updated 2026-11-13)

Run: PYTHONPATH=. uv run python scripts/lane4_fetch.py
"""
from __future__ import annotations

import html
import re
from pathlib import Path

import numpy as np
import pandas as pd
import requests

from parallax.gaia import query

ROOT = Path(__file__).resolve().parents[1]
D = ROOT / "data" / "lane4"
EXT = D / "ext"
EXT.mkdir(parents=True, exist_ok=True)

JOHNSTON = {
    "johnston_astmoontable.html": "https://www.johnstonsarchive.net/astro/astmoontable.html",
    "johnston_asteroidmoonsq.html": "https://www.johnstonsarchive.net/astro/asteroidmoonsq.html",
}


def lower(df: pd.DataFrame) -> pd.DataFrame:
    df.columns = [c.lower() for c in df.columns]
    return df


def gaia_tables() -> None:
    det = lower(query("SELECT * FROM gaiadr4.astrometric_satellite_detections"))
    phys = lower(query("SELECT * FROM gaiadr4.astrometric_satellite_phys_model"))
    src = lower(query(
        "SELECT DISTINCT s.source_id, s.number_mp, s.denomination, s.extrapolated_mag, "
        "s.spin_period, s.spin_period_error, s.n_observations, s.arc_length "
        "FROM gaiadr4.sso_source AS s JOIN gaiadr4.astrometric_satellite_phys_model AS p "
        "ON s.source_id = p.source_id"
    ))
    det.to_parquet(D / "detections.parquet")
    phys.to_parquet(D / "phys_model.parquet")
    src.to_parquet(D / "sso_source.parquet")
    print(f"detections {len(det)} rows / {det.source_id.nunique()} asteroids; "
          f"phys_model {len(phys)}; sso_source {len(src)}")


def _get(name: str) -> str:
    p = EXT / name
    if not p.exists():
        r = requests.get(JOHNSTON[name], headers={"User-Agent": "research-script"}, timeout=60)
        r.raise_for_status()
        p.write_bytes(r.content)
    return p.read_text(errors="ignore")


def _rows(text: str, cell_tag: str = "td") -> list[list[str]]:
    out = []
    for r in re.findall(r"<tr.*?(?=<tr|</table)", text, flags=re.S):
        cells = re.findall(rf"<{cell_tag}[^>]*>(.*?)(?=<t[dh]|</tr|$)", r, flags=re.S)
        out.append([html.unescape(re.sub(r"<[^>]+>", "", c)).strip() for c in cells])
    return out


def _num(s: str) -> float:
    m = re.search(r"[-+]?\d*\.?\d+", s.replace(",", ""))
    return float(m.group()) if m else np.nan


def johnston() -> None:
    rows = []
    last = None
    for c in _rows(_get("johnston_astmoontable.html")):
        if len(c) < 12:
            continue
        name = c[0]
        m = re.match(r"\((\d+)\)\s*(.*)", name)
        if not m and not name and last is not None:  # continuation row: extra companion
            m = last
        if not m:
            continue
        last = m
        rows.append(dict(
            number_mp=int(m.group(1)), name=m.group(2), companion=c[1], dyn_type=c[2],
            d_primary_km=_num(c[6]), rot_period_h=_num(c[7]), sep_km=_num(c[8]),
            orb_period_d=_num(c[9]), d_secondary_km=_num(c[10]), method=c[11],
        ))
    conf = pd.DataFrame(rows)
    conf.to_csv(D / "johnston_confirmed.csv", index=False)

    rep = []
    for c in _rows(_get("johnston_asteroidmoonsq.html")):
        if len(c) < 13 or not c[0].isdigit():
            continue
        rep.append(dict(number_mp=int(c[0]), name=c[1], method=c[10], reported_by=c[11],
                        ref=c[12], notes=c[13] if len(c) > 13 else ""))
    rep = pd.DataFrame(rep)
    rep.to_csv(D / "johnston_reports.csv", index=False)
    print(f"johnston confirmed rows {len(conf)} ({conf.number_mp.nunique()} numbered primaries); "
          f"reports {len(rep)} ({rep.number_mp.nunique()} numbered)")


if __name__ == "__main__":
    gaia_tables()
    johnston()
