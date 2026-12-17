"""Lane 4 probe, step 5: derived counts for docs/research/lane4-probe.md.

Reads results/lane4_periodograms.csv, results/lane4_catalog.json, results/lane4_known_periods.csv
and writes results/lane4_summary.json. Items marked "exploratory" were not pre-registered.

Run: PYTHONPATH=. uv run python scripts/lane4_summary.py
"""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"


def main() -> None:
    pg = pd.read_csv(RES / "lane4_periodograms.csv")
    cat = json.loads((RES / "lane4_catalog.json").read_text())
    kp = pd.read_csv(RES / "lane4_known_periods.csv")
    conf = pd.read_csv(ROOT / "data" / "lane4" / "johnston_confirmed.csv")

    top = pg[pg.group == "TOP"].copy()
    known = pg[pg.group == "KNOWN"].copy()
    ctrl = pg[(pg.group == "CONTROL") & (pg.outcome != "insufficient")].head(10)
    red = top[top.outcome == "re-detected"]

    # Exploratory: does the window cover at least one full cycle of Gaia's period?
    top["cycles"] = top.span_d * 24 / top.gaia_period_h
    red_c = top.loc[red.index, "cycles"]

    # KNOWN windows: is the Gaia period (which we tested) the literature orbital period?
    lit = conf.groupby("number_mp").orb_period_d.apply(lambda s: list(s.dropna() * 24))
    known["lit_periods_h"] = known.number_mp.map(lit)
    known["gaia_matches_lit"] = [
        any(abs(g - p) <= 0.1 * p for p in ps) for g, ps in zip(known.gaia_period_h, known.lit_periods_h)
    ]

    out = {
        "pre_registered": {
            "1_known_binary_period_agreement": {
                "asteroids_matched": cat["known"]["asteroids_any_window_match"],
                "asteroids_tested": cat["known"]["asteroids_with_listed_period_in_range"],
                "windows_matched": cat["known"]["windows_period_match_10pct"],
                "windows_tested": cat["known"]["windows_with_listed_period_in_range"],
                "threshold": ">= 50% of asteroids",
            },
            "2_top_redetection": {
                "re_detected": int((top.outcome == "re-detected").sum()),
                "n": int(len(top)),
                "significant_other_period": int((top.outcome == "significant, other period").sum()),
                "not_re_detected": int((top.outcome == "not re-detected").sum()),
                "threshold": ">= 30%",
            },
            "3_control_false_alarms": {
                "significant": int((ctrl.outcome == "significant").sum()),
                "n": int(len(ctrl)),
                "insufficient_skipped": int(((pg.group == "CONTROL") & (pg.outcome == "insufficient")).sum()),
                "significant_ids": ctrl.loc[ctrl.outcome == "significant", "number_mp"].astype(int).tolist(),
                "threshold": "<= 2 of 10",
            },
        },
        "top_redetected_by_prior_class": red.cls.value_counts().to_dict(),
        "top_redetected_none_ids": red.loc[red.cls == "none", "number_mp"].astype(int).tolist(),
        "top_gaia_p_ge_5pct": int((top.gaia_p_value_pct >= 5).sum()),
        "top_gaia_p_ge_5pct_redetected": int(((top.gaia_p_value_pct >= 5) & (top.outcome == "re-detected")).sum()),
        "top_period_match_any_fap": int((top.period_match == "match").sum()),
        "top_alias_of_6h_spin": int((top.period_match == "alias").sum()),
        "known_redetected": int((known.outcome == "re-detected").sum()),
        "known_our_peak_matches_gaia_any_fap": int((known.period_match == "match").sum()),
        "known_gaia_period_is_literature_period": int(known.gaia_matches_lit.sum()),
        "known_redetected_and_gaia_is_literature": int(
            ((known.outcome == "re-detected") & known.gaia_matches_lit).sum()),
        "known_redetected_ids": known.loc[known.outcome == "re-detected", "number_mp"].astype(int).tolist(),
        "exploratory": {
            "top_windows_less_than_one_cycle": int((top.cycles < 1).sum()),
            "top_redetected_less_than_one_cycle": int((red_c < 1).sum()),
            "top_redetected_none_less_than_one_cycle": int((red_c[red.cls == "none"] < 1).sum()),
            "top_redetected_at_least_1p5_cycles": int((red_c >= 1.5).sum()),
            "top_redetected_at_least_1p5_cycles_ids": red.loc[red_c >= 1.5, "number_mp"].astype(int).tolist(),
            "top_median_transits": float(top.n_transits.median()),
            "known_median_transits": float(known.n_transits.median()),
        },
    }
    (RES / "lane4_summary.json").write_text(json.dumps(out, indent=2))
    print(json.dumps(out, indent=2))
    print(known[["number_mp", "gaia_period_h", "lit_periods_h", "gaia_matches_lit", "outcome"]])


if __name__ == "__main__":
    main()
