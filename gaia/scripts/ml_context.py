"""What else Gaia DR4 says about each candidate: membership in the quasar, galaxy and variable-star
tables, a match in Gaia's own science-alert list, and the variability classifier's best class.
Usage: ml_context.py in.parquet out.parquet"""
import sys, time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np, pandas as pd
from parallax import gaia

MEMBER = ["qso_candidates", "galaxy_candidates", "vari_agn", "vari_yso", "vari_long_period_variable",
          "vari_eclipsing_binary", "vari_compact_companion", "vari_cepheid", "vari_rrlyrae", "vari_flaring_star",
          "vari_microlensing"]


def q(adql):
    for k in range(6):
        try:
            d = gaia.query(adql)
            d.columns = [c.lower() for c in d.columns]
            return d
        except Exception as ex:
            if k == 5:
                raise
            time.sleep(30)


def context(ids):
    ids = [int(i) for i in ids]
    out = pd.DataFrame({"source_id": ids})
    for i in range(0, len(ids), 300):
        pass
    chunks = [",".join(map(str, ids[i:i + 300])) for i in range(0, len(ids), 300)]
    for t in MEMBER:
        hit = set()
        for ch in chunks:
            hit |= set(q(f"SELECT source_id FROM gaiadr4.{t} WHERE source_id IN ({ch})").source_id.astype(np.int64))
        out[f"in_{t}"] = out.source_id.isin(hit)
    al = pd.concat([q(f"SELECT DISTINCT source_id, name FROM gaiadr4.science_alerts WHERE source_id IN ({ch})") for ch in chunks])
    out = out.merge(al.groupby("source_id").name.agg(",".join).rename("alert").reset_index(), on="source_id", how="left")
    cl = pd.concat([q("SELECT source_id, classifier_name, classifier_best_class_name, classifier_best_class_prob "
                      f"FROM gaiadr4.vari_classifier_result WHERE source_id IN ({ch})") for ch in chunks])
    if len(cl):
        cl = cl.sort_values("classifier_best_class_prob").drop_duplicates("source_id", keep="last")
        out = out.merge(cl[["source_id", "classifier_name", "classifier_best_class_name", "classifier_best_class_prob"]],
                        on="source_id", how="left")
    # Gaia's stellar parameters: hot stars and emission-line stars (Be stars mimic gentle lensing bumps)
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from ml_apcheck import ap
    out = out.merge(ap(ids), on="source_id", how="left")
    return out


if __name__ == "__main__":
    c = pd.read_parquet(sys.argv[1])
    x = context(c.source_id.unique())
    c = c.merge(x, on="source_id", how="left")
    c.to_parquet(sys.argv[2])
    cols = [k for k in x.columns if k.startswith("in_")]
    print(c.groupby("known")[cols].mean().T.round(2).to_string())
    print(c.groupby("known").alert.apply(lambda s: s.notna().mean()).round(2).to_string())
    print(pd.crosstab(c.classifier_best_class_name.fillna("none"), c.known).to_string())
