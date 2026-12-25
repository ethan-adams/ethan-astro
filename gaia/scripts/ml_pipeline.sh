#!/bin/sh
# Whole post-scan vetting chain for the Gaia DR4 microlensing search. Run from the repo root.
set -e
P="uv run python -I"
$P gaia/scripts/ml_collect.py
$P gaia/scripts/ml_crossmatch.py data/ml_final_sofar.parquet data/ml_xm_sofar.parquet
$P gaia/scripts/ml_context.py data/ml_xm_sofar.parquet data/ml_ctx_sofar.parquet
$P gaia/scripts/ml_vet.py data/ml_ctx_sofar.parquet > /dev/null
$P gaia/scripts/ml_survivors.py
$P gaia/scripts/ext_catalogs.py
$P gaia/scripts/ext_asassn.py
$P gaia/scripts/ext_ztf.py
$P gaia/scripts/ml_combine.py > data/ml_combine.txt
$P -c "import pandas as pd; m=pd.read_parquet('data/ext/combined_survivors.parquet'); m[~m.out].to_parquet('data/ml_left.parquet')"
$P gaia/scripts/ml_physical.py data/ml_left.parquet data/ext/physical_survivors.parquet > /dev/null
$P gaia/scripts/ml_colour.py > data/ml_colour.txt
$P gaia/scripts/ml_xpcolour.py data/ml_survivors.csv data/ext/xpcolour_survivors.parquet > /dev/null
$P gaia/scripts/ext_ogle.py data/ml_survivors.csv data/ext/ogle_survivors.parquet > data/ml_ogle.txt
$P gaia/scripts/ext_kmtnet.py data/ml_survivors.csv data/ext/kmtnet_survivors.parquet > data/ml_kmtnet.txt
$P gaia/scripts/ext_simbad.py data/ml_survivors.csv data/ext/simbad_survivors.parquet
$P gaia/scripts/ml_shortlist.py > data/ml_shortlist.txt
echo done
