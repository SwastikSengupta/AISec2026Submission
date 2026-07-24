#!/usr/bin/env bash
# SFCD: regenerate every result, table, and figure with one command.
# Usage: bash run_all.sh
set -euo pipefail
cd "$(dirname "$0")"

if [ ! -f data/KDDTrain+.txt ] || [ ! -f data_unsw/train.csv ]; then
  echo "[0/8] datasets not found; downloading"; bash data/download.sh
fi

echo "[1/8] core experiment (CV, weight search, single test pass)";        python3 run_experiments.py
echo "[2/8] ablation + isolation-forest distribution analysis";            python3 ablation_and_iso_analysis.py
echo "[3/8] McNemar, bootstrap/Wilson intervals, family tests, figures";   python3 full_analysis.py
echo "[4/8] verified literature comparison + 7-seed robustness";           python3 lit_and_robustness.py
echo "[5/8] SFCD support-novelty + frequency controls (NSL-KDD)";          python3 sfcd_analysis.py
echo "[6/8] SFCD decomposition stability (scaling/seed perturbations)";    python3 sfcd_stability.py
echo "[7/8] SFCD external validation on UNSW-NB15";                        python3 unsw_sfcd.py
echo "[8/8] capacity ladder (does higher capacity help?)";                 python3 capacity_ladder.py
echo "DONE. See reference_outputs/ for the values reported in the paper."
