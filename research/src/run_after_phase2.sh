#!/bin/bash
# D32: after Phase 2 ends -> all-models calibration / 2×2 figures (s14) -> input-standardised retrain
# for seeds 123 and 7 (D25 comparator, now 3 seeds) -> s14 again so the 3-seed retrain is included.
cd "$(dirname "$0")"
PY="../.venv/bin/python -W ignore"
until grep -qE "PHASE 2 (DONE|FINISHED)" ../logs/phase2.log; do sleep 120; done
echo "=== s14 (post phase 2): $(date)"
OMP_NUM_THREADS=4 $PY s14_all_models_figures.py > ../logs/s14_all_models.log 2>&1 || echo "FAILED s14"
echo "=== input-std retrain seeds 123, 7 start: $(date)"
for s in 123 7; do
  $PY s02_train_baseline.py --seed $s --input-std 0 1 2 3 || { echo "FAILED input-std seed $s"; exit 1; }
done
echo "=== INPUT-STD SEEDS DONE $(date)"
OMP_NUM_THREADS=4 $PY s14_all_models_figures.py > ../logs/s14_all_models_final.log 2>&1 && echo "=== S14 FINAL DONE $(date)" || echo "FAILED s14 final"
