#!/bin/bash
# E7 and E8 on folds 1-3 (D27). Needs each fold's E6 selection and E4 pretrained reading,
# so it waits for run_phase3_folds.sh to finish.
cd "$(dirname "$0")"
PY="../.venv/bin/python -W ignore"
until grep -q "PHASE 3 FOLDS DONE" ../logs/phase3_folds.log; do
  grep -q "not starting" ../logs/phase3_folds.log && { echo "phase 3 queue did not start; not starting"; exit 1; }
  sleep 300
done
echo "=== phase 3b folds start: $(date)"
for f in 1 2 3; do
  NTHREADS=4 $PY s12_e7_geometry.py $f || echo "FAILED E7 fold $f"
  NTHREADS=4 $PY s13_e8_t1probe.py $f || echo "FAILED E8 fold $f"
done
echo "=== PHASE 3B FOLDS DONE $(date)"
