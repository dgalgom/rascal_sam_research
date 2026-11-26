#!/bin/bash
# Phase 3 on folds 1-3 (D26), after the Phase 1b seed training. Runs alongside the queued
# input-std retrain (memory-bandwidth bound: total throughput is shared, D2).
cd "$(dirname "$0")"
PY="../.venv/bin/python -W ignore"
until grep -q "ALL SEEDS DONE" ../logs/train_seeds.log; do
  grep -q "FAILED" ../logs/train_seeds.log && { echo "seed training failed; not starting"; exit 1; }
  sleep 120
done
echo "=== phase 3 folds start: $(date)"
for f in 1 2 3; do
  NTHREADS=4 $PY s09_e6_contrast.py $f || echo "FAILED E6 fold $f"
  NTHREADS=4 $PY s10_e4_read.py $f || echo "FAILED E4 fold $f"
  NTHREADS=4 $PY s10_e4_read.py --net pretrained $f || echo "FAILED E4-pre fold $f"
  NTHREADS=4 $PY s11_e5_amplify.py $f || echo "FAILED E5 fold $f"
done
echo "=== PHASE 3 FOLDS DONE $(date)"
