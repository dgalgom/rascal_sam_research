#!/bin/bash
# Non-WSP comparator for E6a (DECISION_LOG D25): retrain seed 42 with masked per-image input
# standardisation. Waits for the Phase 1b seed training (run_extra_seeds.sh) to finish.
cd "$(dirname "$0")"
PY="../.venv/bin/python -W ignore"
LOG=../logs/train_seeds.log
until grep -q "ALL SEEDS DONE" $LOG; do
  grep -q "FAILED" $LOG && { echo "seed training failed; not starting"; exit 1; }
  sleep 120
done
echo "=== input-std retrain start: $(date)"
$PY s02_train_baseline.py --seed 42 --input-std 0 1 2 3 || { echo "FAILED input-std"; exit 1; }
echo "=== INPUT-STD RETRAIN DONE $(date)"
