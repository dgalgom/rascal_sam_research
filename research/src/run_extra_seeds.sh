#!/bin/bash
# Phase 1b (DECISION_LOG D23): train the other two original ENSEMBLE_SEEDS, sequentially
# (parallel processes give no extra throughput on this server, D2). Resumable: finished
# (fold, seed) runs are skipped. Usage: nohup setsid bash run_extra_seeds.sh &
cd "$(dirname "$0")"
PY="../.venv/bin/python -W ignore"
for s in 123 7; do
  echo "=== seed $s start: $(date)"
  $PY s02_train_baseline.py --seed $s 0 1 2 3 || { echo "FAILED seed $s"; exit 1; }
  echo "=== seed $s done: $(date)"
done
echo "=== ALL SEEDS DONE $(date)"
