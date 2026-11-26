#!/bin/bash
# Phase 2 (DECISION_LOG D30): SAM bbox and SAM mask conditions, seed 42, same folds and dev
# splits as the expert condition. Waits for the input-std retrain to end (one training process
# at a time, D2). After each condition's training, its WSP pipeline (s03-s06) and reports
# (s07 report, s08 comparison package) run in the background while the next condition trains.
cd "$(dirname "$0")"
PY="../.venv/bin/python -W ignore"
until grep -qiE "RETRAIN DONE|FAILED|not starting" ../logs/train_inputstd.log 2>/dev/null; do sleep 120; done
echo "=== phase 2 start: $(date)"
for seg in sam_bbox sam_mask; do
  echo "=== [$seg] training start: $(date)"
  SEG=$seg $PY s02_train_baseline.py 0 1 2 3 || { echo "FAILED training $seg"; continue; }
  echo "=== [$seg] training done: $(date)"
  SEG=$seg bash run_wsp_pipeline.sh 0 1 2 3 > ../logs/phase2_wsp_${seg}.log 2>&1 &
done
wait
grep -h "FAILED" ../logs/phase2_wsp_*.log && echo "=== PHASE 2 FINISHED WITH FAILURES $(date)" || echo "=== PHASE 2 DONE $(date)"
