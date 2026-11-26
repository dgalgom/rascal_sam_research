#!/bin/bash
# Runs the WSP pipeline for each fold as soon as its baseline training finishes,
# then builds the final report. Usage: [SEG=sam_bbox|sam_mask] bash run_wsp_pipeline.sh 1 2 3
# SEG (default experts) is read by common.py; results go to results/<SEG>/ for SAM conditions (D30).
cd "$(dirname "$0")"
export SEG=${SEG:-experts}
PY="../.venv/bin/python -W ignore"
for f in "$@"; do
  H=../runs/${SEG}/fold_${f}/seed_42/history.csv
  until [ -f "$H" ]; do
    pgrep -f s02_train_baseline >/dev/null || { [ -f "$H" ] || { echo "training died before fold $f"; exit 1; }; }
    sleep 30
  done
  echo "=== [$SEG] fold $f: $(date)"
  NTHREADS=4 $PY s03_extract.py $f && $PY s04_read_weights.py $f && $PY s05_head_edits.py $f \
    && NTHREADS=4 $PY s06_backbone_edits.py $f || echo "FAILED fold $f"
done
$PY s07_report.py && echo "=== REPORT DONE $(date)" && $PY s08_compare.py && echo "=== COMPARISON DONE $(date)"
