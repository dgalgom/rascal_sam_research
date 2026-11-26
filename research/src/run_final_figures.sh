#!/bin/bash
# After run_after_phase2.sh ends: refresh per-condition report figures whose titles were stale (D33).
cd "$(dirname "$0")"; PY=../.venv/bin/python
until grep -qE "S14 FINAL DONE|FAILED" ../logs/after_phase2.log; do sleep 120; done
echo "=== final figure refresh start: $(date)"
SEG=sam_bbox OMP_NUM_THREADS=4 $PY -W ignore s07_report.py > ../logs/s07_sam_bbox_refresh.log 2>&1 \
  && echo "=== s07 sam_bbox refreshed: $(date)" || echo "FAILED s07 sam_bbox"
echo "=== ALL FIGURES DONE $(date)"
