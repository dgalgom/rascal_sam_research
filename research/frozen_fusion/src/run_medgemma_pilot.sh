#!/bin/bash
# M1 label-free pilot chain (D49). Runs detached; each step logs to logs/medgemma2_pilot/. No labels are read.
# Rerun 2026-12-09 after the attn_implementation crash. bf16 smoke test (p0_bf16_smoke.json): 155 s/img and
# cached-vs-full |diff| 0.09-0.14 (fails the 0.05 gate); fp32: 54 s/img, |diff| < 1e-5, 33 GB RAM -> fp32 per the dtype rule.
# Order: (1) fp32, 280 soft tokens, 2 NIH + 20 CDSL, cached-vs-full check on the 2 NIH images;
#        (2) fp32, 1120 soft tokens, 2 NIH + 5 CDSL (timing and answer drift).
cd "$(dirname "$0")/.." || exit 1
PY=../envs/medgemma2/bin/python
OUT=../logs/medgemma2_pilot
mkdir -p $OUT
NIH="models/public_examples/00000001_000.png models/public_examples/00027426_000.png"
LOC=$(cat "$1")
LOC5=$(echo "$LOC" | head -5)
echo "start $(date +%F\ %T)" > $OUT/status.txt
$PY src/extract_medgemma2.py --pilot $NIH $LOC --soft 280 --dtype fp32 --threads 14 --verify > $OUT/p1_fp32_280.jsonl 2> $OUT/p1.err
echo "p1 exit $? $(date +%T)" >> $OUT/status.txt
$PY src/extract_medgemma2.py --pilot $NIH $LOC5 --soft 1120 --dtype fp32 --threads 14 > $OUT/p2_fp32_1120.jsonl 2> $OUT/p2.err
echo "p2 exit $? $(date +%T)" >> $OUT/status.txt
echo "PILOT_DONE $(date +%F\ %T)" >> $OUT/status.txt
