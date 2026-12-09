#!/bin/bash
# Stage 2 (user go-ahead 2026-12-04): after PILOT_DONE, MedSigLIP I0 then MedGemma I0 with the pilot-chosen settings.
# Stops (no MedGemma run) if the pilot gate fails. Label-free. Logs in logs/medgemma2_pilot/.
cd "$(dirname "$0")/.." || exit 1
PY=../envs/medgemma2/bin/python
OUT=../logs/medgemma2_pilot
until grep -q PILOT_DONE $OUT/status.txt 2>/dev/null; do sleep 60; done
eval "$($PY src/medgemma_decide.py)"
echo "decision GATE=$GATE SOFT=$SOFT DTYPE=$DTYPE $(date +%T)" >> $OUT/status.txt
if [ ! -f cache/medsiglip_P0_I0_full.npz ]; then
  $PY src/extract_medsiglip.py --conds I0_full --threads 14 > ../logs/extract_medsiglip_I0.log 2>&1
  echo "medsiglip exit $? $(date +%T)" >> $OUT/status.txt
fi
if [ "$GATE" = "1" ]; then
  for try in 1 2 3; do  # resumes from saved shards
    $PY src/extract_medgemma2.py --cond I0_full --soft $SOFT --dtype $DTYPE --threads 14 >> ../logs/extract_medgemma2_I0.log 2>&1
    rc=$?; echo "medgemma try $try exit $rc $(date +%T)" >> $OUT/status.txt
    [ $rc -eq 0 ] && break; sleep 120
  done
else
  echo "medgemma NOT run: pilot gate failed (see decision.json)" >> $OUT/status.txt
fi
echo "FULL_DONE $(date +%F\ %T)" >> $OUT/status.txt
