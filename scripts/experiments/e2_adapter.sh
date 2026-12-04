#!/usr/bin/env bash
# E2 (RQ1, RQ3) -> Table 1(b): rank-16 query adapter under every label cell, size-matched, dev-selected, 3 seeds.
# Needs results/aggregated/<ds>_{train,test}_e5_subquery.jsonl.gz, the E1 attention file and the E5 index.
# SMOKE=1 runs two cells with a tiny grid (about a minute).  Log: logs/e2_<dataset>.log
set -euo pipefail; source "$(dirname "$0")/common.sh"
mkdir -p logs
for d in $DATASETS; do
  $PY -m earned_retrieval.adapter.train --dataset "$d" --retriever "$RETRIEVER" ${SMOKE:+--smoke} 2>&1 | tee "logs/e2_${d}${SMOKE:+_smoke}.log"
done
