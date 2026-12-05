#!/usr/bin/env bash
# Repair of one cell of job 02: "negatives from the top 20" cannot supply 16 negatives per step once the shown and
# the gold passages are removed, so that run stopped.  Here: 8 negatives from the top 20 (the hardest negatives).
# About 2 minutes.  Output: results/ours/xr/e2/depth20/
source "${REPO:?}/extended_research/jobs/_env.sh"; free_gpu
for d in hotpotqa musique; do
  $PY -m earned_retrieval.adapter.train --inputs q --conds C1 C1-size-matched C2 G1 --no-save --dataset "$d" --neg-depth 20 --n-neg 8 --out-root results/ours/xr/e2/depth20
done
