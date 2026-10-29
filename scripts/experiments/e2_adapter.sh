#!/usr/bin/env bash
# E2 (RQ1, RQ3): rank-16 adapter under label conditions C1, C1p, C2, C3, C4 (size-matched), 3 seeds.
# Needs: train + test trajectories (E1 / E4 rollouts with $RETRIEVER) and the E1 attention file for C4.
set -euo pipefail; source "$(dirname "$0")/common.sh"
for d in $DATASETS; do
  train="results/baselines/${d}_train_${RETRIEVER}_subquery.jsonl"
  test="results/baselines/${d}_test_${RETRIEVER}_subquery.jsonl"
  attn="results/ours/attention/${d}_train_${RETRIEVER}.attn.jsonl"
  $PY -m earned_retrieval.adapter.labels --train "$train" --cond C1 C1p C2 C3 C4 --attention "$attn" --out-dir "results/ours/labels"
  for c in C1 C1p C2 C3 C4; do
    $PY -m earned_retrieval.adapter.train --cond "$c" --train "$train" --test "$test" --attention "$attn" \
        --questions "downloadable_files/data/${d}/test.jsonl" --match-to C1 C1p C2 C3 --seeds 0 1 2 --retriever "$RETRIEVER" \
        --out-dir "results/ours/adapters/${d}"
  done
done
