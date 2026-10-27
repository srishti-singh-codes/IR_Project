#!/usr/bin/env bash
# E4 (RQ1-3): live rollouts for Table 1(a): released retrievers + our best adapter (+ read-passage exclusion).
set -euo pipefail; source "$(dirname "$0")/common.sh"
for d in $DATASETS; do
  for r in bm25 e5 agentic-r critic-embed; do
    $ER rollout --dataset "$d" --split test --retriever "$r" --limit "$LIMIT"
  done
  best="${ADAPTER:-results/ours/adapters/${d}/${d}_train_e5_subquery.C3_seed0.pt}"
  [ -f "$best" ] && $ER rollout --dataset "$d" --split test --retriever e5 --limit "$LIMIT" --adapter "$best" --exclude-read --tag ours
done
uv run python scripts/collect_results.py
