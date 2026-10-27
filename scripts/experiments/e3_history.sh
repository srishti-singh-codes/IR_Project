#!/usr/bin/env bash
# E3 (RQ2): retriever-input conditions replayed on logged test trajectories (retrieval metrics only).
# Needs: test trajectories (E4 rollout with e5) and their attention file (teacher_forced on the test file).
set -euo pipefail; source "$(dirname "$0")/common.sh"
for d in $DATASETS; do
  test="results/baselines/${d}_test_e5_subquery.jsonl"
  attn="results/ours/attention/${d}_test_e5.attn.jsonl"
  [ -f "$attn" ] || $PY -m earned_retrieval.attention.teacher_forced --traj "$test" --out "$attn" --agent "$AGENT_A" --limit "$LIMIT" --layers "${LAYERS:-all}"
  for r in e5 agentic-r critic-embed bm25; do
    $PY -m earned_retrieval.history.replay --test "$test" --retriever "$r" --dataset "$d" --attention "$attn" --limit "$LIMIT"
  done
done
