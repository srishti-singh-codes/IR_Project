#!/usr/bin/env bash
# E3 (RQ2) -> Table 1(c): retrieval-input conditions B0-B6 replayed on logged search states, frozen E5, no training.
# Step 1 (GPU, ~0.4 s per trajectory): query-token attention over the test trajectories and the 200 dev questions.
# Step 2 (about a minute): replay.  LIMIT=n runs the first n trajectories into results/ours/e3_smoke.
# Logs: logs/e3_<dataset>.log
set -euo pipefail; source "$(dirname "$0")/common.sh"
mkdir -p logs
for d in $DATASETS; do
  {
    for part in test dev; do
      src="results/aggregated/${d}_$([ "$part" = dev ] && echo train || echo test)_e5_subquery.jsonl.gz"
      $PY -m earned_retrieval.attention.query_attention --traj "$src" --out "results/ours/attention/${d}_${part}_e5.qattn.jsonl" \
          --agent "$AGENT_A" --limit "$LIMIT" $([ "$part" = dev ] && echo --dev-only)
    done
    $PY -m earned_retrieval.history.replay --dataset "$d" --limit "$LIMIT"
  } 2>&1 | tee "logs/e3_${d}$([ "$LIMIT" != 0 ] && echo _smoke).log"
done
