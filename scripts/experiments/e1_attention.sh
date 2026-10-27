#!/usr/bin/env bash
# E1 (RQ1, RQ3): lucky share + attention-label AUC on train trajectories of agent A.  Go/no-go.
set -euo pipefail; source "$(dirname "$0")/common.sh"
for d in $DATASETS; do
  $ER rollout --dataset "$d" --split train --retriever "$RETRIEVER" --limit "$LIMIT"
  traj="results/baselines/${d}_train_${RETRIEVER}_subquery.jsonl"
  $PY -m earned_retrieval.attention.teacher_forced --traj "$traj" --out "results/ours/attention/${d}_train_${RETRIEVER}.attn.jsonl" --agent "$AGENT_A" --limit "$LIMIT" --layers "${LAYERS:-all}"
  $PY -m earned_retrieval.attention.analysis --traj "$traj" --attn "results/ours/attention/${d}_train_${RETRIEVER}.attn.jsonl" --out "results/ours/attention/e1_${d}_${RETRIEVER}.json"
done
