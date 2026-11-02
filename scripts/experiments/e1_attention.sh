#!/usr/bin/env bash
# E1 (RQ1, RQ3): lucky share + attention-label AUC on the frozen agent's train-split trajectories.  Go/no-go.
#
# Chunk mode (since 31 Oct 2026): the train rollouts are NOT re-run here.  They come from the per-chunk runs
# (results/chunks/<ds>-train-*/e5_subquery.jsonl, merged by scripts/aggregate_chunks.py into
# results/aggregated/<ds>_train_e5_subquery.jsonl.gz, which is committed).  This script only does
#   1. the teacher-forced attention pass over those trajectories  -> results/ours/attention/<ds>_train_<ret>.attn.jsonl
#   2. the E1 analysis (lucky share, AUCs, verdict)                -> results/ours/attention/e1_<ds>_<ret>.json
# The attention pass is resumable (already-done qids are skipped), so it can be stopped and restarted.
#
#   bash scripts/experiments/e1_attention.sh                 # both datasets, full 5,000 each
#   LIMIT=50 bash scripts/experiments/e1_attention.sh        # smoke test
#   DATASETS=musique LAYERS=all bash scripts/experiments/e1_attention.sh
set -euo pipefail; source "$(dirname "$0")/common.sh"
for d in $DATASETS; do
  traj="results/aggregated/${d}_train_${RETRIEVER}_subquery.jsonl.gz"
  [ -f "$traj" ] || { echo "missing $traj: run scripts/aggregate_chunks.py after the train chunks are in results/chunks/"; exit 1; }
  attn="results/ours/attention/${d}_train_${RETRIEVER}.attn.jsonl"
  echo "=== E1 attention pass: $d  ($traj -> $attn)  $(date)"
  $PY -m earned_retrieval.attention.teacher_forced --traj "$traj" --out "$attn" --agent "$AGENT_A" \
      --limit "$LIMIT" --layers "${LAYERS:-all}" --max-len "${MAX_LEN:-4096}"
  echo "=== E1 analysis: $d  $(date)"
  $PY -m earned_retrieval.attention.analysis --traj "$traj" --attn "$attn" --out "results/ours/attention/e1_${d}_${RETRIEVER}.json"
done
echo "=== E1 done $(date)"
