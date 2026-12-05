#!/usr/bin/env bash
# Attention from selected heads instead of layer averages (did the report undersell attention?).  The method is the
# published one: per-head attention mass on each document, heads ranked on the 200 development questions by the QRHead
# score (mass on gold documents) or the CoRe score (gold against non-gold), top-K kept.  Per dataset:
#   RQ3  per-head masses on the three passages just read (all 5,000 train trajectories, about 40-55 min) -> head selection
#        and held-out AUC vs the layer-24 average -> the RQ3 adapter conditions again with head-selected weights
#   RQ2  per-head masses from the search query to earlier passages (development questions) -> head sets -> seed words from
#        those heads for the test and development trajectories (about 30 min) -> the input-condition replay again
# Output: results/ours/attention/{heads_*,e1_heads_*}, results/ours/xr/e2_heads/, results/ours/xr/e3_heads/
source "${REPO:?}/extended_research/jobs/_env.sh"; free_gpu
A=results/ours/attention
for d in hotpotqa musique; do
  tr="results/aggregated/${d}_train_e5_subquery.jsonl.gz"; te="results/aggregated/${d}_test_e5_subquery.jsonl.gz"
  # ---- RQ3
  [ -f "$A/heads_passages_${d}_e5.npz" ] || $PY -m earned_retrieval.attention.head_scores --mode passages --traj "$tr" --out "$A/heads_passages_${d}_e5.npz" || exit 1
  $PY -m earned_retrieval.attention.head_select --task passages --dataset "$d" | tee "logs/xr/heads_select_${d}.txt" || exit 1
  eta=$(python3 -c "import json; print(json.load(open('$A/e1_heads_${d}_e5.json'))['chosen']['eta'])")
  $PY -m earned_retrieval.adapter.train --dataset "$d" --inputs q --conds C2-matched R3-A-mixed R3-A-full R3-B R3-C --no-save \
      --attention "$A/${d}_train_e5.attn_heads.jsonl" --layer heads --eta "$eta" --out-root results/ours/xr/e2_heads
  # ---- RQ2
  [ -f "$A/heads_history_${d}_e5.npz" ] || $PY -m earned_retrieval.attention.head_scores --mode history --dev-only --traj "$tr" --out "$A/heads_history_${d}_e5.npz" || exit 1
  $PY -m earned_retrieval.attention.head_select --task history --dataset "$d" || exit 1
  $PY -m earned_retrieval.attention.query_attention --traj "$te" --out "$A/${d}_test_e5.qattn_heads.jsonl" --heads "$A/heads_history_${d}_e5.json" || exit 1
  $PY -m earned_retrieval.attention.query_attention --traj "$tr" --out "$A/${d}_dev_e5.qattn_heads.jsonl" --dev-only --heads "$A/heads_history_${d}_e5.json" || exit 1
  $PY -m earned_retrieval.history.replay --dataset "$d" --attn-suffix qattn_heads --tag heads
  gzip -kf "$A/${d}_test_e5.qattn_heads.jsonl" "$A/${d}_dev_e5.qattn_heads.jsonl"
done
