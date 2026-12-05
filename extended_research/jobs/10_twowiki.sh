#!/usr/bin/env bash
# Third dataset: 2WikiMultiHopQA (10 paragraphs per question, 2 or 4 gold; same format as HotpotQA), with its own
# corpus and index so nothing of the main results is touched.  The whole chain on 5,000 train / 2,000 test questions:
#   data -> E5 index -> train and test rollouts -> E1 (labels, post-read attention) -> E2 (adapter conditions)
#   -> query attention -> E3 (input conditions, with demotion).  About 5 hours; needs internet for the first step.
# Outputs: downloadable_files/data/twowiki, results/aggregated/twowiki_*, results/ours/attention/*twowiki*,
#          results/ours/xr/twowiki_e2/, results/ours/xr/e3_twowiki/
source "${REPO:?}/extended_research/jobs/_env.sh"; free_gpu
D=twowiki
if [ ! -f "downloadable_files/data/$D/test.jsonl" ]; then
  HF_HUB_OFFLINE=0 $PY -c "from earned_retrieval.data.build_corpus import build; from earned_retrieval.paths import DATA; build('$D', DATA, 5000, 2000, 0)" || exit 1
fi
$ER build-index --retriever e5 --corpus "$D" || exit 1
start_server || exit 1
for split in test train; do
  ER_DEVICE=cpu $ER rollout --dataset "$D" --split "$split" --retriever e5 --corpus "$D" --engine openai \
      --engine-url http://localhost:8011 --workers 8 2>&1 | grep -vE "Warning|warn\(|^\s*$" || exit 1
  n=$(wc -l < "results/baselines/${D}_${split}_e5_subquery.jsonl"); echo "[xr] $D $split: $n trajectories"
  mkdir -p results/aggregated && gzip -c "results/baselines/${D}_${split}_e5_subquery.jsonl" > "results/aggregated/${D}_${split}_e5_subquery.jsonl.gz"
done
free_gpu
# E1: post-read attention on the train trajectories, label mix and AUCs
$PY -m earned_retrieval.attention.teacher_forced --traj "results/aggregated/${D}_train_e5_subquery.jsonl.gz" --out "results/ours/attention/${D}_train_e5.attn.jsonl" || exit 1
$PY -m earned_retrieval.attention.analysis --traj "results/aggregated/${D}_train_e5_subquery.jsonl.gz" --attn "results/ours/attention/${D}_train_e5.attn.jsonl" --out "results/ours/attention/e1_${D}_e5.json"
$PY -m earned_retrieval.attention.rank_combo --dataset "$D"
# E2: every adapter condition, both inputs
$PY -m earned_retrieval.adapter.train --dataset "$D" --no-save --out-root "results/ours/xr/${D}_e2"
# E3: query attention, then the input conditions
$PY -m earned_retrieval.attention.query_attention --traj "results/aggregated/${D}_test_e5_subquery.jsonl.gz" --out "results/ours/attention/${D}_test_e5.qattn.jsonl" || exit 1
$PY -m earned_retrieval.attention.query_attention --traj "results/aggregated/${D}_train_e5_subquery.jsonl.gz" --out "results/ours/attention/${D}_dev_e5.qattn.jsonl" --dev-only || exit 1
$PY -m earned_retrieval.history.replay --dataset "$D" --demote --tag twowiki
# full fine-tuning (query tower) under the same conditions
$PY -m earned_retrieval.adapter.finetune --dataset "$D" --tower query --seeds 0 1
gzip -kf "results/ours/attention/${D}_train_e5.attn.jsonl" "results/ours/attention/${D}_test_e5.qattn.jsonl" "results/ours/attention/${D}_dev_e5.qattn.jsonl"
