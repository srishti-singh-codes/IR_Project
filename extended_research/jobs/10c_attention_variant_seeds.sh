#!/usr/bin/env bash
# Replication of what job 10b found.  On 2WikiMultiHopQA, attention-weighted positives beat uniform weights by
# +0.6 Recall@3 points (attention only: +0.85) when the attention variant is the one the 2Wiki development questions
# chose (all layers, no length normalisation); with the layer-24 density variant they lose 0.2 to 0.5.  That rests on
# three seeds (all three in the same direction).  Here: ten seeds, both attention variants, all three datasets, so that
#   - the 2Wiki result gets an interval over seeds, and
#   - HotpotQA and MuSiQue are tested with the other variant as well (is it the dataset or the variant?).
# Replay only, sub-query input, adapters not kept.  About 25 minutes, GPU.
# Output: results/ours/xr/e2_seeds10_all0/e2_<dataset>.json and results/ours/xr/e2_seeds10_L24/e2_<dataset>.json
source "${REPO:?}/extended_research/jobs/_env.sh"; free_gpu
T="$PY -m earned_retrieval.adapter.train --inputs q --no-save --seeds 0 1 2 3 4 5 6 7 8 9"
rc=0
for d in twowiki hotpotqa musique; do
  $T --dataset "$d" --layer all --eta 0 --out-root results/ours/xr/e2_seeds10_all0 || rc=1
  $T --dataset "$d" --layer 24 --eta 1 --out-root results/ours/xr/e2_seeds10_L24 || rc=1
done
exit $rc
