#!/usr/bin/env bash
# A larger retriever: e5-large-v2 (335M parameters, 1024 dimensions; E5-base has 110M / 768) fine-tuned with the same
# cited recipe under C1 / C2 / G1.  Does "evidence filtering does not help" survive a bigger encoder?
# The frozen e5-large index is built first (cached).  Needs internet once (model download).  About 2 hours.
source "${REPO:?}/extended_research/jobs/_env.sh"; free_gpu
for d in musique hotpotqa; do
  HF_HUB_OFFLINE=0 $PY -m earned_retrieval.adapter.finetune --dataset "$d" --model intfloat/e5-large-v2 --tower both --batch 8 --seeds 0 --conds C1 C2 G1
done
