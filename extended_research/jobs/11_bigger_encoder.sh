#!/usr/bin/env bash
# A larger retriever: e5-large-v2 (335M parameters, 1024 dimensions; E5-base has 110M / 768) fine-tuned with the same
# cited recipe.  Does "evidence filtering does not help" survive a bigger encoder?
# The frozen e5-large index is built once (cached); all encoder weights learn through the query side (--tower query).
# Needs internet once (model download).  About 40 minutes.  Re-encoding the corpus with e5-large is job 34.
source "${REPO:?}/extended_research/jobs/_env.sh"; free_gpu
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
F="$PY -m earned_retrieval.adapter.finetune --model intfloat/e5-large-v2"
rc=0
for d in musique hotpotqa; do
  HF_HUB_OFFLINE=0 $F --dataset "$d" --tower query --seeds 0 1 || rc=1
done
exit $rc
