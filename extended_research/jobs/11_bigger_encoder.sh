#!/usr/bin/env bash
# A larger retriever: e5-large-v2 (335M parameters, 1024 dimensions; E5-base has 110M / 768) fine-tuned with the same
# cited recipe.  Does "evidence filtering does not help" survive a bigger encoder?
#   query : the frozen e5-large index (built once, cached), the query side learns; fits the 8 GB card
#   both  : an attempt on MuSiQue only.  The weights, gradients and optimiser state of 335M parameters take 5.4 GB,
#           so the batch is 4 queries (64 passages); it stops by itself if it does not fit or crawls.
# Needs internet once (model download).  About 3 hours.
source "${REPO:?}/extended_research/jobs/_env.sh"; free_gpu
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
F="$PY -m earned_retrieval.adapter.finetune --model intfloat/e5-large-v2"
rc=0
for d in musique hotpotqa; do
  HF_HUB_OFFLINE=0 $F --dataset "$d" --tower query --seeds 0 1 || rc=1
done
ER_GPU_MEM_FRAC=0.88 $F --dataset musique --tower both --batch 4 --seeds 0 --conds C1 C2 G1 --abort-slower-than 6 \
  || echo "[xr] e5-large with both towers did not fit this card (recorded as not done)"
exit $rc
