#!/usr/bin/env bash
# An attempt: e5-large-v2 with both towers on MuSiQue, C1 against C2.  The weights, gradients and optimiser state of
# 335M parameters take 5.4 GB, which leaves room for 4 queries (64 passages) per update.  It stops by itself if that
# does not fit or crawls.  About 2.5 hours.
source "${REPO:?}/extended_research/jobs/_env.sh"; free_gpu
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True ER_GPU_MEM_FRAC=0.88
$PY -m earned_retrieval.adapter.finetune --model intfloat/e5-large-v2 --dataset musique --tower both --batch 4 --seeds 0 \
  --conds C1 C2 --abort-slower-than 6
