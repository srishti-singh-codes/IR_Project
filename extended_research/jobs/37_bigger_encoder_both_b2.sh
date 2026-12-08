#!/usr/bin/env bash
# Repair of job 34 (e5-large-v2 with both towers on MuSiQue, C1 against C2), which stopped after 90 seconds on 7 Dec:
# a batch of 4 queries does not fit the 8 GB card under the memory cap.  Here: a batch of 2 queries (32 passages per
# update).  That is a different training setup from the batch-8 runs of job 33 (fewer in-batch negatives, four times
# as many updates), so compare C1 with C2 inside this job only, not with job 33.  It stops by itself if batch 2 does
# not fit either or runs slower than 6 s per update.  About 4 to 5 hours (twice the updates of the batch-4 plan).
source "${REPO:?}/extended_research/jobs/_env.sh"; free_gpu
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True ER_GPU_MEM_FRAC=0.88
$PY -m earned_retrieval.adapter.finetune --model intfloat/e5-large-v2 --dataset musique --tower both --batch 2 --seeds 0 \
  --conds C1 C2 --abort-slower-than 6
