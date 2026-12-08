#!/usr/bin/env bash
# Both-tower fine-tuning (corpus re-encoded after every run) has two seeds so far (jobs 33 and 35).  Here: seeds 2, 3
# and 4 on MuSiQue, the dataset where gold labels show the encoder can move, for the RQ1 conditions only (C1,
# size-matched C1, C2); the gold-label control already has two seeds.  With five seeds the C2 - C1 comparison can be
# reported with an interval over training seeds.  About 1.3 hours per seed: about 4 hours.  This is the long job of
# this batch and is placed last on purpose; finished conditions are kept if it is stopped and run again.
source "${REPO:?}/extended_research/jobs/_env.sh"; free_gpu
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
rc=0
for s in 2 3 4; do
  $PY -m earned_retrieval.adapter.finetune --dataset musique --tower both --batch 8 --seeds "$s" --conds C1 C1-size-matched C2 \
    --tag "e5-base-v2_both_q_seed$s" --abort-slower-than 4 || rc=1
done
exit $rc
