#!/usr/bin/env bash
# Second seed of job 33 (both towers, batch 8), written next to it under its own tag.  About 5 hours.
source "${REPO:?}/extended_research/jobs/_env.sh"; free_gpu
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
rc=0
for d in musique hotpotqa; do
  $PY -m earned_retrieval.adapter.finetune --dataset "$d" --tower both --batch 8 --seeds 1 --tag e5-base-v2_both_q_seed1 \
    --abort-slower-than 4 || rc=1
done
exit $rc
