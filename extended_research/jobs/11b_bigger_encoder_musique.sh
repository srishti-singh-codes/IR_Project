#!/usr/bin/env bash
# Repairs job 11: the MuSiQue half of the e5-large-v2 fine-tuning (index frozen).  Job 11 ran HotpotQA at a peak of
# 6.25 GB, right under the 6.4 GB cap (80 % of the card); MuSiQue went over it on its second run and the job stopped.
# Same recipe and the same batch of 16; only the memory cap is raised to 92 % (the card is empty when this runs), and
# the run ends by itself if it is slower than 1 s per update (0.22 s is normal), which would mean it is overflowing.
# About 20 minutes.  The frozen e5-large index is already cached, so no internet is needed.
source "${REPO:?}/extended_research/jobs/_env.sh"; free_gpu
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True ER_GPU_MEM_FRAC=0.92
$PY -m earned_retrieval.adapter.finetune --model intfloat/e5-large-v2 --dataset musique --tower query --seeds 0 1 --abort-slower-than 1.0
