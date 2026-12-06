#!/usr/bin/env bash
# Full fine-tuning in the cited paper's own setting: the shared encoder changes on the passage side too, so the corpus
# is re-encoded after every run (--tower both).  16 queries x 16 passages do not fit the 8 GB card, so the batch is
# 8 queries (128 passages per update), about 1.8 s per update: C1 / size-matched C1 / C2 / G1, seed 0, both datasets,
# then C1 / C2 with a quarter of the data.  About 5.5 hours; it stops by itself if the GPU starts to crawl.
# Finished conditions are kept if the job is run again.  A first attempt at batch 16 (5 Dec) overflowed into system
# memory; its numbers for C1 / size-matched C1 / C2 on MuSiQue are in results/ours/xr/ft/e5-base-v2_both_q/first_attempt_musique.json.
source "${REPO:?}/extended_research/jobs/_env.sh"; free_gpu
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
F="$PY -m earned_retrieval.adapter.finetune --tower both --batch 8 --abort-slower-than 4"
rc=0
for d in musique hotpotqa; do
  $F --dataset "$d" --seeds 0 || rc=1
  $F --dataset "$d" --seeds 0 --conds C1 C2 --train-frac 0.25 || rc=1
done
exit $rc
