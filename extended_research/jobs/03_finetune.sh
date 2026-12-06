#!/usr/bin/env bash
# Full fine-tuning of the retriever under C1 / size-matched C1 / C2 / G1, with the recipe of Agentic-R (the cited paper
# that fine-tunes this same E5-base-v2): shared encoder, 1 positive + 15 negatives + in-batch negatives, T = 0.01,
# lr 2e-5, 2 epochs.  Attacks the report's main limitation ("not evidence about full retriever fine-tuning").
# This job: the passage index stays frozen and all 110M encoder weights learn through the query side (--tower query),
# with all the training trajectories and with 10 / 25 / 50 % of them (does the amount of data matter?).
# About 15 minutes.  Output: results/ours/xr/ft/<tag>/ft_<dataset>.json
# The setting that also re-encodes the corpus (--tower both) costs about 5 hours per seed on this card and is job 33.
source "${REPO:?}/extended_research/jobs/_env.sh"; free_gpu
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
F="$PY -m earned_retrieval.adapter.finetune"
rc=0
for d in musique hotpotqa; do
  $F --dataset "$d" --tower query --seeds 0 1 || rc=1
  for f in 0.1 0.25 0.5; do $F --dataset "$d" --tower query --seeds 0 1 --train-frac "$f" || rc=1; done
done
exit $rc
