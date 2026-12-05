#!/usr/bin/env bash
# Full fine-tuning of the retriever under C1 / size-matched C1 / C2 / G1, with the recipe of Agentic-R (the cited paper
# that fine-tunes this same E5-base-v2): shared encoder, 1 positive + 15 negatives + in-batch negatives, T = 0.01,
# lr 2e-5, 2 epochs.  Attacks the report's main limitation ("not evidence about full retriever fine-tuning").
#   query : the passage index stays frozen (cheap);  both : their setting, corpus re-encoded after every run
#   frac0.25 : the same with a quarter of the training trajectories (does the amount of data matter?)
# Roughly 3 hours.  Output: results/ours/xr/ft/<tag>/ft_<dataset>.json
source "${REPO:?}/extended_research/jobs/_env.sh"; free_gpu
F="$PY -m earned_retrieval.adapter.finetune"
for d in musique hotpotqa; do
  $F --dataset "$d" --tower query --seeds 0 1
  $F --dataset "$d" --tower both  --seeds 0 1
  $F --dataset "$d" --tower both  --seeds 0 --conds C1 C2 --train-frac 0.25
done
