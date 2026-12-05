#!/usr/bin/env bash
# Adapter ablations for RQ1 (replay; seconds per condition).  Tests two things the report only asserts:
# "the small adapter is the ceiling" (rank 4 ... 768 = a full linear map) and that the fixed choices do not matter
# (number and depth of negatives, random negatives, share of the training trajectories, faithful threshold 50 %).
# Conditions C1, size-matched C1, C2, G1; sub-query input; three seeds.  About 30 minutes.  Output: results/ours/xr/e2/<tag>/
source "${REPO:?}/extended_research/jobs/_env.sh"; free_gpu
T="$PY -m earned_retrieval.adapter.train --inputs q --conds C1 C1-size-matched C2 G1 --no-save"
for d in hotpotqa musique; do
  for r in 4 16 64 256 768; do $T --dataset "$d" --rank "$r" --out-root "results/ours/xr/e2/rank$r"; done
  for f in 0.1 0.25 0.5;    do $T --dataset "$d" --train-frac "$f" --out-root "results/ours/xr/e2/frac$f"; done
  for k in 4 64;            do $T --dataset "$d" --n-neg "$k" --out-root "results/ours/xr/e2/neg$k"; done
  for m in 20 1000 0;       do $T --dataset "$d" --neg-depth "$m" --out-root "results/ours/xr/e2/depth$m"; done
  $T --dataset "$d" --delta 0.5 --out-root "results/ours/xr/e2/delta0.5"
done
