#!/usr/bin/env bash
# Is "C2 beats C1 when there is little data" real?  With 10 % and 25 % of the MuSiQue trajectories C2 - C1 came out at
# +0.3 to +0.6 points, with the adapter (job 02) and with full fine-tuning (job 03), but both trained on the same single
# random subset.  This draws four more subsets per share and repeats both, on both datasets.  About 30 minutes.
# Output: results/ours/xr/e2/frac<f>_sub<k>/ and results/ours/xr/ft/e5-base-v2_query_q_frac<f>_sub<k>/
source "${REPO:?}/extended_research/jobs/_env.sh"; free_gpu
T="$PY -m earned_retrieval.adapter.train --inputs q --conds C1 C1-size-matched C2 G1 --no-save"
F="$PY -m earned_retrieval.adapter.finetune --tower query --seeds 0 1"
rc=0
for d in musique hotpotqa; do
  for f in 0.1 0.25; do
    for k in 1 2 3 4; do
      $T --dataset "$d" --train-frac "$f" --frac-seed "$k" --out-root "results/ours/xr/e2/frac${f}_sub$k" || rc=1
      $F --dataset "$d" --train-frac "$f" --frac-seed "$k" || rc=1
    done
  done
done
exit $rc
