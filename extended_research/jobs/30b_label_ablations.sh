#!/usr/bin/env bash
# Which labels carry the adapter's training signal?  Three ablations of the training labels, in one run per dataset so
# that every condition shares the settings, the negatives and the ten seeds of the C1 / C2 / G1 runs next to it.
#   1. Label noise.  G1 (positives = newly retrieved gold passages) with 10 / 25 / 50 / 100 % of its positives replaced
#      by a passage that is not gold, taken from ranks 11-50 of the frozen retriever for that query (`G1-near..`) or
#      from the whole corpus (`G1-random..`).  How much wrong supervision does the adapter tolerate?  100 % is the
#      negative control.
#   2. Wrong-answer trajectories, the comparison of Table 3 in LRAT (arXiv:2604.04949), which no other paper of the
#      survey makes: all trajectories with a wrong answer (`W`), at equal size against C1, no filter at all (`ALL`),
#      evidence coverage whatever the answer (`E`), and the four cells answer x evidence at one size (`cell-..`).
#   3. Answer-bearing labels.  Positives are the newly shown passages that contain a gold answer string, annotated as
#      evidence or not (`A1`; needs the answers only, as C1 does), and the part of them that is not annotated
#      (`A1-not-gold`).
# Every condition also gets answer-hit@3 (a top-3 passage contains the answer string), a retrieval score that does not
# depend on the evidence annotation.  Replay only, both retrieval inputs, adapters not kept.  About 50 minutes, GPU.
# Output: results/ours/xr/labels10/e2_<dataset>.json
source "${REPO:?}/extended_research/jobs/_env.sh"; free_gpu
rc=0
for d in hotpotqa musique twowiki; do
  $PY -m earned_retrieval.adapter.train --dataset "$d" --inputs q Qq --no-save --seeds 0 1 2 3 4 5 6 7 8 9 \
      --conds C1 C1-size-matched C2 G1 --label-ablations --out-root results/ours/xr/labels10 || rc=1
done
exit $rc
