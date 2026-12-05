#!/usr/bin/env bash
# Does the "+2 EM on MuSiQue" of the adapters survive other training seeds?  Live rollouts with seeds 1 and 2 of the
# C1 and C2 adapters on MuSiQue (seed 0 is in E4).  Four runs of 2,000 questions, about 55 minutes each.
source "${REPO:?}/extended_research/jobs/_env.sh"
for s in 1 2; do for c in C1 C2; do
  ADAPTER="results/ours/e2/musique/q/${c}_seed${s}.pt" live $(test_chunks musique)
done; done
