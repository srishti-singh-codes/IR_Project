#!/usr/bin/env bash
# Replay ablations for RQ2 (no agent; frozen E5), per dataset:
#   demote               B0-B6 plus B0+D / B1+D / B2+D / B6+D (a passage already shown is never returned), and the
#                        per-state scores that the per-hop / per-turn breakdown needs
#   budget{32,128,256}   the 64-token history budget was fixed, not tuned
# About 30 minutes.  Output: results/ours/xr/e3_<tag>/
source "${REPO:?}/extended_research/jobs/_env.sh"; free_gpu
R="$PY -m earned_retrieval.history.replay"
for d in hotpotqa musique; do
  $R --dataset "$d" --demote --tag demote
  for B in 32 128 256; do $R --dataset "$d" --budget "$B" --tag "budget$B"; done
done
