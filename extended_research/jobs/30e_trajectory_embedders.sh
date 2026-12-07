#!/usr/bin/env bash
# RQ2 with the two released fine-tunes of Qwen3-Embedding-0.6B that were trained on agent trajectories (job 30d runs the
# untuned model).  Both are plain safetensors checkpoints, downloaded once (1.2 GB and 2.4 GB):
#   lrat-qwen3   Yuqi-Zhou/LRAT-Qwen3-Embedding-0.6B: trained on (search query -> document the agent used) pairs; its
#                input at search time is the query alone.  Runs the same inputs as job 30d (B0..B6, B2q..B6q, B2r..B6r).
#   iter-0.6b    ielabgroup/ITER-Qwen3-Embedding-0.6B: trained on its own structured input (question, the turn's
#                reasoning, sub-query, earlier sub-queries).  Runs B0..B6, B2q..B6q with the generic instruction, and
#                N0..N7 in its own format (replay --native iter): which part of the history does a retriever trained
#                to use history draw on, and does attention-selected text in the reasoning slot beat the reasoning?
# 64 history tokens, the budget of RQ2 (ITER's own reasoning field is not cut).  Same output folder as job 30d:
# results/ours/xr/e3_qwen3_b64/e3_<dataset>_<retriever>.json.  Four index builds first (they stay on the laptop).
# About 2 to 4 hours; an estimate from the number of inputs, not a measurement.
source "${REPO:?}/extended_research/jobs/_env.sh"; free_gpu
R="$PY -m earned_retrieval.history.replay"
rc=0
for r in lrat-qwen3 iter-0.6b; do
  for c in union twowiki; do $ER build-index --retriever "$r" --corpus "$c" || rc=1; done
done
for d in hotpotqa musique twowiki; do
  $R --dataset "$d" --retriever lrat-qwen3 --instructed --budget 64 --tag qwen3_b64 || rc=1
  $R --dataset "$d" --retriever iter-0.6b --native iter --budget 64 --tag qwen3_b64 || rc=1
done
exit $rc
