#!/usr/bin/env bash
# RQ2 with a modern, instruction-following embedder.  Every retriever tested so far (E5, Agentic-R, Critic-Embed) is a
# BERT-size encoder that reads its input as one string; the papers that report a gain from the agent's reasoning
# (AgentIR, ITER, LRAT) all build on Qwen3-Embedding.  This job replays the same search states with the untuned
# Qwen/Qwen3-Embedding-0.6B (downloaded once, 1.2 GB) and asks:
#   B0..B6, B2q..B6q   the inputs of RQ2 with the embedder's default instruction: does "history adds nothing" hold?
#   B2r..B6r           the same selected history in the instruction and format AgentIR trains with
#                      ("Given a user's reasoning followed by a web search query, ... Reasoning: <history> Query: <q>")
# at the 64-token budget of RQ2 and at 256 tokens.  Output: results/ours/xr/e3_qwen3_b{64,256}/e3_<dataset>_qwen3-0.6b.json.
# Builds the Qwen3 index of both corpora first (about 15 minutes; it stays on the laptop).  About 1.5 to 3 hours in all.
source "${REPO:?}/extended_research/jobs/_env.sh"; free_gpu
R="$PY -m earned_retrieval.history.replay"
rc=0
for c in union twowiki; do $ER build-index --retriever qwen3-0.6b --corpus "$c" || rc=1; done
for d in hotpotqa musique twowiki; do
  for b in 64 256; do
    $R --dataset "$d" --retriever qwen3-0.6b --instructed --budget "$b" --tag "qwen3_b$b" || rc=1
  done
done
exit $rc
