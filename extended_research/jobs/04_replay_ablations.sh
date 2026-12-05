#!/usr/bin/env bash
# Replay ablations for RQ2 (no agent; frozen retrievers), per dataset:
#   demote        B0-B6 plus B0+D / B1+D / B2+D / B6+D, and per-state scores for the per-hop / per-turn breakdown
#   budget{32,128,256}   the 64-token history budget was fixed, not tuned
#   retr_{bm25,agentic-r,critic-embed}   the same states retrieved with another retriever: is "B6 ties B2" retriever-specific?
#   rerank        top-20 of B0 / B1 / B2 / B6 re-ranked to top-3 by a cross-encoder: does history help a reranker?
# Roughly 1.5 hours in total.  Output: results/ours/xr/e3_<tag>/
source "${REPO:?}/extended_research/jobs/_env.sh"; free_gpu
R="$PY -m earned_retrieval.history.replay"
for d in hotpotqa musique; do
  $R --dataset "$d" --demote --tag demote
  for B in 32 128 256; do $R --dataset "$d" --budget "$B" --tag "budget$B"; done
  for r in bm25 agentic-r critic-embed; do $R --dataset "$d" --retriever "$r" --demote --tag "retr_$r"; done
  HF_HUB_OFFLINE=0 $R --dataset "$d" --rerank BAAI/bge-reranker-base --tag rerank
done
