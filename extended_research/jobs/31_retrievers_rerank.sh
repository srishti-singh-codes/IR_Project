#!/usr/bin/env bash
# Two more replay checks for RQ2, per dataset:
#   retr_{bm25,agentic-r,critic-embed}   the same search states retrieved with another retriever: is "B6 ties B2" specific to E5?
#   rerank    top-20 of B0 / B1 / B2 / B6 re-ranked to top-3 by a cross-encoder (BAAI/bge-reranker-base), given the
#             sub-query or the question + sub-query: does the Recall@20 gain from history turn into a top-3 gain?
# About 3 hours (1.4 million passage pairs to score per dataset).  Needs internet once (reranker download).
source "${REPO:?}/extended_research/jobs/_env.sh"; free_gpu
R="$PY -m earned_retrieval.history.replay"
for d in hotpotqa musique; do
  for r in bm25 agentic-r critic-embed; do $R --dataset "$d" --retriever "$r" --demote --tag "retr_$r"; done
  HF_HUB_OFFLINE=0 $R --dataset "$d" --rerank BAAI/bge-reranker-base --tag rerank
done
