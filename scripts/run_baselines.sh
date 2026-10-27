#!/usr/bin/env bash
# Table 1(a): retrievers with no training, frozen Search-R1 3B-it v0.3 agent, top-k=3.
# Works on a Mac (slow, ~1 min/question on M-series) or a CUDA box.  LIMIT=0 runs the full 500-question test sets.
set -euo pipefail
cd "$(dirname "$0")/.."
LIMIT="${LIMIT:-0}"
for retriever in bm25 e5 agentic-r critic-embed; do
  uv run er build-index --retriever "$retriever"
  for dataset in hotpotqa musique; do
    uv run er rollout --dataset "$dataset" --split test --retriever "$retriever" --limit "$LIMIT"
  done
done
uv run python scripts/collect_results.py
