#!/usr/bin/env bash
# Run every Table 1a retriever on one question chunk (downloadable_files/chunks/<chunk>.json).
#   bash scripts/run_chunk.sh hotpotqa-test-c2of4-5a94c7                 # bm25 e5 agentic-r critic-embed
#   RETRIEVERS="e5 bm25" bash scripts/run_chunk.sh musique-test-overlap50-4e7e43
# Results: results/chunks/<chunk>/<retriever>_subquery.jsonl (+ .metrics.json); resumable per question.
# Needs the data + indexes in downloadable_files/ (download them: downloadable_files/README.md).
set -euo pipefail
cd "$(dirname "$0")/.."
chunk="${1:?usage: run_chunk.sh <chunk-name> }"
RETRIEVERS="${RETRIEVERS:-bm25 e5 agentic-r critic-embed}"
export HF_HUB_OFFLINE="${HF_HUB_OFFLINE:-1}"
mkdir -p logs
for r in $RETRIEVERS; do
  echo "=== $chunk / $r  $(date)" | tee -a "logs/chunk_${chunk}.log"
  uv run er rollout --chunk "$chunk" --retriever "$r" 2>&1 | tee -a "logs/chunk_${chunk}.log"
done
echo "done: results/chunks/$chunk/  (merge with: uv run python scripts/aggregate_chunks.py)"
