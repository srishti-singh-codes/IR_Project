#!/usr/bin/env bash
# Phase 2 corpora/benchmarks (large downloads; run on the CUDA box).
set -euo pipefail; source "$(dirname "$0")/common.sh"
mkdir -p data/raw/phase2
# wiki-18 (21M passages) + E5 Flat index released by Search-R1 (~70 GB index; skip index with --no-index)
uv run python third_party/Search-R1/scripts/download.py --save_path data/raw/phase2/wiki18
# 2Wiki / NQ / PopQA / Bamboogle (+ HotpotQA/MuSiQue full) from FlashRAG
uv run huggingface-cli download RUC-NLPIR/FlashRAG_datasets --repo-type dataset --include "2wikimultihopqa/*" "nq/*" "popqa/*" "bamboogle/*" --local-dir data/raw/phase2/flashrag
# BrowseComp-Plus queries + qrels (needs HF login) and corpus
uv run python third_party/BrowseComp-Plus/scripts_build_index/decrypt_dataset.py --output data/raw/phase2/browsecomp_plus.jsonl --generate-tsv data/raw/phase2/bcp_queries.tsv
