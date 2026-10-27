#!/usr/bin/env bash
# One-shot environment setup for macOS (Apple Silicon, MPS) and Linux (CUDA).
# Usage: bash scripts/setup_env.sh [--cuda]
set -euo pipefail
cd "$(dirname "$0")/.."

if ! command -v uv >/dev/null 2>&1; then
  echo "[setup] installing uv …"
  curl -LsSf https://astral.sh/uv/install.sh | sh
  export PATH="$HOME/.local/bin:$PATH"
fi

EXTRAS="--extra dev"
if [[ "${1:-}" == "--cuda" ]]; then
  EXTRAS="$EXTRAS --extra cuda"      # adds vLLM for fast rollouts (Linux + NVIDIA only)
fi

echo "[setup] uv sync $EXTRAS"
uv sync $EXTRAS
echo "[setup] device check:"
uv run er info
echo
echo "Next:"
echo "  uv run er build-data          # HotpotQA + MuSiQue, Graph-R1 setting (~60K passages)"
echo "  uv run er download-models     # Search-R1 3B-it v0.3 agent, e5-base-v2, Agentic-R_e5, Critic-Embed"
echo "  uv run er build-index --retriever bm25 ; uv run er build-index --retriever e5"
echo "  uv run er rollout --dataset hotpotqa --retriever e5 --limit 20"
