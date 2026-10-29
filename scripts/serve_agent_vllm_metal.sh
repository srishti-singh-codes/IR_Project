#!/usr/bin/env bash
# Serve the frozen Search-R1 agent with vllm-metal (Apple Silicon) for `er rollout --engine openai`.
#
#   brew install vllm-project/tap/vllm-metal     # once (installs the `vllm` binary; ~1 h first time)
#   bash scripts/convert_agent_mlx.sh            # once: bf16 MLX folder in models/
#   bash scripts/serve_agent_vllm_metal.sh       # foreground; Ctrl-C stops it. Logs: logs/vllm_metal_server.log
#
# Then, in another terminal:   uv run er rollout --chunk <chunk> --retriever e5 --engine openai --workers 8
#
# Settings are FIXED for every table (docs/IDEAS.md, 29 Oct): --max-num-seqs 8 and --workers 8. Changing either
# changes greedy outputs (continuous batching is not batch-invariant). The server needs the GPU to itself:
# stop encoders / other runs first ("not enough Metal memory for KV cache" otherwise).
set -euo pipefail
cd "$(dirname "$0")/.."
MODEL="${MODEL:-models/searchr1-3b-it-bf16-mlx}"
PORT="${PORT:-8011}"
MAX_NUM_SEQS="${MAX_NUM_SEQS:-8}"
MAX_MODEL_LEN="${MAX_MODEL_LEN:-8192}"   # a 4-search MuSiQue trajectory can exceed 4096; Transformers has no cap
VLLM="${VLLM:-$(command -v vllm || echo /opt/homebrew/bin/vllm)}"
[ -d "$MODEL" ] || { echo "model folder $MODEL missing: bash scripts/convert_agent_mlx.sh"; exit 1; }
mkdir -p logs
echo "vllm-metal: $VLLM  model=$MODEL  port=$PORT  max-num-seqs=$MAX_NUM_SEQS  max-model-len=$MAX_MODEL_LEN"
echo "log: logs/vllm_metal_server.log   health: curl localhost:$PORT/v1/models"
exec "$VLLM" serve "$MODEL" --served-model-name searchr1 --port "$PORT" --max-model-len "$MAX_MODEL_LEN" \
  --max-num-seqs "$MAX_NUM_SEQS" 2>&1 | tee logs/vllm_metal_server.log
