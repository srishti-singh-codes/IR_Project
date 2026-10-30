#!/usr/bin/env bash
# Serve the frozen Search-R1 agent with vLLM on an NVIDIA GPU (Linux or Windows via WSL2) for `er rollout --engine openai`.
#   uv sync --extra cuda            # once (vllm); needs a CUDA torch build
#   uv run er download-models       # once (agent into the HF cache)
#   bash scripts/serve_agent_vllm_cuda.sh
# Same fixed settings as the Mac server (docs/IDEAS.md): --max-num-seqs 8, --max-model-len 8192, bf16, greedy clients.
# No MLX conversion needed: vLLM reads the fp32 safetensors from the Hub cache and casts to bf16.
set -euo pipefail
cd "$(dirname "$0")/.."
AGENT="${AGENT:-PeterJinGo/SearchR1-nq_hotpotqa_train-qwen2.5-3b-it-em-ppo-v0.3}"
PORT="${PORT:-8011}"
MAX_NUM_SEQS="${MAX_NUM_SEQS:-8}"
MAX_MODEL_LEN="${MAX_MODEL_LEN:-8192}"
GPU_MEM="${GPU_MEM:-0.90}"          # fraction of VRAM vLLM may take; the retriever process needs ~1 GB beside it
mkdir -p logs
echo "vLLM CUDA: model=$AGENT port=$PORT max-num-seqs=$MAX_NUM_SEQS max-model-len=$MAX_MODEL_LEN gpu-mem=$GPU_MEM"
echo "log: logs/vllm_cuda_server.log   health: curl localhost:$PORT/v1/models"
exec uv run vllm serve "$AGENT" --dtype bfloat16 --served-model-name searchr1 --port "$PORT" \
  --max-model-len "$MAX_MODEL_LEN" --max-num-seqs "$MAX_NUM_SEQS" --gpu-memory-utilization "$GPU_MEM" \
  2>&1 | tee logs/vllm_cuda_server.log
