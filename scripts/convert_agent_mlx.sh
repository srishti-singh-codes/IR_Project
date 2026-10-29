#!/usr/bin/env bash
# One-time: convert the released Search-R1 agent (fp32 safetensors on the Hub) to a bf16 MLX folder in models/.
# Used by both `er rollout --engine mlx` and the vllm-metal server (scripts/serve_agent_vllm_metal.sh).
# Needs `uv sync --extra mac` (mlx-lm) and the checkpoint in the HF cache (`er download-models`). ~6 GB, ~5 min.
# No quantization: the agent stays the released policy in bf16 (docs/IDEAS.md).
set -euo pipefail
cd "$(dirname "$0")/.."
AGENT="${AGENT:-PeterJinGo/SearchR1-nq_hotpotqa_train-qwen2.5-3b-it-em-ppo-v0.3}"
OUT="${OUT:-models/searchr1-3b-it-bf16-mlx}"
[ -d "$OUT" ] && { echo "$OUT exists; delete it to reconvert"; exit 0; }
mkdir -p models logs
HF_HUB_OFFLINE="${HF_HUB_OFFLINE:-1}" uv run python -m mlx_lm convert --hf-path "$AGENT" --mlx-path "$OUT" --dtype bfloat16 \
  2>&1 | tee logs/mlx_convert.log
ls -la "$OUT"
