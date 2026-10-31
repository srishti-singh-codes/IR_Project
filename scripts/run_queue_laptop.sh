#!/usr/bin/env bash
# Laptop (Windows 10 + RTX 3070 Laptop GPU, inside WSL2 Ubuntu) queue runner: runs every chunk listed in
# downloadable_files/chunks/QUEUE_win.txt, in order, with the fixed Table-1a engine settings (docs/IDEAS.md):
# vLLM-CUDA server (scripts/serve_agent_vllm_cuda.sh: bf16, --max-num-seqs 8, --max-model-len 8192) + --workers 8.
# Runs inside a detached tmux session ("erq") so it survives the SSH session ending; re-run after any interruption
# (rollouts resume per question; finished chunks are skipped). Log: logs/run_queue_laptop.log, plus logs/chunk_<chunk>.log.
#
# 8 GB VRAM: the 3B bf16 weights (~6 GB) plus KV cache fill the card, so the rollout client keeps its dense query
# encoders on CPU (ER_DEVICE=cpu; records then carry device=cpu, engine=openai, like device=mps on the Mac).
set -uo pipefail
cd "$(dirname "$0")/.."
export PATH="$HOME/.local/bin:$PATH"
export ER_MACHINE="${ER_MACHINE:-tanush-laptop-rtx3070-wsl2}"
export ER_DEVICE="${ER_DEVICE:-cpu}"
export HF_HUB_OFFLINE="${HF_HUB_OFFLINE:-1}"
# 8 GB card under WSL2: CUDA inside WSL sees only ~6.95 of 8 GiB (GPU paravirtualisation reserve), so 0.86 is the ceiling.
# bf16 weights take 5.79 GiB; a 2048-token prefill chunk keeps the profiling peak small so ~0.7 GiB is left for KV cache.
# (The Windows desktop runs on the integrated Radeon, so the RTX itself is otherwise idle.)
export GPU_MEM="${GPU_MEM:-0.86}"
export EXTRA_ARGS="${EXTRA_ARGS:---max-num-batched-tokens 2048}"
QUEUE="${QUEUE:-downloadable_files/chunks/QUEUE_win.txt}"
chunks=$(grep -vE '^\s*$|^#' "$QUEUE" | tr '\n' ' ')
[ -n "$chunks" ] || { echo "no chunks in $QUEUE"; exit 1; }
mkdir -p logs
if tmux has-session -t erq 2>/dev/null; then
  echo "queue already running in tmux session 'erq' (tmux attach -t erq); log: logs/run_queue_laptop.log"; exit 0
fi
RETRIEVERS="${RETRIEVERS:-bm25 e5 agentic-r critic-embed}"
tmux new-session -d -s erq "RETRIEVERS='$RETRIEVERS' ENGINE=openai WORKERS=8 bash scripts/run_chunk.sh $chunks 2>&1 | tee -a logs/run_queue_laptop.log"
echo "started tmux session 'erq' with $(echo $chunks | wc -w) chunks; log: logs/run_queue_laptop.log"
echo "status: uv run python scripts/chunk_status.py    stop: tmux kill-session -t erq"
