#!/usr/bin/env bash
# Repair of job 32b (Search-R1 7B as the agent, 4-bit), which failed on 7 Dec after 15 minutes with
# "Engine core initialization failed" and no root cause in the log.  What was wrong with that attempt:
#   1. vLLM's BitsAndBytes support is an out-of-tree plugin in current releases (docs.vllm.ai, quantization/bnb:
#      `uv pip install vllm-bnb-plugin`); job 32b installed only `bitsandbytes`.  This is the likely cause, not a proven one.
#   2. start_server only polls the port, so a server that died in its first minute still cost the full 15 minutes.
#   3. logs/vllm_cuda_server.log is overwritten by the next job, so the root cause was lost.
# Here: the plugin is installed, the wait ends as soon as the server process is gone, every attempt's complete server
# log is kept as logs/xr/36_server_attempt<N>.log, and its error lines are printed into this job's log.
# Two attempts: the settings of job 32b, then the same without CUDA graphs (--enforce-eager) for more free memory.
# Same runs as job 32b if a server comes up: 500 pilot questions per dataset, E5 / question + sub-query / C2 adapter /
# gold passages blocked, tag agent7B4bit (a QUANTISED policy, labelled so).  About 4 hours if it starts, 10 minutes if not.
# The checkpoint (30.5 GB) is already complete in the laptop's cache; nothing large is downloaded.
source "${REPO:?}/extended_research/jobs/_env.sh"; free_gpu
A7="PeterJinGo/SearchR1-nq_hotpotqa_train-qwen2.5-7b-em-ppo-v0.3"
HF_HUB_OFFLINE=0 uv pip install -q bitsandbytes || exit 1
HF_HUB_OFFLINE=0 uv pip install -q vllm-bnb-plugin || echo "[xr] vllm-bnb-plugin could not be installed; trying with what this vLLM has built in"
$PY -c "from huggingface_hub import snapshot_download; print(snapshot_download('$A7'))" | tail -1
[ "${PIPESTATUS[0]}" = 0 ] || { echo "[xr] the 7B checkpoint is not complete in the cache"; exit 1; }

# serve_7b <attempt> <extra vllm flags> : 0 once the server answers; 1 as soon as its process is gone or after 40 minutes
serve_7b() {
  local n="$1" extra="$2" i
  free_gpu
  echo "[xr] attempt $n: --quantization bitsandbytes $extra"
  (AGENT="$A7" GPU_MEM=0.92 MAX_NUM_SEQS=4 MAX_MODEL_LEN=6144 EXTRA_ARGS="--quantization bitsandbytes --max-num-batched-tokens 2048 $extra" \
     bash scripts/serve_agent_vllm_cuda.sh >/dev/null 2>&1 &)
  sleep 20
  for i in $(seq 1 480); do
    curl -fs localhost:8011/v1/models >/dev/null 2>&1 && { echo "[xr] attempt $n: server is up after about $((20 + i * 5)) s"; return 0; }
    pgrep -f "vllm serve" >/dev/null || break
    sleep 5
  done
  cp logs/vllm_cuda_server.log "logs/xr/36_server_attempt$n.log" 2>/dev/null
  echo "[xr] attempt $n: no server.  Error lines of logs/xr/36_server_attempt$n.log:"
  grep -n -i -E "error|exception|killed|out of memory|not supported|unknown|no module" "logs/xr/36_server_attempt$n.log" | grep -v "APIServer pid" | head -40
  free -g | sed -n 2p; nvidia-smi --query-gpu=memory.used,memory.total --format=csv,noheader
  return 1
}
serve_7b 1 "" || serve_7b 2 "--enforce-eager" || { echo "[xr] the 7B agent could not be served in 4-bit on this card"; free_gpu; exit 1; }

for d in hotpotqa musique; do
  AGENT="$A7" TAG=agent7B4bit WORKERS=4 live $(pilot_chunks "$d")
  AGENT="$A7" TAG=agent7B4bit WORKERS=4 HISTORY_MODE=Qq live $(pilot_chunks "$d")
  AGENT="$A7" TAG=agent7B4bit WORKERS=4 ADAPTER="results/ours/e2/$d/q/C2_seed0.pt" live $(pilot_chunks "$d")
  AGENT="$A7" TAG=agent7B4bit WORKERS=4 BLOCK_GOLD=1 live $(pilot_chunks "$d")
done
cp logs/vllm_cuda_server.log logs/xr/36_server_ok.log 2>/dev/null
free_gpu
