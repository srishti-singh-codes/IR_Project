# Shared settings and helpers for the extended-research jobs (sourced by every job; never run on its own).
cd "${REPO:?the queue runner sets REPO}" || exit 1
export PATH="$HOME/.local/bin:$PATH" HF_HUB_OFFLINE="${HF_HUB_OFFLINE:-1}" ER_MACHINE="${ER_MACHINE:-tanush-laptop-rtx3070-wsl2}"
if command -v nvidia-smi >/dev/null 2>&1; then      # 8 GB card: same server settings as every earlier live run
  export GPU_MEM="${GPU_MEM:-0.86}" EXTRA_ARGS="${EXTRA_ARGS:---max-num-batched-tokens 2048}"
fi
PY="uv run python"; ER="uv run er"
mkdir -p logs/xr results/ours/xr

# all 16 test chunks of a dataset (2,000 questions)
test_chunks() { ls downloadable_files/chunks/ | grep -E "^$1-test-(c[0-9]of4|ext-c[0-9]+of12)-[0-9a-f]+\.json$" | sed 's/\.json$//' | tr '\n' ' '; }
# the four original chunks (500 questions), used for pilots
pilot_chunks() { ls downloadable_files/chunks/ | grep -E "^$1-test-c[0-9]of4-[0-9a-f]+\.json$" | sed 's/\.json$//' | tr '\n' ' '; }

# live <chunks...> : live rollouts with E5 under the fixed engine settings.  The agent server holds the GPU, so the
# query encoder runs on the CPU (ER_DEVICE=cpu), as in every earlier live run.  Options come from the environment:
# HISTORY_MODE, ADAPTER, TAG, EXCLUDE_READ, BLOCK_GOLD, EMPTY_SEARCH, AGENT, CORPUS, RETRIEVERS.
live() { ER_DEVICE=cpu RETRIEVERS="${RETRIEVERS:-e5}" ENGINE=openai WORKERS="${WORKERS:-8}" bash scripts/run_chunk.sh "$@"; }

# for jobs that use the GPU themselves (training, replay, attention): make sure no agent server is holding it
free_gpu() { pkill -f "vllm serve" 2>/dev/null; sleep 5; }

# start_server [agent id] : agent server for rollouts that are not run through scripts/run_chunk.sh
start_server() {
  curl -fs localhost:8011/v1/models >/dev/null 2>&1 && return 0
  if [ -n "${1:-}" ]; then (AGENT="$1" bash scripts/serve_agent_vllm_cuda.sh >/dev/null 2>&1 &); else (bash scripts/serve_agent_vllm_cuda.sh >/dev/null 2>&1 &); fi
  for _ in $(seq 1 180); do curl -fs localhost:8011/v1/models >/dev/null 2>&1 && return 0; sleep 5; done
  echo "[xr] agent server did not come up (logs/vllm_cuda_server.log)"; return 1
}
