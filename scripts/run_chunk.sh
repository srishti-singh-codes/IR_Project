#!/usr/bin/env bash
# Queue runner: run every Table 1a retriever on one or more question chunks, one after another, and stage each
# finished chunk for upload. When a chunk completes the next one starts by itself; a chunk that is already complete
# is skipped (rollouts resume per question), so the same command can be re-run after an interruption.
#
#   bash scripts/run_chunk.sh hotpotqa-test-c1of4-ac2940 musique-test-c1of4-d9724c hotpotqa-test-overlap50-22dd78
#   OWNER=srishti bash scripts/run_chunk.sh                    # every chunk claimed by that owner in chunks/CHUNKS.md
#   RETRIEVERS="e5 bm25" bash scripts/run_chunk.sh <chunk>     # subset of retrievers
#   ENGINE=openai WORKERS=8 bash scripts/run_chunk.sh <chunk>  # default on a Mac: vllm-metal server, started here if
#                                                              # not already up (scripts/serve_agent_vllm_metal.sh)
#   ENGINE=transformers bash scripts/run_chunk.sh <chunk>      # CUDA box without vLLM, or the reference engine
#   ENGINE=mlx bash scripts/run_chunk.sh <chunk>               # in-process MLX
#   EXCLUDE_READ=1 / BLOCK_GOLD=1 / CORPUS=<name>              # optional: read-passage demotion, evidence blocking, another corpus
#   EMPTY_SEARCH=1                                             # optional: every search returns nothing (closed-book condition)
#   HISTORY_MODE=Qq ADAPTER=<pt> AGENT=<hf id> TAG=<name>      # optional: retriever input mode, query adapter, another agent
#                                                              # (AGENT is also what the vLLM server started here serves), run tag
#
# Progress: one line per finished question with running EM / recall / ETA, in the terminal and in
# logs/chunk_<chunk>.log; `uv run python scripts/chunk_status.py` shows every chunk at any time.
# One engine + one WORKERS setting per results table (docs/IDEAS.md); every record stores which was used.
set -uo pipefail
cd "$(dirname "$0")/.."
# macOS: never let the machine idle-sleep while the queue runs (a sleeping Mac stretched 6 s/question to 20 min).
# Plug the Mac in and keep the lid open or use a display: caffeinate cannot stop lid-close sleep on battery.
if [ -z "${ER_CAFFEINATED:-}" ] && command -v caffeinate >/dev/null 2>&1; then
  ER_CAFFEINATED=1 exec caffeinate -dims bash "$0" "$@"
fi
RETRIEVERS="${RETRIEVERS:-bm25 e5 agentic-r critic-embed}"
ENGINE="${ENGINE:-openai}"
WORKERS="${WORKERS:-8}"
ENGINE_URL="${ENGINE_URL:-http://localhost:8011}"
export HF_HUB_OFFLINE="${HF_HUB_OFFLINE:-1}"
mkdir -p logs

chunks=("$@")
if [ ${#chunks[@]} -eq 0 ] && [ -n "${OWNER:-}" ]; then
  while IFS= read -r c; do [ -n "$c" ] && chunks+=("$c"); done < <(grep -i "| ${OWNER}" downloadable_files/chunks/CHUNKS.md | sed -n 's/^| `\([^`]*\)`.*/\1/p')   # bash 3.2 (macOS) has no mapfile
fi
[ ${#chunks[@]} -gt 0 ] || { echo "usage: run_chunk.sh <chunk> [<chunk> ...]   or   OWNER=<name> run_chunk.sh"; exit 1; }
echo "queue (${#chunks[@]}): ${chunks[*]}"
echo "engine=$ENGINE workers=$WORKERS retrievers=$RETRIEVERS"

SERVER_PID=""
if [ "$ENGINE" = "openai" ] && ! curl -fs "$ENGINE_URL/v1/models" >/dev/null 2>&1; then
  if command -v nvidia-smi >/dev/null 2>&1; then
    echo "starting vLLM (CUDA) server (log: logs/vllm_cuda_server.log) …"
    bash scripts/serve_agent_vllm_cuda.sh >/dev/null 2>&1 &
  else
    [ -d models/searchr1-3b-it-bf16-mlx ] || bash scripts/convert_agent_mlx.sh
    echo "starting vllm-metal server (log: logs/vllm_metal_server.log) …"
    bash scripts/serve_agent_vllm_metal.sh >/dev/null 2>&1 &
  fi
  SERVER_PID=$!
  for i in $(seq 1 180); do curl -fs "$ENGINE_URL/v1/models" >/dev/null 2>&1 && break; sleep 5; done
  curl -fs "$ENGINE_URL/v1/models" >/dev/null 2>&1 || { echo "server did not come up; see logs/vllm_*_server.log"; exit 1; }
  echo "server up after $((i*5)) s"
fi
trap '[ -n "$SERVER_PID" ] && { echo "stopping vllm-metal server"; pkill -f "vllm serve" 2>/dev/null; }' EXIT

for chunk in "${chunks[@]}"; do
  L="logs/chunk_${chunk}.log"
  echo; echo "################ chunk $chunk  $(date)" | tee -a "$L"
  for r in $RETRIEVERS; do
    echo "=== $chunk / $r  $(date)" | tee -a "$L"
    uv run er rollout --chunk "$chunk" --retriever "$r" --engine "$ENGINE" --engine-url "$ENGINE_URL" --workers "$WORKERS" \
      --history-mode "${HISTORY_MODE:-subquery}" ${ADAPTER:+--adapter "$ADAPTER"} ${AGENT:+--agent "$AGENT"} ${TAG:+--tag "$TAG"} \
      ${EXCLUDE_READ:+--exclude-read} ${BLOCK_GOLD:+--block-gold} ${EMPTY_SEARCH:+--empty-search} ${CORPUS:+--corpus "$CORPUS"} \
      2>&1 | grep --line-buffered -vE "Warning|warn\(|^\s*$" | tee -a "$L"
  done
  echo "=== chunk $chunk finished $(date); staging to to_export/results/" | tee -a "$L"
  uv run python scripts/downloadables.py export-results 2>&1 | grep -E "$chunk|zip" | tee -a "$L"
  uv run python scripts/chunk_status.py | tee -a "$L"
  echo "=== next chunk →" | tee -a "$L"
done
echo; echo "queue done $(date). Upload to_export/ to Drive (to_export/UPLOAD.md); merge with scripts/aggregate_chunks.py"
