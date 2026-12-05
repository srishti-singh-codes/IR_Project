#!/usr/bin/env bash
# E4: live rollouts of the frozen agent on the 2,000 test questions per dataset for the configurations that E2 / E3
# select, in chunk mode with the fixed Table-1a engine settings (vLLM bf16, --max-num-seqs 8, 8 workers).
#   Qq             retriever input "<Q> [SEP] <q_t>"                               (Table 1c, B1)
#   Qq_reasoning   B1 + current reasoning, whole sentences, <= 64 E5 tokens        (Table 1c, B2)
#   C2 / G1 / C1   sub-query input through the rank-16 adapter of that condition   (Table 1b, seed 0)
# The baseline (sub-query, no adapter) is Table 1a's E5 row.  Attention-selected history (B6) is not run live: it needs
# the agent's attention at every search boundary, which the vLLM server does not expose, and it ties B2 in replay.
# Resumable (rollouts resume per question).  CONFIGS / DATASETS / CHUNK_FILTER narrow the run.
# Logs: logs/e4_live.log and logs/chunk_<chunk>.log.  Output: results/chunks/<chunk>/e5_<mode>[_adapter-<name>].jsonl
set -uo pipefail
cd "$(dirname "$0")/../.."
export PATH="$HOME/.local/bin:$PATH" HF_HUB_OFFLINE="${HF_HUB_OFFLINE:-1}"
if command -v nvidia-smi >/dev/null 2>&1; then          # 8 GB card: same settings as scripts/run_queue_laptop.sh
  export ER_DEVICE="${ER_DEVICE:-cpu}" GPU_MEM="${GPU_MEM:-0.86}" EXTRA_ARGS="${EXTRA_ARGS:---max-num-batched-tokens 2048}"
fi
CONFIGS="${CONFIGS:-Qq Qq_reasoning C2 G1 C1}"
DATASETS="${DATASETS:-hotpotqa musique}"
mkdir -p logs
for cfg in $CONFIGS; do
  for d in $DATASETS; do
    chunks=$(ls downloadable_files/chunks/ | grep -E "^${d}-test-(c[0-9]of4|ext-c[0-9]+of12)-[0-9a-f]+\.json$" | sed 's/\.json$//' | grep -E "${CHUNK_FILTER:-.}" | tr '\n' ' ')
    case "$cfg" in
      Qq|Qq_reasoning) mode="$cfg"; adapter="" ;;
      *) mode="subquery"; adapter="results/ours/e2/${d}/q/${cfg}_seed0.pt"; [ -f "$adapter" ] || { echo "missing $adapter"; exit 1; } ;;
    esac
    echo "######## E4 $cfg / $d  $(date)  chunks: $(echo $chunks | wc -w)" | tee -a logs/e4_live.log
    HISTORY_MODE="$mode" ADAPTER="$adapter" RETRIEVERS=e5 ENGINE=openai WORKERS=8 bash scripts/run_chunk.sh $chunks 2>&1 | tee -a logs/e4_live.log
  done
done
echo "E4 queue done $(date)" | tee -a logs/e4_live.log
