#!/usr/bin/env bash
# RQ4 pilot (Table 3): retrievers built for agent A, deployed under other released Search-R1 agents.
#   B1 = 3B-instruct trained with GRPO, B2 = 3B base model trained with PPO  (both fit the 8 GB GPU like agent A)
# For each agent B and dataset, live rollouts on the four original test chunks (c1of4..c4of4 = 500 questions) with
#   e5 | agentic-r | critic-embed | e5 + the adapter trained on A's trajectories (E2 condition $ADAPTER_COND, seed 0)
# Agent A's rows on the same 500 questions are the Table 1a / E4 files of those chunks.
# Chunk mode, fixed engine settings, resumable.  Needs internet once per agent (model download, ~6 GB each).
# AGENTS="B1" / DATASETS="hotpotqa" / CONFIGS="e5 adapter" narrow the run.  Log: logs/rq4.log
set -uo pipefail
cd "$(dirname "$0")/../.."
export PATH="$HOME/.local/bin:$PATH"
if command -v nvidia-smi >/dev/null 2>&1; then
  export ER_DEVICE="${ER_DEVICE:-cpu}" GPU_MEM="${GPU_MEM:-0.86}" EXTRA_ARGS="${EXTRA_ARGS:---max-num-batched-tokens 2048}"
fi
B1="PeterJinGo/SearchR1-nq_hotpotqa_train-qwen2.5-3b-it-em-grpo-v0.3"
B2="PeterJinGo/SearchR1-nq_hotpotqa_train-qwen2.5-3b-em-ppo-v0.3"
AGENTS="${AGENTS:-B1 B2}"
DATASETS="${DATASETS:-hotpotqa musique}"
CONFIGS="${CONFIGS:-e5 agentic-r critic-embed adapter}"
ADAPTER_COND="${ADAPTER_COND:-C2}"
mkdir -p logs
for name in $AGENTS; do
  agent="${!name}"
  echo "######## RQ4 agent $name = $agent  $(date)" | tee -a logs/rq4.log
  pkill -f "vllm serve" 2>/dev/null; sleep 5                       # never reuse a server that holds another agent
  HF_HUB_OFFLINE=0 uv run python -c "from huggingface_hub import snapshot_download; snapshot_download('$agent')" 2>&1 | tail -1 | tee -a logs/rq4.log
  for d in $DATASETS; do
    chunks=$(ls downloadable_files/chunks/ | grep -E "^${d}-test-c[0-9]of4-[0-9a-f]+\.json$" | sed 's/\.json$//' | tr '\n' ' ')
    for cfg in $CONFIGS; do
      if [ "$cfg" = adapter ]; then r=e5; ad="results/ours/e2/${d}/q/${ADAPTER_COND}_seed0.pt"; [ -f "$ad" ] || { echo "missing $ad" | tee -a logs/rq4.log; continue; }
      else r="$cfg"; ad=""; fi
      echo "#### RQ4 $name / $d / $cfg  $(date)" | tee -a logs/rq4.log
      AGENT="$agent" TAG="agent$name" ADAPTER="$ad" RETRIEVERS="$r" ENGINE=openai WORKERS=8 HF_HUB_OFFLINE=1 \
        bash scripts/run_chunk.sh $chunks 2>&1 | tee -a logs/rq4.log
    done
  done
done
pkill -f "vllm serve" 2>/dev/null
echo "RQ4 queue done $(date)" | tee -a logs/rq4.log
