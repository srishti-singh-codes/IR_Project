#!/usr/bin/env bash
# Agreement check of the three engines on the same N questions (default 20, HotpotQA test, E5), one after another
# so each has the GPU to itself. Output: results/baselines/hotpotqa_test_e5_subquery_eng-*.jsonl and a Markdown
# table from scripts/bench/engine_agreement.py. Log: logs/engine_agreement.log
#   N=20 bash scripts/bench/engine_agreement.sh
set -uo pipefail
cd "$(dirname "$0")/../.."
N="${N:-20}"
export HF_HUB_OFFLINE=1
L=logs/engine_agreement.log; mkdir -p logs results/bench
run() {  # skips a leg whose output already holds N records (so the script can be re-run after a failure)
  tag="${@: -1}"; f="results/baselines/hotpotqa_test_e5_subquery_${tag}.jsonl"
  if [ -f "$f" ] && [ "$(wc -l < "$f")" -ge "$N" ]; then echo "=== $tag already complete, skipping" | tee -a "$L"; return; fi
  echo "=== $* $(date)" | tee -a "$L"
  uv run er rollout --dataset hotpotqa --retriever e5 --limit "$N" "$@" 2>&1 | grep --line-buffered -vE "Warning|warn\(|^\s*$" >> "$L"
}
need_server() { for t in eng-openai-x1 eng-openai-x8; do f="results/baselines/hotpotqa_test_e5_subquery_$t.jsonl"; { [ ! -f "$f" ] || [ "$(wc -l < "$f")" -lt "$N" ]; } && return 0; done; return 1; }

run --engine mlx --tag eng-mlx

SP=""
if need_server; then
  echo "=== starting vllm-metal server $(date)" | tee -a "$L"
  MAX_NUM_SEQS=8 bash scripts/serve_agent_vllm_metal.sh > logs/vllm_metal_server.log 2>&1 &
  SP=$!
  for i in $(seq 1 90); do curl -fs localhost:8011/v1/models >/dev/null 2>&1 && break; sleep 5; done
fi
if [ -n "$SP" ] && curl -fs localhost:8011/v1/models >/dev/null 2>&1; then
  echo "server up after $((i*5))s" | tee -a "$L"
  run --engine openai --engine-url http://localhost:8011 --workers 1 --tag eng-openai-x1
  run --engine openai --engine-url http://localhost:8011 --workers 8 --tag eng-openai-x8
elif [ -n "$SP" ]; then
  echo "vllm-metal server did not come up; see logs/vllm_metal_server.log" | tee -a "$L"
fi
[ -n "$SP" ] && { pkill -f "vllm serve" 2>/dev/null; kill $SP 2>/dev/null; sleep 3; }

run --engine transformers --tag eng-transformers

echo "=== agreement table $(date)" | tee -a "$L"
B=results/baselines/hotpotqa_test_e5_subquery
uv run python scripts/bench/engine_agreement.py "$B"_eng-transformers.jsonl "$B"_eng-mlx.jsonl "$B"_eng-openai-x1.jsonl "$B"_eng-openai-x8.jsonl \
  | tee results/bench/engine_agreement_n${N}.md | tee -a "$L"
echo "=== done $(date)" | tee -a "$L"
