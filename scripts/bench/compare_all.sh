#!/usr/bin/env bash
set -u
cd /Users/srishti/Github/IR_Project
export HF_HUB_OFFLINE=1
PY=.venv/bin/python
echo "=== HF $(date)"; $PY /private/tmp/claude-501/-Users-srishti-Github-IR-Project/2ff65470-9bab-487c-90d5-6da5d3834476/scratchpad/bench/engine_compare.py --engine hf --n 12 --out /private/tmp/claude-501/-Users-srishti-Github-IR-Project/2ff65470-9bab-487c-90d5-6da5d3834476/scratchpad/bench/traj_hf.jsonl 2>&1 | grep -v -i "warn\|deprecat\|Loading checkpoint\|generation flags"
echo "=== MLX $(date)"; $PY /private/tmp/claude-501/-Users-srishti-Github-IR-Project/2ff65470-9bab-487c-90d5-6da5d3834476/scratchpad/bench/engine_compare.py --engine mlx --n 12 --out /private/tmp/claude-501/-Users-srishti-Github-IR-Project/2ff65470-9bab-487c-90d5-6da5d3834476/scratchpad/bench/traj_mlx.jsonl 2>&1 | grep -v -i "warn\|deprecat"
echo "=== vllm-metal (max-num-seqs 1) $(date)"
/opt/homebrew/bin/vllm serve /private/tmp/claude-501/-Users-srishti-Github-IR-Project/d71f9567-49cd-4a81-b974-e099911e2bb7/scratchpad/mlx/searchr1-3b-it-bf16 --served-model-name searchr1 --port 8011 --max-model-len 4096 --max-num-seqs 1 > /private/tmp/claude-501/-Users-srishti-Github-IR-Project/2ff65470-9bab-487c-90d5-6da5d3834476/scratchpad/bench/server_cmp.log 2>&1 & SP=$!
for i in $(seq 1 60); do curl -fs localhost:8011/v1/models >/dev/null 2>&1 && break; sleep 5; done
$PY /private/tmp/claude-501/-Users-srishti-Github-IR-Project/2ff65470-9bab-487c-90d5-6da5d3834476/scratchpad/bench/engine_compare.py --engine vllm --n 12 --out /private/tmp/claude-501/-Users-srishti-Github-IR-Project/2ff65470-9bab-487c-90d5-6da5d3834476/scratchpad/bench/traj_vllm.jsonl 2>&1 | grep -v -i "warn\|deprecat"
kill $SP; sleep 2
echo "=== done $(date)"
