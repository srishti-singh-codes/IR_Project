#!/usr/bin/env bash
# RQ4: retriever trained on agent A's trajectories, deployed under agents B1/B2 (Mac-able) and B3/B4 (CUDA).
# Released retrievers (Agentic-R_e5, Critic-Embed) were trained for *other* agents, so they are zero-training
# policy-shift baselines under the same B agents.
set -euo pipefail; source "$(dirname "$0")/common.sh"
B1="PeterJinGo/SearchR1-nq_hotpotqa_train-qwen2.5-3b-it-em-grpo-v0.3"
B2="PeterJinGo/SearchR1-nq_hotpotqa_train-qwen2.5-3b-em-ppo-v0.3"
B3="PeterJinGo/SearchR1-nq_hotpotqa_train-qwen2.5-7b-em-ppo-v0.3"
B4="liuwenhan/triviaqa_hotpotqa_train-search-r1-ppo-qwen2.5-7b-em-iter1"
AGENTS="${AGENTS:-$B1 $B2}"
for d in $DATASETS; do
  ADAPTER="${ADAPTER:-results/ours/adapters/${d}/${d}_train_e5_subquery.C3_seed0.pt}"   # A-trained (E2)
  for a in $AGENTS; do
    tag="agent-$(basename "$a" | tr -c 'A-Za-z0-9\n' '-' | cut -c1-40)"
    for r in e5 agentic-r critic-embed; do
      $ER rollout --dataset "$d" --split test --retriever "$r" --agent "$a" --limit "$LIMIT" --tag "$tag"
    done
    # (1) A-trained adapter replayed on B's logged e5 trajectories: retrieval metrics only
    $PY -m earned_retrieval.adapter.train --cond C3 --train "results/baselines/${d}_train_e5_subquery.jsonl" \
        --test "results/baselines/${d}_test_e5_subquery_${tag}.jsonl" --seeds 0 --epochs 0 --out-dir "results/ours/rq4/${d}_${tag}" || true
    # (2) live rollout of agent B with the A-trained adapter
    [ -f "$ADAPTER" ] && $ER rollout --dataset "$d" --split test --retriever e5 --agent "$a" --adapter "$ADAPTER" --limit "$LIMIT" --tag "$tag"
  done
done
uv run python scripts/collect_results.py
