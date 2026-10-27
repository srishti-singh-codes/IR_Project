# shared settings for experiment scripts; override with env vars
cd "$(dirname "${BASH_SOURCE[0]}")/../.."
export HF_HUB_OFFLINE="${HF_HUB_OFFLINE:-0}"
LIMIT="${LIMIT:-0}"            # 0 = full split
DATASETS="${DATASETS:-hotpotqa musique}"
RETRIEVER="${RETRIEVER:-e5}"
AGENT_A="PeterJinGo/SearchR1-nq_hotpotqa_train-qwen2.5-3b-it-em-ppo-v0.3"
PY="uv run python"
ER="uv run er"
