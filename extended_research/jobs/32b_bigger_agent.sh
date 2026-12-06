#!/usr/bin/env bash
# A larger agent: the released Search-R1 7B checkpoint.  It does not fit an 8 GB card in bf16 (about 15 GB), so it is
# loaded in 4-bit (bitsandbytes) -- a QUANTISED policy, unlike every other row, and labelled so (tag agent7B4bit).
# Pilot on the 500 original test questions per dataset: E5, question + sub-query, E5 + the C2 adapter, and E5 with the
# gold passages blocked (job 21's protocol: does a larger agent recall more of what the 3B agent has to read?).
# This job is an attempt: if the 4-bit server does not start it fails and the queue goes on.
# The checkpoint is 30.5 GB on disk (seven float32 files).  As job 12 it held the queue for three hours with the GPU
# idle while the download crawled and stalled (6 Dec), so the download now runs on its own (tmux session `dl`, log
# logs/xr/download_7b.log) and this job comes after the short GPU jobs.  Here the download only gets 30 more minutes
# to finish what is missing; if the files are still incomplete the job fails and the queue goes on.
source "${REPO:?}/extended_research/jobs/_env.sh"; free_gpu
A7="PeterJinGo/SearchR1-nq_hotpotqa_train-qwen2.5-7b-em-ppo-v0.3"
HF_HUB_OFFLINE=0 uv pip install -q bitsandbytes || exit 1
HF_HUB_OFFLINE=0 timeout 1800 $PY -c "from huggingface_hub import snapshot_download; print(snapshot_download('$A7'))" | tail -1
[ "${PIPESTATUS[0]}" = 0 ] || { echo "[xr] the 7B checkpoint is not completely downloaded; see logs/xr/download_7b.log"; exit 1; }
export GPU_MEM=0.92 MAX_NUM_SEQS=4 MAX_MODEL_LEN=6144 EXTRA_ARGS="--quantization bitsandbytes --max-num-batched-tokens 2048"
start_server "$A7" || { tail -30 logs/vllm_cuda_server.log; exit 1; }
for d in hotpotqa musique; do
  AGENT="$A7" TAG=agent7B4bit WORKERS=4 live $(pilot_chunks "$d")
  AGENT="$A7" TAG=agent7B4bit WORKERS=4 HISTORY_MODE=Qq live $(pilot_chunks "$d")
  AGENT="$A7" TAG=agent7B4bit WORKERS=4 ADAPTER="results/ours/e2/$d/q/C2_seed0.pt" live $(pilot_chunks "$d")
  AGENT="$A7" TAG=agent7B4bit WORKERS=4 BLOCK_GOLD=1 live $(pilot_chunks "$d")
done
