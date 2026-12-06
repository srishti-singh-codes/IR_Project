#!/usr/bin/env bash
# Evidence-blocked rollouts on the third dataset (the same protocol as job 21, which covered HotpotQA and MuSiQue):
# the gold passages of each 2WikiMultiHopQA question can never be retrieved, everything else is unchanged.
# Job 21 found that this agent keeps a quarter to a third of its exact match and reads it from other passages.  2Wiki is
# the dataset where lucky answers sit in one question type (bridge-comparison: the answer is one of two named entities),
# so the question here is how much of the blocked score is a choice between two options.
# The paired baseline is the test run of job 10 (results/aggregated/twowiki_test_e5_subquery.jsonl.gz).
# 2,000 questions with the 3B agent, about 1.3 hours.
# Output: results/aggregated/twowiki_test_e5_subquery_blockgold.jsonl.gz
source "${REPO:?}/extended_research/jobs/_env.sh"; free_gpu      # free_gpu: the server must be the 3B agent, never one left by another job
D=twowiki; f="results/baselines/${D}_test_e5_subquery_blockgold.jsonl"
start_server || exit 1
ER_DEVICE=cpu $ER rollout --dataset "$D" --split test --retriever e5 --corpus "$D" --engine openai \
    --engine-url http://localhost:8011 --workers 8 --block-gold 2>&1 | grep -vE "Warning|warn\(|^\s*$" || exit 1
[ -s "$f" ] || { echo "[xr] no output at $f"; exit 1; }
n=$(wc -l < "$f"); echo "[xr] $D test, gold passages blocked: $n trajectories"
mkdir -p results/aggregated && gzip -c "$f" > "results/aggregated/$(basename "$f").gz"
[ "$n" -ge 2000 ] || { echo "[xr] expected 2000 trajectories"; exit 1; }
