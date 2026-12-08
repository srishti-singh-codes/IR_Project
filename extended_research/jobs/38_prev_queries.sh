#!/usr/bin/env bash
# RQ2 against the history ITER recommends: the earlier sub-queries of the same trajectory (no document text, no
# attention), in our input format.  B7 = question + sub-query + earlier sub-queries (most recent first under the
# 64-token budget), B7q = the same without the question.  Compared with B1 (no history), B2 (latest reasoning) and
# B6 (attention sentences) on the Table 1c search states.  E5 on the three datasets (about 6 minutes each) and the
# untuned Qwen3-Embedding-0.6B on the three datasets (about 12 minutes each).  Replay only.  About 1 hour.
# Output: results/ours/xr/e3_prevq/ and results/ours/xr/e3_prevq_qwen3/
source "${REPO:?}/extended_research/jobs/_env.sh"; free_gpu
R="$PY -m earned_retrieval.history.replay --prev-queries"
rc=0
for d in hotpotqa musique twowiki; do
  $R --dataset "$d" --tag prevq || rc=1
  $R --dataset "$d" --retriever qwen3-0.6b --tag prevq_qwen3 || rc=1
done
exit $rc
