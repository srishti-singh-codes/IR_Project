#!/usr/bin/env bash
# Does the replay gain of attention-weighted positives on 2WikiMultiHopQA (jobs 10b, 10c) change the agent's answers?
# The adapter is trained again with the 2Wiki attention variant and kept this time; then two live runs of the 2,000
# test questions: the adapter with uniform weights (C2-matched) and the one with attention weights only (R3-A-full),
# same training steps, same seed.  The baseline without an adapter is the test run of job 10.  About 1.9 hours.
# Output: results/aggregated/twowiki_test_e5_subquery_adapter-{C2-matched,R3-A-full}_seed0.jsonl.gz
source "${REPO:?}/extended_research/jobs/_env.sh"; free_gpu
D=twowiki; O=results/ours/xr/twowiki_e2_all0_saved
$PY -m earned_retrieval.adapter.train --dataset "$D" --inputs q --layer all --eta 0 --seeds 0 --out-root "$O" || exit 1
start_server || exit 1
rc=0
for c in C2-matched R3-A-full; do
  A="$O/$D/q/${c}_seed0.pt"
  [ -f "$A" ] || { echo "[xr] no adapter at $A"; ls "$O/$D/q"; rc=1; continue; }
  ER_DEVICE=cpu $ER rollout --dataset "$D" --split test --retriever e5 --corpus "$D" --engine openai \
      --engine-url http://localhost:8011 --workers 8 --adapter "$A" 2>&1 | grep -vE "Warning|warn\(|^\s*$" || rc=1
  f="results/baselines/${D}_test_e5_subquery_adapter-${c}_seed0.jsonl"
  [ -f "$f" ] && gzip -c "$f" > "results/aggregated/$(basename "$f").gz" || rc=1
done
exit $rc
