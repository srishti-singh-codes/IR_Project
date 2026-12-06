#!/usr/bin/env bash
# Closed-book rollouts: every search returns nothing (the agent reads <information></information>), the loop is
# otherwise unchanged.  Job 21 blocked the gold passages and found that what survives is read from other passages or is
# a choice between two options.  PathRouter (arXiv:2606.16409) attributes such "shortcut" answers to the model's
# memory, without a run that removes the evidence.  This is the direct test for our agent: with no passage at all, a
# correct answer can only come from the agent's own weights or from a guess.
# 2,000 test questions per dataset, the same questions as jobs 01, 21 and 32d (their paired baselines).  At most the
# time of the blocked runs: 55 minutes for HotpotQA and for MuSiQue, 1.3 hours for 2Wiki.
# Output: results/chunks/<chunk>/e5_subquery_emptysearch.jsonl (HotpotQA, MuSiQue) and
#         results/aggregated/twowiki_test_e5_subquery_emptysearch.jsonl.gz
source "${REPO:?}/extended_research/jobs/_env.sh"; free_gpu      # free_gpu: the server must be the 3B agent, never one left by another job
rc=0
for d in musique hotpotqa; do
  EMPTY_SEARCH=1 live $(test_chunks "$d")
  n=0
  for c in $(test_chunks "$d"); do f="results/chunks/$c/e5_subquery_emptysearch.jsonl"; [ -f "$f" ] && n=$((n + $(wc -l < "$f"))); done
  echo "[xr] $d test, every search empty: $n trajectories"
  [ "$n" -ge 2000 ] || { echo "[xr] expected 2000 trajectories"; rc=1; }
done

# 2Wiki has no chunks: one rollout over its test split, as in job 32d.  The server of the runs above is stopped first.
free_gpu; for _ in $(seq 1 12); do curl -fs localhost:8011/v1/models >/dev/null 2>&1 || break; sleep 5; done
D=twowiki; f="results/baselines/${D}_test_e5_subquery_emptysearch.jsonl"
start_server || exit 1
ER_DEVICE=cpu $ER rollout --dataset "$D" --split test --retriever e5 --corpus "$D" --engine openai \
    --engine-url http://localhost:8011 --workers 8 --empty-search 2>&1 | grep -vE "Warning|warn\(|^\s*$"
[ -s "$f" ] || { echo "[xr] no output at $f"; exit 1; }
n=$(wc -l < "$f"); echo "[xr] $D test, every search empty: $n trajectories"
mkdir -p results/aggregated && gzip -c "$f" > "results/aggregated/$(basename "$f").gz"
[ "$n" -ge 2000 ] || { echo "[xr] expected 2000 trajectories"; rc=1; }
exit $rc
