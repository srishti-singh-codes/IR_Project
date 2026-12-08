#!/usr/bin/env bash
# Job 32c gave the attention-weight adapter +1.8 EM [-0.1, +3.6] over the uniform-weight adapter on 2Wiki, live, with
# ONE training seed.  Here: training seeds 1 and 2 of both adapters (same steps, 2Wiki attention variant), each run
# live on the 2,000 test questions, so the comparison has three seeds like the MuSiQue one of job 30.
# Four live runs of about 53 minutes: about 3.6 hours.
# Output: results/aggregated/twowiki_test_e5_subquery_adapter-{C2-matched,R3-A-full}_seed{1,2}.jsonl.gz
source "${REPO:?}/extended_research/jobs/_env.sh"; free_gpu
D=twowiki; O=results/ours/xr/twowiki_e2_all0_saved
$PY -m earned_retrieval.adapter.train --dataset "$D" --inputs q --layer all --eta 0 --seeds 1 2 --out-root "${O}_s12" || exit 1
start_server || exit 1
rc=0
for s in 1 2; do
  for c in C2-matched R3-A-full; do
    A="${O}_s12/$D/q/${c}_seed$s.pt"
    [ -f "$A" ] || { echo "[xr] no adapter at $A"; ls "${O}_s12/$D/q"; rc=1; continue; }
    ER_DEVICE=cpu $ER rollout --dataset "$D" --split test --retriever e5 --corpus "$D" --engine openai \
        --engine-url http://localhost:8011 --workers 8 --adapter "$A" 2>&1 | grep -vE "Warning|warn\(|^\s*$" || rc=1
    f="results/baselines/${D}_test_e5_subquery_adapter-${c}_seed$s.jsonl"
    [ -f "$f" ] && gzip -c "$f" > "results/aggregated/$(basename "$f").gz" || rc=1
  done
done
free_gpu
exit $rc
