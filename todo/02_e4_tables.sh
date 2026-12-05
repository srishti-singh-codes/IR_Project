#!/usr/bin/env bash
# TO-DO 2 (on the Mac, a minute): merge the pulled live rollouts and build the E4 comparison table.
#   bash todo/pull_results.sh && bash todo/02_e4_tables.sh
# Writes results/aggregated/<dataset>_test_<run>.{jsonl.gz,metrics.json}, TABLE1a.md and TABLE_E4.md
# (every run against the E5 sub-query baseline, paired bootstrap over questions).
set -euo pipefail
cd "$(dirname "$0")/.."
uv run python scripts/aggregate_chunks.py | tail -40
uv run python scripts/compare_live.py                                   # every run against agent A with E5 (TABLE_E4)
# does evidence filtering matter live?  C2 and G1 adapters against the C1 adapter (same machine, same questions)
uv run python scripts/compare_live.py --baseline e5_subquery_adapter-C1_seed0 --out results/aggregated/TABLE_E4_vsC1.md \
  --runs e5_subquery_adapter-C2_seed0 e5_subquery_adapter-G1_seed0 >/dev/null
# RQ4: under each other agent, the retrievers against E5 under that same agent
for b in B1 B2; do
  uv run python scripts/compare_live.py --baseline "e5_subquery_agent$b" --out "results/aggregated/TABLE_RQ4_$b.md" \
    --runs "agentic-r_subquery_agent$b" "critic-embed_subquery_agent$b" "e5_subquery_agent${b}_adapter-C2_seed0" | grep -v "^\[compare\]" || true
done
echo
echo "Next: copy the rows of results/aggregated/TABLE_E4.md into docs/TABLES.md (Table 1a, the 'Ours' rows; Table 3 for agentB runs)."
echo "A run that shows fewer than 2,000 questions is not finished: bash todo/01_finish_e4_live.sh"
