#!/usr/bin/env bash
# TO-DO 2 (on the Mac, a minute): merge the pulled live rollouts and build the E4 comparison table.
#   bash todo/pull_results.sh && bash todo/02_e4_tables.sh
# Writes results/aggregated/<dataset>_test_<run>.{jsonl.gz,metrics.json}, TABLE1a.md and TABLE_E4.md
# (every run against the E5 sub-query baseline, paired bootstrap over questions).
set -euo pipefail
cd "$(dirname "$0")/.."
uv run python scripts/aggregate_chunks.py | tail -40
uv run python scripts/compare_live.py
echo
echo "Next: copy the rows of results/aggregated/TABLE_E4.md into docs/TABLES.md (Table 1a, the 'Ours' rows; Table 3 for agentB runs)."
echo "A run that shows fewer than 2,000 questions is not finished: bash todo/01_finish_e4_live.sh"
