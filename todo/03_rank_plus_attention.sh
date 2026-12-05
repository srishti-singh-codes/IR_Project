#!/usr/bin/env bash
# TO-DO 3 (CPU, under a minute): the open E1 question "does attention add to the retriever's own rank?"
#   bash todo/03_rank_plus_attention.sh
# Fits rank + attention on the 200 dev questions and compares within-step AUC against rank alone on the rest.
# Output on both machines: results/ours/attention/rank_combo_<dataset>_e5.json  (read "rank+attention_minus_rank")
source "$(dirname "$0")/laptop.sh"
connect || exit 1
bash "$TODO_DIR/laptop.sh" sync || echo "(continuing with the code that is on the laptop; if the module is missing, push and sync first)"
for d in hotpotqa musique; do
  echo "uv run python -m earned_retrieval.attention.rank_combo --dataset $d 2>&1 | grep -v Warning | tail -25" | remote
done
bash "$TODO_DIR/pull_results.sh"
