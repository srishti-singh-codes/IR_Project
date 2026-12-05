#!/usr/bin/env bash
# TO-DO 4 (GPU, roughly 3-4 hours; NOT yet run even once): RQ4 pilot, other agents with our retrievers (Table 3).
#   bash todo/04_rq4_policy_shift.sh                 agents B1 and B2, both datasets, 500 questions each
#   AGENTS=B1 DATASETS=hotpotqa bash todo/04_rq4_policy_shift.sh     a smaller first run (about 40 minutes)
# Run it only after E4 has finished (one GPU).  The laptop needs internet (it downloads two 6 GB agents once).
# Afterwards: bash todo/pull_results.sh && bash todo/02_e4_tables.sh   (runs are tagged agentB1 / agentB2)
source "$(dirname "$0")/laptop.sh"
connect || exit 1
if [ -n "$(busy)" ]; then echo "The laptop is busy (bash todo/laptop.sh status). Wait for it to finish first."; exit 1; fi
bash "$TODO_DIR/laptop.sh" sync || exit 1
bash "$TODO_DIR/laptop.sh" run rq4 "AGENTS='${AGENTS:-B1 B2}' DATASETS='${DATASETS:-hotpotqa musique}' CONFIGS='${CONFIGS:-e5 agentic-r critic-embed adapter}' bash scripts/experiments/rq4_policy_shift.sh"
bash "$TODO_DIR/laptop.sh" wait rq4
