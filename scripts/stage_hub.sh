#!/usr/bin/env bash
# Stage the files the team hub (Claude artifact) renders: run, then republish docs/hub/earned-not-lucky-hub.html
# with these files attached (see docs/hub/README.md).
set -euo pipefail
cd "$(dirname "$0")/.."
OUT="${1:-docs/hub/stage}"
mkdir -p "$OUT/docs"
cp docs/GUIDE.md docs/BASELINES.md docs/DATA.md docs/EXPERIMENT_PLAN.md docs/START_HERE.md docs/RQ1.md docs/BASELINES_EXPLAINED.md docs/TABLES.md docs/SPEED_ON_MAC.md docs/IDEAS.md "$OUT/docs/"
cp research/notes/papers.md research/notes/paper_deep_dives.md research/notes/survey_extra.md "$OUT/docs/"
cp results/summary.md README.md "$OUT/docs/"
cp docs/tutorial/main.pdf "$OUT/tutorial.pdf"
cp report/milestone1/main.pdf "$OUT/milestone1.pdf"
cp research/papers/IR_Project_Proposal.pdf "$OUT/proposal.pdf"
cp research/papers/Milestone1_requirements.pdf "$OUT/milestone1_requirements.pdf"
cp docs/hub/earned-not-lucky-hub.html "$OUT/"
ls -R "$OUT"
