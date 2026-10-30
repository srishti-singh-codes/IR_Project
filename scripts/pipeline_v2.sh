#!/usr/bin/env bash
# v2 data build and rerun, end to end, unattended (overnight on a Mac; same steps on a CUDA box):
#   1. build-data 2,000 test / 5,000 train per dataset (seed 0; the old 500 / 1,500 are the first block of each split)
#   2. verify that prefix against the archived v1 splits
#   3. extend the chunk files for the new questions (old chunk names and results stay valid)
#   4. rebuild the four indexes over the enlarged union corpus (unique corpus-bound names; resumable per shard)
#   5. manifest + pack → to_export/downloadable_files/
#   6. rerun test chunks 1, 2 and the overlap slice of both datasets (vllm-metal × 8) → to_export/results/
#   7. audit + aggregate
# Log: logs/pipeline_v2.log. Re-running the script skips what is already done (indexes exist; rollouts resume).
#   N_TEST=2000 N_TRAIN=5000 bash scripts/pipeline_v2.sh
set -uo pipefail
cd "$(dirname "$0")/.."
if [ -z "${ER_CAFFEINATED:-}" ] && command -v caffeinate >/dev/null 2>&1; then ER_CAFFEINATED=1 exec caffeinate -dims bash "$0" "$@"; fi
N_TEST="${N_TEST:-2000}"; N_TRAIN="${N_TRAIN:-5000}"
FROM_STEP="${FROM_STEP:-1}"   # resume after an interruption: FROM_STEP=4 skips the data build, prefix check and chunk extension; FROM_STEP=6 also skips indexes + packing
L=logs/pipeline_v2.log; mkdir -p logs
step() { echo; echo "=== $1  $(date)" | tee -a "$L"; }
run() { "$@" 2>&1 | grep --line-buffered -vE "Warning|warn\(|^\s*$" | tee -a "$L"; return "${PIPESTATUS[0]}"; }

if [ "$FROM_STEP" -le 3 ]; then
step "1. build-data n_test=$N_TEST n_train=$N_TRAIN"
run uv run er build-data --n-train "$N_TRAIN" --n-test "$N_TEST" --seed 0 || { echo "build-data failed" | tee -a "$L"; exit 1; }

step "2. verify the old questions are the first block of the new splits"
run uv run python - <<'EOF' || exit 1
import json, sys
from pathlib import Path
ok = True
for ds in ["hotpotqa", "musique"]:
    for split in ["test", "train"]:
        old = [json.loads(l)["id"] for l in open(f"downloadable_files/archive_v1/data/{ds}/{split}.jsonl", encoding="utf-8")]
        new = [json.loads(l)["id"] for l in open(f"downloadable_files/data/{ds}/{split}.jsonl", encoding="utf-8")]
        same = new[:len(old)] == old
        ok &= same
        print(f"{ds}/{split}: old {len(old)} == prefix of new {len(new)}: {same}")
    oc = {json.loads(l)["id"] for l in open(f"downloadable_files/archive_v1/data/{ds}/corpus.jsonl", encoding="utf-8")}
    nc = {json.loads(l)["id"] for l in open(f"downloadable_files/data/{ds}/corpus.jsonl", encoding="utf-8")}
    print(f"{ds}: old corpus {len(oc)} ⊂ new corpus {len(nc)}: {oc <= nc}")
    ok &= oc <= nc
print("PREFIX CHECK", "PASS" if ok else "FAIL")
sys.exit(0 if ok else 1)
EOF

step "3. extend chunks"
run uv run python scripts/make_chunks.py --extend | tail -5
fi  # FROM_STEP

if [ "$FROM_STEP" -le 5 ]; then
for r in bm25 e5 agentic-r critic-embed; do
  step "4. build-index $r"
  HF_HUB_OFFLINE=1 run uv run er build-index --retriever "$r" | grep -vE "^encode\[" || { echo "index $r failed" | tee -a "$L"; exit 1; }
done

step "5. manifest + pack"
run uv run python scripts/downloadables.py manifest | tail -2
run uv run python scripts/downloadables.py pack | tail -3
fi  # FROM_STEP <= 5

step "6. rerun test chunks 1, 2 and overlap of both datasets"
ENGINE=openai WORKERS=8 run bash scripts/run_chunk.sh \
  hotpotqa-test-c1of4-ac2940 hotpotqa-test-overlap50-22dd78 hotpotqa-test-c2of4-5a94c7 \
  musique-test-c1of4-d9724c musique-test-overlap50-4e7e43 musique-test-c2of4-b7733f

step "7. audit + aggregate"
mkdir -p results/bench
HF_HUB_OFFLINE=1 uv run python scripts/audit_baselines.py 2>&1 | grep -vE "Warning|warn\(" > results/bench/audit_v2.txt; grep -E "^(FAIL|SUMMARY)" results/bench/audit_v2.txt | tee -a "$L"
run uv run python scripts/aggregate_chunks.py | head -14
step "pipeline done"
