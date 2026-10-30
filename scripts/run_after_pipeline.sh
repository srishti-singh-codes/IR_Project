#!/usr/bin/env bash
# Follow-on queue: wait for scripts/pipeline_v2.sh to finish, then run every chunk listed in
# downloadable_files/chunks/QUEUE_mac.txt (one per line, in order) with the fixed engine settings.
# Detached, resumable; each finished chunk is zipped into to_export/results/. Log: logs/run_after_pipeline.log
set -uo pipefail
cd "$(dirname "$0")/.."
if [ -z "${ER_CAFFEINATED:-}" ] && command -v caffeinate >/dev/null 2>&1; then ER_CAFFEINATED=1 exec caffeinate -dims bash "$0" "$@"; fi
L=logs/run_after_pipeline.log; mkdir -p logs
echo "=== waiting for pipeline_v2 to finish  $(date)" | tee -a "$L"
until grep -q "pipeline done" logs/pipeline_v2.log 2>/dev/null && ! pgrep -f "bash scripts/pipeline_v2.sh" >/dev/null; do sleep 120; done
echo "=== pipeline finished; starting follow-on queue  $(date)" | tee -a "$L"
chunks=(); while IFS= read -r c; do [ -n "$c" ] && chunks+=("$c"); done < downloadable_files/chunks/QUEUE_mac.txt
ENGINE=openai WORKERS=8 bash scripts/run_chunk.sh "${chunks[@]}" 2>&1 | tee -a "$L"
echo "=== follow-on queue done  $(date)" | tee -a "$L"
HF_HUB_OFFLINE=1 uv run python scripts/audit_baselines.py 2>&1 | grep -vE "Warning|warn\(" > results/bench/audit_v2_all.txt
grep -E "^(FAIL|SUMMARY)" results/bench/audit_v2_all.txt | tee -a "$L"
uv run python scripts/aggregate_chunks.py 2>&1 | head -14 | tee -a "$L"
