#!/usr/bin/env bash
# Pull finished work from the laptop (WSL2 clone, see scripts/run_queue_laptop.sh) into this checkout:
#   results/chunks/<chunk>/*.jsonl   (so scripts/aggregate_chunks.py and audit_baselines.py see every machine's chunks)
#   to_export/results/<chunk>.zip    (what gets uploaded to Drive IR_Project / results / chunks /)
# Only adds or refreshes files; never deletes anything locally. Usage: bash scripts/pull_laptop_results.sh [ssh-host]
set -euo pipefail
cd "$(dirname "$0")/.."
HOST="${1:-winbox}"
REMOTE='wsl -d Ubuntu-24.04 -u root -- bash -c "cd /root/IR_Project && tar cf - results/chunks to_export/results 2>/dev/null"'
mkdir -p results/chunks to_export/results
echo "[pull] $HOST -> results/chunks + to_export/results  $(date +%T)"
ssh -o BatchMode=yes "$HOST" "$REMOTE" | tar xf - --keep-newer-files 2>/dev/null || true
echo "[pull] laptop chunk files now present locally:"
grep -l '"machine": "tanush-laptop' results/chunks/*/*.jsonl 2>/dev/null | sed 's#results/chunks/##' | sort | head -40
echo "[pull] export zips in to_export/results: $(ls to_export/results/*.zip 2>/dev/null | wc -l | tr -d ' ')"
uv run python scripts/downloadables.py export-results >/dev/null 2>&1 || true   # refreshes to_export/UPLOAD.md
