#!/usr/bin/env bash
# Pull finished work from the laptop (WSL2 clone, scripts/run_queue_laptop.sh) into this checkout WITHOUT ever
# overwriting this machine's own results:
#   results/machines/<machine>/chunks/<chunk>/*.jsonl     always: the laptop's files, verbatim (incl. overlap slices)
#   results/chunks/<chunk>/*.jsonl                        only for chunks this Mac has no records of (disjoint chunks),
#                                                         so aggregate_chunks.py / audit_baselines.py see every machine
#   to_export/results/<chunk>.zip                         laptop zips; overlap-slice zips get a __<machine> suffix because
#                                                         every machine runs the overlap slices under the same chunk name
# Usage: bash scripts/pull_laptop_results.sh [ssh-host]
set -euo pipefail
cd "$(dirname "$0")/.."
HOST="${1:-winbox}"
# LAPTOP_SSH: complete ssh command up to and including the host (todo/laptop.sh exports it); default: ssh host alias "$HOST"
LAPTOP_SSH="${LAPTOP_SSH:-ssh -o BatchMode=yes $HOST}"
MACHINE="${LAPTOP_MACHINE:-tanush-laptop-rtx3070-wsl2}"
STAGE="$(mktemp -d)"; trap 'rm -rf "$STAGE"' EXIT
REMOTE='wsl -d Ubuntu-24.04 -u root -- bash -c "cd /root/IR_Project && tar cf - results/chunks to_export/results 2>/dev/null"'
echo "[pull] $HOST -> staging  $(date +%T)"
$LAPTOP_SSH "$REMOTE" | tar xf - -C "$STAGE"
MT="results/machines/$MACHINE/chunks"; mkdir -p "$MT" results/chunks to_export/results
for d in "$STAGE"/results/chunks/*/; do
  [ -d "$d" ] || continue
  chunk=$(basename "$d"); mkdir -p "$MT/$chunk"
  cp -p "$d"/* "$MT/$chunk/" 2>/dev/null || true                      # 1) per-machine copy, always
  if [[ "$chunk" == *overlap* ]]; then continue; fi                     # 2) overlap slices never enter results/chunks
  mkdir -p "results/chunks/$chunk"
  for f in "$d"*.jsonl; do                                              # per run file: never overwrite a run this Mac made itself
    [ -f "$f" ] || continue
    own="results/chunks/$chunk/$(basename "$f")"
    if [ -f "$own" ] && grep -q '"machine": "Srishtis-MacBook' "$own" 2>/dev/null; then
      echo "[pull] SKIP $chunk/$(basename "$f"): this Mac has its own records of that run"; continue
    fi
    cp -p "$f" "$own"
  done
done
for z in "$STAGE"/to_export/results/*.zip; do
  [ -f "$z" ] || continue
  n=$(basename "$z" .zip)
  if [[ "$n" == *overlap* ]]; then cp -p "$z" "to_export/results/${n}__${MACHINE}.zip"; else cp -p "$z" "to_export/results/$n.zip"; fi
done
echo "[pull] laptop chunks mirrored under $MT:"; ls "$MT" | sed 's/^/   /'
echo "[pull] laptop chunk dirs now in results/chunks (disjoint only):"
for d in results/chunks/*/; do grep -lq "\"machine\": \"$MACHINE\"" "$d"*.jsonl 2>/dev/null && echo "   $(basename "$d")"; done
echo "[pull] zips in to_export/results: $(ls to_export/results/*.zip 2>/dev/null | wc -l | tr -d ' ')"
