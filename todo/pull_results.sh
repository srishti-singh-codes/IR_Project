#!/usr/bin/env bash
# Second script of every to-do: copy what the laptop produced back to this Mac and stage it for upload.
#   bash todo/pull_results.sh
# Safe to run at any time, also while a job is still running (you get what is finished so far), and as often as you like.
#   1. results/chunks/  (live rollouts)   -> results/machines/<laptop>/ and results/chunks/  (scripts/pull_laptop_results.sh;
#      a run file this Mac produced itself is never overwritten)
#   2. results/ours/    (E2, E3, attention, rank test) and the laptop's logs -> the same paths here
#   3. to_export/       refreshed (to_export/UPLOAD.md lists what goes where on Drive)
set -uo pipefail
source "$(dirname "$0")/laptop.sh"
cd "$REPO"
connect || exit 1
echo "[pull] 1/3 live-rollout chunks"
# A dropped connection ends a copy half-way (7 Dec: a truncated tar, and aggregation then ran on old files).  Both copies are
# safe to repeat, so each is tried up to three times, and the script exits 1 if one of them never succeeded.
FAILED=0
retry() { local n; for n in 1 2 3; do "$@" && return 0; echo "[pull] attempt $n of 3 failed"; [ "$n" = 3 ] || { sleep 20; connect || true; }; done; return 1; }
retry bash scripts/pull_laptop_results.sh || { echo "[pull] chunk pull FAILED after three attempts (see above)"; FAILED=1; }
echo "[pull] 2/3 results/ours and logs"
# (also: trajectories and data of datasets that exist only on the laptop, e.g. twowiki; missing paths are skipped)
# The exclude patterns are quoted for the laptop's shell: with nullglob an unquoted --exclude=*.x matches no file name and is
# dropped, and the pull then copies every cache file (about 4 GB).
copy_ours() {
  set -o pipefail
  $LAPTOP_SSH "wsl -d $DISTRO -u root -- bash -c \"cd $RDIR && shopt -s nullglob && tar cf - --exclude='qcache_*.npz' --exclude='index_*.npy' --exclude='*.attn.jsonl' --exclude='*.attn_heads.jsonl' --exclude='*.qattn.jsonl' --exclude='*.qattn_heads.jsonl' --exclude='heads_passages_*.npz' --exclude='*.parquet' --exclude=adapters --exclude=adapters_predraft --exclude=_smoke --exclude='*_smoke' results/ours logs results/aggregated/twowiki_* downloadable_files/data/twowiki*\"" 2>/dev/null | tar xf -
}
retry copy_ours && echo "[pull] results/ours and logs copied" || { echo "[pull] copying results/ours FAILED after three attempts"; FAILED=1; }
echo "[pull] 3/3 staging to_export/"
uv run python scripts/downloadables.py export-results 2>&1 | tail -1
echo
[ "$FAILED" = 0 ] || { echo "[pull] INCOMPLETE: at least one copy failed; do not aggregate, run this script again."; exit 1; }
echo "Done. Upload the files listed in to_export/UPLOAD.md to Drive (IR_Project / results / chunks /), then empty to_export/."
