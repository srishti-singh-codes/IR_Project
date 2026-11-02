#!/usr/bin/env bash
# Back up every machine's raw trajectory results (and run logs) to a folder OUTSIDE the repo on this Mac, so a
# bad merge, a git mistake or a dead laptop cannot lose them.  Safe to re-run at any time: the copy is additive
# (files are only added or refreshed, never deleted), one sub-tree per machine, and a README + MANIFEST
# are rewritten on every run.
#
#   bash scripts/backup_results.sh            # back up the Mac's own results and pull the laptop's over ssh
#   bash scripts/backup_results.sh --local    # Mac only (laptop unreachable)
#   BACKUP_ROOT=/Volumes/Drive/IR_Project_backup bash scripts/backup_results.sh
#
# Layout (BACKUP_ROOT defaults to ~/Backups/IR_Project):
#   README.md                                   what this is, how it was made, how to restore
#   MANIFEST.txt                                every file with size and sha256, regenerated per run
#   <machine>/results/chunks/<chunk>/<run>.jsonl   raw per-chunk trajectories, exactly as written by that machine
#   <machine>/results/aggregated/               merged runs + metrics (Mac only; the laptop does not aggregate)
#   <machine>/results/bench/                    audit logs
#   <machine>/logs/                             chunk_*.log, run_queue_*.log, vllm server logs
#   <machine>/to_export/results/*.zip           the staged chunk zips (what goes to Drive)
# <machine> is the value written into each record's "machine" field, so a backup file can always be matched to
# the trajectory rows that came from it (Srishtis-MacBook-Pro.local, tanush-laptop-rtx3070-wsl2).
set -uo pipefail
cd "$(dirname "$0")/.."
ROOT="${BACKUP_ROOT:-$HOME/Backups/IR_Project}"
MAC="$(hostname)"
LAPTOP="${LAPTOP_MACHINE:-tanush-laptop-rtx3070-wsl2}"
LAPTOP_SSH="${LAPTOP_SSH:-winbox}"
LAPTOP_REPO="${LAPTOP_REPO:-/root/IR_Project}"
LOCAL_ONLY=0; [ "${1:-}" = "--local" ] && LOCAL_ONLY=1
mkdir -p "$ROOT/$MAC" "$ROOT/$LAPTOP"
stamp="$(date '+%Y-%m-%d %H:%M %Z')"
echo "[backup] root: $ROOT   ($stamp)"

# 1. this Mac: rsync (additive, no --delete) the raw results, aggregates, audits, logs and staged zips
for d in results/chunks results/aggregated results/bench results/machines results/ours logs to_export/results; do
  [ -d "$d" ] || continue
  mkdir -p "$ROOT/$MAC/$d"
  rsync -a --no-perms --omit-dir-times "$d/" "$ROOT/$MAC/$d/"
done
echo "[backup] Mac: $(find "$ROOT/$MAC/results/chunks" -name '*.jsonl' | wc -l | tr -d ' ') chunk files"

# 2. the laptop: stream a tar of its results and logs over ssh (WSL distro), extract additively
if [ "$LOCAL_ONLY" = 0 ]; then
  if ssh -o ConnectTimeout=20 "$LAPTOP_SSH" 'exit' 2>/dev/null; then
    tmp="$(mktemp -d)"
    if ssh "$LAPTOP_SSH" "wsl -d Ubuntu-24.04 -u root -- bash -lc 'cd $LAPTOP_REPO && tar cf - results/chunks results/bench results/ours logs to_export/results 2>/dev/null'" \
         | tar xf - -C "$tmp" 2>/dev/null; then
      for d in results/chunks results/bench results/ours logs to_export/results; do
        [ -d "$tmp/$d" ] || continue
        mkdir -p "$ROOT/$LAPTOP/$d"
        rsync -a --no-perms --omit-dir-times "$tmp/$d/" "$ROOT/$LAPTOP/$d/"
      done
      echo "[backup] laptop: $(find "$ROOT/$LAPTOP/results/chunks" -name '*.jsonl' | wc -l | tr -d ' ') chunk files"
    else
      echo "[backup] laptop: tar over ssh failed; laptop tree left as it was"
    fi
    rm -rf "$tmp"
  else
    echo "[backup] laptop: unreachable ($LAPTOP_SSH); laptop tree left as it was"
  fi
fi

# 3. manifest + README
( cd "$ROOT" && find . -type f ! -name MANIFEST.txt ! -name README.md -print0 | sort -z \
    | xargs -0 shasum -a 256 | awk '{print $2"\t"$1}' ) > "$ROOT/MANIFEST.sha256.tmp"
{
  echo "# IR_Project results backup manifest"
  echo "# written $stamp by scripts/backup_results.sh on $MAC; columns: path, bytes, sha256"
  while IFS=$'\t' read -r path sha; do
    printf '%s\t%s\t%s\n' "$path" "$(stat -f %z "$ROOT/$path")" "$sha"
  done < "$ROOT/MANIFEST.sha256.tmp"
} > "$ROOT/MANIFEST.txt"
rm -f "$ROOT/MANIFEST.sha256.tmp"

n_files=$(grep -vc '^#' "$ROOT/MANIFEST.txt")
size=$(du -sh "$ROOT" | cut -f1)
cat > "$ROOT/README.md" <<EOF
# IR_Project results backup

Raw outputs of the "Earned, Not Lucky" (CS646 F26) experiment runs, copied out of the repository so that no git
operation, merge or machine failure can lose them. Last refreshed **$stamp** by \`scripts/backup_results.sh\`
($n_files files, $size). The copy is additive: files are added or refreshed, never deleted here.

## Layout

| path | what it is |
|---|---|
| \`<machine>/results/chunks/<chunk>/<retriever>_subquery.jsonl\` | one JSON record per question: the agent's full trajectory (turns, sub-queries, retrieved passage ids, answer) plus provenance (machine, platform, device, engine, workers, commit, chunk, corpus tag) |
| \`<machine>/results/aggregated/\` | merged per-run files (\`*.jsonl.gz\`), per-cell \`*.metrics.json\`, \`TABLE1a.md\` (Mac only) |
| \`<machine>/results/bench/\` | audit outputs (\`audit_*.txt\`) |
| \`<machine>/results/machines/\` | the Mac's copies of other machines' runs (overlap slices), as pulled by \`scripts/pull_laptop_results.sh\` |
| \`<machine>/logs/\` | per-chunk run logs with per-question EM / recall / timing, queue logs, vLLM server logs |
| \`<machine>/to_export/results/*.zip\` | the per-chunk zips staged for Google Drive (IR_Project / results / chunks) |
| \`MANIFEST.txt\` | every file with size and sha256 |

\`<machine>\` is the exact string stored in each record's \`machine\` field:

- \`Srishtis-MacBook-Pro.local\` — M-series Mac, vllm-metal bf16 server, MPS query encoders
- \`tanush-laptop-rtx3070-wsl2\` — Windows 10 laptop, RTX 3070 (8 GB) under WSL2 Ubuntu, vLLM-CUDA bf16 server, CPU query encoders

Chunk names (\`<dataset>-<split>-<part>-<hash>\`) are defined in \`downloadable_files/chunks/CHUNKS.md\` of the repo;
the two \`*-overlap50-*\` slices were run by **both** machines on purpose (cross-machine agreement), so the same
chunk name appears under both machine folders with different contents. Never merge those two by file name.

## How to restore

1. Clone the repo and fetch \`downloadable_files/\` (data + indexes) per its README.
2. Copy \`<machine>/results/chunks/\` back into \`results/chunks/\` **for disjoint chunks only**; put the other
   machine's overlap slices under \`results/machines/<machine>/chunks/\` (what \`pull_laptop_results.sh\` does).
3. \`uv run python scripts/audit_baselines.py\` (expect 0 fail) then \`uv run python scripts/aggregate_chunks.py\`.

## Refreshing this backup

\`bash scripts/backup_results.sh\` from the repo on the Mac (needs \`ssh winbox\` for the laptop part;
\`--local\` skips it). It is also run automatically after each laptop queue finishes.
EOF
echo "[backup] done: $n_files files, $size → $ROOT"
