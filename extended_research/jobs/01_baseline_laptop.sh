#!/usr/bin/env bash
# Laptop-only baseline.  Table 1a's E5 row mixes two machines (the Mac ran 5 HotpotQA and 4 MuSiQue chunks of 16), and the
# same agent on two machines disagrees on about one question in six.  This reruns those chunks here, so that
# `e5_subquery_laptop` is a 2,000-question baseline from one machine, the machine every E4 run came from.
# About 30 minutes.  Output: results/chunks/<chunk>/e5_subquery_laptop.jsonl
source "$(dirname "$0")/_env.sh" 2>/dev/null || source "${REPO:?}/extended_research/jobs/_env.sh"
for d in hotpotqa musique; do
  run=()
  for c in $(test_chunks "$d"); do
    f="results/chunks/$c/e5_subquery.jsonl"; t="results/chunks/$c/e5_subquery_laptop.jsonl"
    n=$(python3 -c "import json; print(len(json.load(open('downloadable_files/chunks/$c.json', encoding='utf-8'))['qids']))")
    if [ -f "$f" ] && [ "$(wc -l < "$f")" -ge "$n" ] && head -1 "$f" | grep -q "\"machine\": \"$ER_MACHINE\""; then
      [ -f "$t" ] || cp "$f" "$t"                       # this laptop's own baseline run of that chunk
    else
      run+=("$c")
    fi
  done
  echo "[xr] $d: ${#run[@]} chunks to rerun on this machine: ${run[*]:-none}"
  [ "${#run[@]}" -gt 0 ] && TAG=laptop live "${run[@]}"
done
exit 0
