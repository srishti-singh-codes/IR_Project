#!/usr/bin/env bash
# Job queue for the extended research, run ON THE LAPTOP inside tmux:
#   (from the Mac)  bash todo/laptop.sh run xr "bash extended_research/queue_runner.sh"
# It runs extended_research/jobs/NN_*.sh one after another, in name order, each exactly once
# (finished: logs/xr/done.txt, failed: logs/xr/failed.txt; delete a line there to run that job again).
# Between jobs it brings the checkout up to date with origin/<branch>, so a job (or a fix) pushed to the branch is
# picked up without touching anything that is running.  When nothing is left it waits and checks again every
# 2 minutes; `touch logs/xr/STOP` ends it.  Per-job log: logs/xr/<job>.log; overview: logs/xr/queue.log.
set -uo pipefail
if [ "${XR_COPIED:-}" != 1 ]; then              # run from a copy, so a code update can never change the running script
  export REPO="$(cd "$(dirname "$0")/.." && pwd)" XR_COPIED=1
  cp "$0" /tmp/xr_queue_runner.sh && exec bash /tmp/xr_queue_runner.sh "$@"
fi
cd "$REPO" || exit 1
BRANCH="${XR_BRANCH:-extended-research}"
mkdir -p logs/xr; touch logs/xr/done.txt logs/xr/failed.txt; rm -f logs/xr/STOP
idle=0
while [ ! -f logs/xr/STOP ]; do
  if [ "${XR_NO_SYNC:-0}" != 1 ]; then
    (HF_HUB_OFFLINE=0 git fetch -q origin "$BRANCH" && git checkout -q -f -B "$BRANCH" "origin/$BRANCH") 2>/dev/null \
      || echo "[xr] could not sync with origin/$BRANCH (offline?); using the code that is here" >> logs/xr/queue.log
  fi
  next=""
  for j in extended_research/jobs/[0-9]*.sh; do
    n=$(basename "$j" .sh)
    grep -qx "$n" logs/xr/done.txt logs/xr/failed.txt || { next="$j"; break; }
  done
  if [ -z "$next" ]; then
    idle=$((idle + 1)); [ "$idle" -ge "${XR_IDLE_LIMIT:-1440}" ] && break      # default: give up after 48 idle hours
    sleep 120; continue
  fi
  idle=0; n=$(basename "$next" .sh); cp "$next" "/tmp/xr_job_$n.sh"
  echo "[xr] === start $n  $(date)  commit $(git rev-parse --short HEAD)" | tee -a logs/xr/queue.log
  if bash "/tmp/xr_job_$n.sh" > "logs/xr/$n.log" 2>&1; then
    echo "$n" >> logs/xr/done.txt;   echo "[xr] === done  $n  $(date)" | tee -a logs/xr/queue.log
  else
    echo "$n" >> logs/xr/failed.txt; echo "[xr] === FAILED $n  $(date)  (logs/xr/$n.log)" | tee -a logs/xr/queue.log
  fi
  pkill -f "vllm serve" 2>/dev/null; sleep 5                                   # never leave an agent server on the GPU
done
echo "[xr] queue runner stopped  $(date)" | tee -a logs/xr/queue.log
