#!/usr/bin/env bash
# TO-DO 1: finish the E4 live rollouts (5 configurations x 2 datasets x 2,000 test questions; 5-8 hours in total).
#   bash todo/01_finish_e4_live.sh          start or resume, then follow the log until it ends
# Started 5 Dec 2026 00:45.  Resumable: finished questions are skipped, so running this again never repeats work.
# When it prints "E4 queue done":  bash todo/pull_results.sh   then   bash todo/02_e4_tables.sh
source "$(dirname "$0")/laptop.sh"
connect || exit 1
if [ -n "$(echo "pgrep -f 'e4_live.sh' | head -1" | remote)" ]; then
  echo "E4 is already running on the laptop. Progress:"
  echo "grep -a '^########' logs/e4_live.log | tail -3; tail -1 logs/e4_live.log | cut -c1-160" | remote
  echo "It was started by a session that is not tmux; if that session ends, run this script again to resume."
  exit 0
fi
if echo "grep -q 'E4 queue done' logs/e4_live.log 2>/dev/null && echo yes" | remote | grep -q yes && [ "${FORCE:-0}" != 1 ]; then
  echo "E4 already finished (logs/e4_live.log says 'E4 queue done'). Next: bash todo/pull_results.sh && bash todo/02_e4_tables.sh"
  echo "(FORCE=1 bash todo/01_finish_e4_live.sh re-checks every chunk and runs whatever is missing.)"
  exit 0
fi
bash "$TODO_DIR/laptop.sh" sync || echo "(continuing with the code that is on the laptop)"
bash "$TODO_DIR/laptop.sh" run e4 "bash scripts/experiments/e4_live.sh"
bash "$TODO_DIR/laptop.sh" wait e4
