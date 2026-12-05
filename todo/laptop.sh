#!/usr/bin/env bash
# Everything that talks to the Windows laptop (RTX 3070, WSL2 Ubuntu-24.04, project at /root/IR_Project).
# Run from the Mac, from anywhere:   bash todo/laptop.sh <command>
#
#   connect            open the keep-alive connection if it is not open yet (safe to call again and again)
#   status             what is running on the laptop, GPU memory, last lines of the job logs
#   sync               bring the laptop's code to the pushed state of the branch the Mac is on (refuses while a job runs)
#   run <name> <cmd>   start <cmd> in the project folder inside a detached tmux session; log: logs/job_<name>.log
#   wait <name>        follow that log until the job ends (Ctrl-C stops following, not the job)
#   log <name> [n]     last n lines of the job log (default 30)
#   exec <cmd>         run a short command in the project folder and print its output
#   stop <name>        kill the job and the agent server
#   disconnect         close the keep-alive connection (the laptop's Linux side then shuts down: only when nothing runs)
#
# Why "connect": the laptop's Linux side (WSL) shuts down a few seconds after the last connection closes, and that
# kills every job in it.  `connect` keeps one connection open in the background (under caffeinate, so the Mac does not
# idle-sleep).  If the Mac sleeps, loses the network or reboots, the job dies; start the same to-do script again and it
# resumes (rollouts resume per question).  Other scripts can `source todo/laptop.sh` to get the functions.
set -uo pipefail
TODO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO="$(dirname "$TODO_DIR")"
LAPTOP_HOST="${LAPTOP_HOST:-srishti@10.0.0.253}"       # at home: this address; away: same address through Tailscale (~/.ssh/config)
LAPTOP_KEY="${LAPTOP_KEY:-$HOME/.ssh/fta_winlaptop}"
DISTRO="${DISTRO:-Ubuntu-24.04}"
RDIR="${RDIR:-/root/IR_Project}"
MACHINE="${ER_MACHINE:-tanush-laptop-rtx3070-wsl2}"
PIDFILE="$TODO_DIR/.keepalive.pid"
SSH_OPTS=(-i "$LAPTOP_KEY" -o IdentitiesOnly=yes -o BatchMode=yes -o ConnectTimeout=10 -o ServerAliveInterval=30 -o ServerAliveCountMax=20)
export LAPTOP_SSH="ssh ${SSH_OPTS[*]} $LAPTOP_HOST"     # used by scripts/pull_laptop_results.sh
BUSY_RE='e4_live.sh|rq4_policy_shift.sh|queue_runner|xr_job_|run_chunk.sh|er rollout|adapter.train|adapter.finetune|history.replay|query_attention|head_scores|teacher_forced|vllm serve'

remote() {              # remote <<'EOS' ... EOS : run a bash script (stdin) in the project folder on the laptop
  { echo "cd $RDIR || exit 1; export PATH=\"\$HOME/.local/bin:\$PATH\" HF_HUB_OFFLINE=\${HF_HUB_OFFLINE:-1} ER_MACHINE=$MACHINE"; cat; } |
    ssh "${SSH_OPTS[@]}" "$LAPTOP_HOST" "wsl -d $DISTRO -u root -- bash -s" 2>&1 | tr -d '\0' | grep -v 'Failed to start the systemd user session'
}

keepalive_running() { [ -f "$PIDFILE" ] && kill -0 "$(cat "$PIDFILE")" 2>/dev/null; }

connect() {
  if ! keepalive_running; then
    local wrap=""; command -v caffeinate >/dev/null 2>&1 && wrap="caffeinate -is"
    nohup $wrap ssh "${SSH_OPTS[@]}" "$LAPTOP_HOST" "wsl -d $DISTRO -u root -- sleep infinity" >/dev/null 2>&1 &
    echo $! > "$PIDFILE"
    sleep 4
  fi
  if [ "$(echo 'echo ok' | remote | tail -1)" = "ok" ]; then
    echo "[laptop] connected ($LAPTOP_HOST, keep-alive pid $(cat "$PIDFILE"))"
  else
    rm -f "$PIDFILE"
    echo "[laptop] CANNOT CONNECT. Check: laptop on, awake and online; Tailscale connected on both machines when away"
    echo "         from the home wifi; then run:  $LAPTOP_SSH 'wsl -l -v'   (see todo/README.md, Troubleshooting)"
    return 1
  fi
}

busy() { echo "pgrep -fa '$BUSY_RE' | grep -v pgrep | cut -c1-110" | remote; }

cmd="${1:-}"; [ "${BASH_SOURCE[0]}" = "$0" ] || cmd="__sourced__"
case "$cmd" in
  __sourced__) ;;
  connect) connect ;;
  disconnect) keepalive_running && kill "$(cat "$PIDFILE")"; rm -f "$PIDFILE"; echo "[laptop] keep-alive closed" ;;
  status)
    connect || exit 1
    remote <<'EOS'
echo "--- tmux sessions"; tmux ls 2>/dev/null || echo "(none)"
echo "--- running"; pgrep -fa 'e4_live.sh|rq4_policy_shift.sh|run_chunk.sh|er rollout|adapter.train|query_attention|vllm serve' | grep -v pgrep | cut -c1-110 || true
echo "--- GPU"; nvidia-smi --query-gpu=name,memory.used,memory.total --format=csv,noheader
echo "--- code"; git log --oneline -1 | cut -c1-70; git status --short | grep -v '^??' | head -5
echo "--- last log lines"; for f in logs/job_*.log logs/e4_live.log; do [ -f "$f" ] && { echo "[$f]"; tail -2 "$f" | cut -c1-160; }; done
EOS
    ;;
  sync)
    connect || exit 1
    BR="$(cd "$REPO" && git rev-parse --abbrev-ref HEAD)"      # the laptop follows the branch the Mac is on
    if [ -n "$(cd "$REPO" && git status --porcelain -- src scripts configs pyproject.toml extended_research/jobs)" ] || \
       [ "$(cd "$REPO" && git rev-parse HEAD)" != "$(cd "$REPO" && git fetch -q origin && git rev-parse "origin/$BR" 2>/dev/null)" ]; then
      echo "[laptop] the Mac has code that is not on origin/$BR. Commit and push first:"
      echo "           cd $REPO && git add -A src scripts todo docs extended_research && git commit -m 'update' && git push origin $BR"
      exit 1
    fi
    if [ -n "$(busy)" ]; then echo "[laptop] a job is running on the laptop; not touching its code. (bash todo/laptop.sh status)"; exit 1; fi
    remote <<EOS
export HF_HUB_OFFLINE=0
git fetch -q origin "$BR" && git checkout -q -f -B "$BR" "origin/$BR" && echo "[laptop] code now at $BR: \$(git log --oneline -1 | cut -c1-70)"
EOS
    ;;
  run)
    name="${2:?usage: laptop.sh run <name> <command>}"; shift 2; job="$*"
    connect || exit 1
    remote <<EOS
mkdir -p logs
if tmux has-session -t "$name" 2>/dev/null; then echo "[laptop] job '$name' is already running (bash todo/laptop.sh wait $name)"; exit 0; fi
cat > /tmp/job_$name.sh <<'JOB'
cd $RDIR; export PATH="\$HOME/.local/bin:\$PATH" HF_HUB_OFFLINE=\${HF_HUB_OFFLINE:-1} ER_MACHINE=$MACHINE
echo "=== job $name started \$(date)" >> logs/job_$name.log
{ $job ; } 2>&1 | tee -a logs/job_$name.log
echo "=== job $name finished \$(date)" >> logs/job_$name.log
JOB
tmux new-session -d -s "$name" "bash /tmp/job_$name.sh"
echo "[laptop] started job '$name' (log on the laptop: $RDIR/logs/job_$name.log)"
EOS
    ;;
  wait)
    name="${2:?usage: laptop.sh wait <name>}"; connect || exit 1
    remote <<EOS
tail -n 5 -F logs/job_$name.log 2>/dev/null &
T=\$!
while tmux has-session -t "$name" 2>/dev/null; do sleep 20; done
sleep 2; kill \$T 2>/dev/null; echo "[laptop] job '$name' is not running (finished or stopped)"
EOS
    ;;
  log) name="${2:?usage: laptop.sh log <name> [n]}"; connect || exit 1; echo "tail -n ${3:-30} logs/job_$name.log | cut -c1-220" | remote ;;
  exec) shift; connect || exit 1; echo "$*" | remote ;;
  stop) name="${2:?usage: laptop.sh stop <name>}"; connect || exit 1; echo "tmux kill-session -t '$name' 2>/dev/null; pkill -f 'vllm serve' 2>/dev/null; echo stopped" | remote ;;
  *) sed -n '2,14p' "${BASH_SOURCE[0]}" ;;
esac
