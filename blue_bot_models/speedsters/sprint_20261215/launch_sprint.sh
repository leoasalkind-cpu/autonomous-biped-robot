#!/bin/bash
# SPEEDSTERS SPRINT launcher (SIMULATION ONLY; never touches the Pi). Starts orchestrate_sprint.py under caffeinate (the Mac idle-sleeps).
#   sprint_20261215/launch_sprint.sh [stop-at HH:MM] [train hours]
set -u
HERE="$(cd "$(dirname "$0")/.." && pwd)"
R="$HERE/sprint_20261215"
AT="${1:-17:38}"
H="${2:-2}"
if [ -f "$R/sprint_state.json" ]; then echo "$R already started - nothing done"; exit 1; fi
cd "$HERE" || exit 1
PYTHONDONTWRITEBYTECODE=1 nohup ../.venv/bin/python orchestrate_sprint.py --stop-at "$AT" --train-h "$H" >> "$R/orchestrator_stdout.log" 2>&1 &
OP=$!
echo "$OP" > "$R/orchestrator.pid"
nohup caffeinate -i -m -s -w "$OP" > /dev/null 2>&1 &
echo "$(date '+%F %T') sprint controller pid $OP, caffeinate pid $!"
