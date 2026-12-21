#!/bin/bash
# SPEEDSTERS GAIT25 launcher (SIMULATION ONLY; never touches the Pi). Starts orchestrate_gait25.py under caffeinate (the Mac idle-sleeps).
#   gait25_20261216/launch_gait25.sh [hours]
set -u
HERE="$(cd "$(dirname "$0")/.." && pwd)"
R="$HERE/gait25_20261216"
H="${1:-9}"
if [ -f "$R/orchestrator_state.json" ]; then echo "$R already started - nothing done"; exit 1; fi
cd "$HERE" || exit 1
PYTHONDONTWRITEBYTECODE=1 nohup ../.venv/bin/python orchestrate_gait25.py --hours "$H" >> "$R/orchestrator_stdout.log" 2>&1 &
OP=$!
echo "$OP" > "$R/orchestrator.pid"
nohup caffeinate -i -m -s -w "$OP" > /dev/null 2>&1 &
echo "$(date '+%F %T') gait25 controller pid $OP, caffeinate pid $!"
