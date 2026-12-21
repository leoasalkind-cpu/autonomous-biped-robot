#!/bin/bash
# SPEEDSTERS EXACT ANGLE launcher (SIMULATION ONLY; never touches the Pi). Starts orchestrate_angle.py under caffeinate (the Mac idle-sleeps).
#   angle_20261215/launch_angle.sh [hours]
set -u
HERE="$(cd "$(dirname "$0")/.." && pwd)"
R="$HERE/angle_20261215"
HOURS="${1:-8}"
if [ -f "$R/orchestrator_state.json" ]; then echo "$R already started - nothing done"; exit 1; fi
cd "$HERE" || exit 1
PYTHONDONTWRITEBYTECODE=1 nohup ../.venv/bin/python orchestrate_angle.py --hours "$HOURS" >> "$R/orchestrator_stdout.log" 2>&1 &
OP=$!
echo "$OP" > "$R/orchestrator.pid"
nohup caffeinate -i -m -s -w "$OP" > /dev/null 2>&1 &
echo "$(date '+%F %T') controller pid $OP, caffeinate pid $!"
