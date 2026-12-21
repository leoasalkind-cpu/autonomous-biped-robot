#!/bin/bash
# SPEEDSTERS V111-V113 launcher (SIMULATION ONLY; never touches the Pi). Starts orchestrate_v111.py under caffeinate (the Mac idle-sleeps).
#   v111_20261216/launch_v111.sh [hours]
set -u
HERE="$(cd "$(dirname "$0")/.." && pwd)"
R="$HERE/v111_20261216"
H="${1:-10}"
if [ -f "$R/orchestrator_state.json" ]; then echo "$R already started - nothing done"; exit 1; fi
cd "$HERE" || exit 1
PYTHONDONTWRITEBYTECODE=1 nohup ../.venv/bin/python orchestrate_v111.py --hours "$H" >> "$R/orchestrator_stdout.log" 2>&1 &
OP=$!
echo "$OP" > "$R/orchestrator.pid"
nohup caffeinate -i -m -s -w "$OP" > /dev/null 2>&1 &
echo "$(date '+%F %T') v111 controller pid $OP, caffeinate pid $!"
