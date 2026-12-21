#!/bin/bash
# SPEEDSTERS NIGHT 2 queue (SIMULATION ONLY). Waits for the round-2 controller (PID given) to exit and its all.done marker,
# then starts orchestrate_night2.py under caffeinate (the Mac idle-sleeps after 1 min). Never touches the Pi.
#   queue_night2.sh <round-2 controller pid> [hours]
set -u
HERE="$(cd "$(dirname "$0")" && pwd)"
PID="$1"; HOURS="${2:-10}"
R2="$HERE/v81_v101/results/all.done"
N2="$HERE/night2_20261214"
echo "$(date '+%F %T') queue: waiting for pid $PID and $R2"
while ps -p "$PID" > /dev/null 2>&1 || [ ! -f "$R2" ]; do
  if ! ps -p "$PID" > /dev/null 2>&1 && [ ! -f "$R2" ]; then
    echo "$(date '+%F %T') queue: pid $PID gone without all.done - starting anyway"; break
  fi
  sleep 20
done
if [ -f "$N2/orchestrator_state.json" ]; then echo "$(date '+%F %T') queue: $N2 already started - nothing done"; exit 1; fi
mkdir -p "$N2"
cd "$HERE" || exit 1
echo "$(date '+%F %T') queue: starting orchestrate_night2.py --hours $HOURS"
PYTHONDONTWRITEBYTECODE=1 nohup ../.venv/bin/python orchestrate_night2.py --hours "$HOURS" >> "$N2/orchestrator_stdout.log" 2>&1 &
OP=$!
echo "$OP" > "$N2/orchestrator.pid"
caffeinate -i -m -s -w "$OP" &
echo "$(date '+%F %T') queue: controller pid $OP, caffeinate pid $!"
