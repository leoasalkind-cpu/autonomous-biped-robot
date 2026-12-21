#!/bin/bash
# SPEEDSTERS REAL -> SIM IMITATION launcher (SIMULATION ONLY; never touches the Pi). Runs orchestrate_imit.py under caffeinate until the
# given end time (default 21:52 today = 15 min after the exact-angle run, so the final evaluations / preparations do not overlap).
#   imit_20261215/launch_imit.sh [HH:MM]
set -u
HERE="$(cd "$(dirname "$0")/.." && pwd)"
R="$HERE/imit_20261215"
END="${1:-21:52}"
if [ -f "$R/orchestrator_state.json" ]; then echo "$R already started - nothing done"; exit 1; fi
HOURS=$(../.venv/bin/python -I -c "import time,datetime as d; n=d.datetime.now(); h,m=map(int,'$END'.split(':')); e=n.replace(hour=h,minute=m,second=0,microsecond=0); print(round((e-n).total_seconds()/3600,4))" 2>/dev/null || "$HERE/../.venv/bin/python" -I -c "import datetime as d; n=d.datetime.now(); h,m=map(int,'$END'.split(':')); e=n.replace(hour=h,minute=m,second=0,microsecond=0); print(round((e-n).total_seconds()/3600,4))")
cd "$HERE" || exit 1
PYTHONDONTWRITEBYTECODE=1 nohup ../.venv/bin/python orchestrate_imit.py --hours "$HOURS" >> "$R/orchestrator_stdout.log" 2>&1 &
OP=$!
echo "$OP" > "$R/orchestrator.pid"
nohup caffeinate -i -m -s -w "$OP" > /dev/null 2>&1 &
echo "$(date '+%F %T') controller pid $OP ($HOURS h), caffeinate pid $!"
