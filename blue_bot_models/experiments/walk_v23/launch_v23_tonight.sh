#!/bin/zsh
# V23 overnight launcher: waits until 22:00 (2026-12-08) AND the V22 rerun supervisor has finished (its final checkpoint is arm A's parent),
# then runs the V23 supervisor (9 h training, then selection / FINAL / clips / report). Mac kept awake by caffeinate.
cd ~/BlueBot-turning-20261127/BlueBot_models_20261123
R=experiments/walk_v23/runs/v23_20261208
mkdir -p $R
START=$(date -j -f "%Y-%m-%d %H:%M" "2026-12-08 22:00" +%s)
echo "$(date '+%F %T') launcher waiting for 22:00 and the V22 rerun (pid 24735)" >> $R/supervisor.log
while [ $(date +%s) -lt $START ] || kill -0 24735 2>/dev/null; do sleep 60; done
echo "$(date '+%F %T') launching V23" >> $R/supervisor.log
PYTHONDONTWRITEBYTECODE=1 exec caffeinate -i -m -s .venv/bin/python experiments/walk_v23/v23/supervisor23.py --run $R --hours 9 >> $R/supervisor.log 2>&1
