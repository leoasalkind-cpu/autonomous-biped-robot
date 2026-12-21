#!/bin/zsh
# waits for the first (broken) V22 trainer to reach its deadline, then starts the fixed V22 rerun (same supervisor, new run dir, 8 h)
cd ~/BlueBot-turning-20261127/BlueBot_models_20261123
while kill -0 82035 2>/dev/null; do sleep 20; done
R=experiments/walk_v22/runs/v22_20261208
mkdir -p $R
echo "$(date '+%F %T') launching fixed V22 rerun" >> $R/supervisor.log
PYTHONDONTWRITEBYTECODE=1 exec caffeinate -i -m -s .venv/bin/python experiments/walk_v22/v22/supervisor22.py --run $R --hours 8 >> $R/supervisor.log 2>&1
