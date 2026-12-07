#!/bin/bash
# BlueBot Walk V13 overnight batch launcher / resumer (SIMULATION ONLY). Safe to run twice: the supervisor exits if one is already alive.
#   cd ~/BlueBot-turning-20261127/BlueBot_models_20261123 && bash experiments/walk_v13/run_v13.sh v13_20261203
cd "$(dirname "$0")/../.." || exit 1
RUN=${1:-v13_20261203}
mkdir -p experiments/walk_v13/runs
PYTHONDONTWRITEBYTECODE=1 nohup caffeinate -i -m -s .venv/bin/python experiments/walk_v13/v13/supervisor13.py --run "$RUN" --deadline "${2:-2026-12-03 12:45}" \
  >> "experiments/walk_v13/runs/$RUN.supervisor.log" 2>&1 &
echo "V13 supervisor started (launcher pid $!); log experiments/walk_v13/runs/$RUN.supervisor.log"
