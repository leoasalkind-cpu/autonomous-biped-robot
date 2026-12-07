#!/bin/bash
# BlueBot Walk V14 overnight launcher / resumer (SIMULATION ONLY). Safe to run twice: the supervisor exits if one is already alive.
#   cd ~/BlueBot-turning-20261127/BlueBot_models_20261123 && bash experiments/walk_v14/run_v14.sh v14_20261204
cd "$(dirname "$0")/../.." || exit 1
RUN=${1:-v14_20261204}
mkdir -p experiments/walk_v14/runs
PYTHONDONTWRITEBYTECODE=1 nohup caffeinate -i -m -s .venv/bin/python experiments/walk_v14/v14/supervisor14.py --run "$RUN" --snapshot-at "${2:-2026-12-04 08:00}" \
  >> "experiments/walk_v14/runs/$RUN.supervisor.log" 2>&1 < /dev/null &
echo "V14 supervisor started (launcher pid $!); log experiments/walk_v14/runs/$RUN.supervisor.log"
