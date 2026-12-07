#!/bin/bash
# Stop and Stand V15 launcher / resumer (SIMULATION ONLY). Safe to run twice: the supervisor exits if one is already alive.
# It WAITS for both V14 lanes to finish (and their selected checkpoints to be written and loadable), then trains the five V15 runs.
#   cd ~/BlueBot-turning-20261127/BlueBot_models_20261123 && bash experiments/stop_and_stand_v15/run_s15.sh s15_20261204
cd "$(dirname "$0")/../.." || exit 1
RUN=${1:-s15_20261204}
mkdir -p experiments/stop_and_stand_v15/runs
PYTHONDONTWRITEBYTECODE=1 nohup caffeinate -i -m -s .venv/bin/python experiments/stop_and_stand_v15/s15/supervisor15.py --run "$RUN" --status-at "${2:-2026-12-04 08:00}" \
  >> "experiments/stop_and_stand_v15/runs/$RUN.supervisor.log" 2>&1 < /dev/null &
echo "V15 supervisor started (launcher pid $!); log experiments/stop_and_stand_v15/runs/$RUN.supervisor.log"
