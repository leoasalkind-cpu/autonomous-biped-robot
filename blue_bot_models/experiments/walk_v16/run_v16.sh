#!/bin/bash
# BlueBot Walk V16 launcher / resumer (SIMULATION ONLY). Safe to run twice: the supervisor exits if one is already alive.
# It WAITS for the V15 Stop_and_Stand batch to finish successfully (training, evaluations and gallery), then trains V16.
#   cd ~/BlueBot-turning-20261127/BlueBot_models_20261123 && bash experiments/walk_v16/run_v16.sh v16_20261204
cd "$(dirname "$0")/../.." || exit 1
RUN=${1:-v16_20261204}
mkdir -p experiments/walk_v16/runs
PYTHONDONTWRITEBYTECODE=1 nohup caffeinate -i -m -s .venv/bin/python experiments/walk_v16/v16/supervisor16.py --run "$RUN" \
  >> "experiments/walk_v16/runs/$RUN.supervisor.log" 2>&1 < /dev/null &
echo "V16 supervisor started (launcher pid $!); log experiments/walk_v16/runs/$RUN.supervisor.log"
