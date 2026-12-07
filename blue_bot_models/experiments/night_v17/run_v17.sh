#!/bin/bash
# Night V17 launcher / resumer (SIMULATION ONLY). Safe to run twice: the supervisor exits if one is already alive.
#   cd ~/BlueBot-turning-20261127/BlueBot_models_20261123 && bash experiments/night_v17/run_v17.sh v17_20261205 06:30
cd "$(dirname "$0")/../.." || exit 1
RUN=${1:-v17_20261205}
DL=${2:-06:30}
mkdir -p experiments/night_v17/runs
PYTHONDONTWRITEBYTECODE=1 nohup caffeinate -i -m -s .venv/bin/python experiments/night_v17/n17/supervisor17.py --run "$RUN" --deadline "$DL" \
  >> "experiments/night_v17/runs/$RUN.supervisor.log" 2>&1 < /dev/null &
echo "V17 supervisor started (launcher pid $!); log experiments/night_v17/runs/$RUN.supervisor.log"
