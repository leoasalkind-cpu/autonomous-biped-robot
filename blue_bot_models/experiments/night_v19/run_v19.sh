#!/bin/bash
# Night V19 presentation campaign launcher / resumer (SIMULATION ONLY). Safe to run twice: the supervisor exits if one is already alive.
#   cd ~/BlueBot-turning-20261127/BlueBot_models_20261123 && bash experiments/night_v19/run_v19.sh
cd "$(dirname "$0")/../.." || exit 1
RUN=${1:-n19_20261206}
mkdir -p experiments/night_v19/runs/$RUN
PYTHONDONTWRITEBYTECODE=1 nohup caffeinate -i -m -s .venv/bin/python experiments/night_v19/n19/supervisor19.py --run "$RUN" \
  >> "experiments/night_v19/runs/$RUN/supervisor.out" 2>&1 < /dev/null &
echo "V19 supervisor launcher pid $!; log experiments/night_v19/runs/$RUN/supervisor.log"
