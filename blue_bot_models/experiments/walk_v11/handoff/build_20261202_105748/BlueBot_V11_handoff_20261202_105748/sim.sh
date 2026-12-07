#!/bin/bash
# 20 s simulation replay + side / front / top video of one or more V11 models (run ./setup_mac.sh once first).
#   ./sim.sh --list
#   ./sim.sh --model v9b_c1 --open
#   ./sim.sh --model v9b_c1 --compare v9b_parent v9b_c2 --grip low --seed 14600003 --open
cd "$(dirname "$0")" || exit 1
export PYTHONDONTWRITEBYTECODE=1
exec .venv/bin/python tools/bluebot_sim.py "$@"
