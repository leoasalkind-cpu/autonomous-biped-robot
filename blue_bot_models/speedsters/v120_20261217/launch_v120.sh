#!/bin/zsh
# V120 run imitation, overnight, alone (SIMULATION ONLY). caffeinate keeps the Mac awake while the trainer runs.
cd "$(dirname "$0")"
PYTHONDONTWRITEBYTECODE=1 nohup ../../.venv/bin/python train_v120.py --hours 8.0 --envs 9 --run v120 > logs/train_v120_stdout.log 2>&1 &
TP=$!
echo $TP > runs/train_v120.pid
nohup caffeinate -i -m -s -w $TP > /dev/null 2>&1 &
echo "trainer $TP"
