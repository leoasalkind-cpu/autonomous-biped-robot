#!/bin/zsh
# V124: V122 52000k -> walk / fast walk / run from standing + balance + real-servo timing, 8 h alone (SIMULATION ONLY). caffeinate keeps the Mac awake.
cd "$(dirname "$0")"
export PYTHONDONTWRITEBYTECODE=1
nohup ../../.venv/bin/python train_v124.py --hours 8.0 --envs 9 --run v124 > logs/train_v124_stdout.log 2>&1 &
TP=$!
echo $TP > runs/train_v124.pid
nohup caffeinate -i -m -s -w $TP > /dev/null 2>&1 &
echo "trainer $TP"
