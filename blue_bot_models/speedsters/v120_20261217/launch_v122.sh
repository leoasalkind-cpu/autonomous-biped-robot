#!/bin/zsh
# V122: brand-new student copying teacher A7 (45 cm/s run with lift-off), 10 h (SIMULATION ONLY). caffeinate keeps the Mac awake.
cd "$(dirname "$0")"
export V120_EXPERT="$PWD/results/expert_v120_A7_run_45cms.json" V120_KNEE_HI_DEG=85 V120_J_SOFT_DEG=6.0 PYTHONDONTWRITEBYTECODE=1
nohup ../../.venv/bin/python train_v120.py --hours 10.0 --envs 6 --run v122 > logs/train_v122_stdout.log 2>&1 &
TP=$!
echo $TP > runs/train_v122.pid
nohup caffeinate -i -m -s -w $TP > /dev/null 2>&1 &
nohup ../../.venv/bin/python finish_v120.py --run v122 > logs/finish_v122.log 2>&1 &
echo $! > runs/finish_v122.pid
echo "trainer $TP finisher $(cat runs/finish_v122.pid)"
