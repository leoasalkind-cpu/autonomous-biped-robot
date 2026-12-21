#!/bin/zsh
# 12-17 ~22:48 STAGE 1 (user, going to sleep): two children of V124c 16000k, 10 h each, 5 envs each (sim only).
#   v125_stable: same everything (self pace, top 0.53, curriculum off) + fall cost 30 + landing-impact cost (>2.4 bw) + weak right hip 65 %
#   v125_run60 : top speed 0.60 (self pace = it accelerates naturally), pull to top 0.15, flight reward 0.15, fall 10, impact 0.5
cd "$(dirname "$0")"
export PYTHONDONTWRITEBYTECODE=1
INIT=../v124_20261217/runs/v124c/checkpoints/v124c_16000k
nohup ../../.venv/bin/python train_v125.py --resume --init $INIT --run v125_stable --hours 10 --envs 5 --v-top-cap 0.53 > logs/train_v125_stable_stdout.log 2>&1 &
echo $! > runs/train_v125_stable.pid
nohup ../../.venv/bin/python train_v125.py --resume --init $INIT --run v125_run60 --hours 10 --envs 5 --v-top-set 0.60 --v-top-cap 0.60 > logs/train_v125_run60_stdout.log 2>&1 &
echo $! > runs/train_v125_run60.pid
nohup caffeinate -i -m -s -t 68400 > /dev/null 2>&1 &
echo $! > runs/caffeinate.pid
echo "$(date '+%Y-%m-%d %H:%M:%S') launched v125_stable $(cat runs/train_v125_stable.pid), v125_run60 $(cat runs/train_v125_run60.pid), caffeinate $(cat runs/caffeinate.pid) (19 h)" | tee -a logs/launch.log
