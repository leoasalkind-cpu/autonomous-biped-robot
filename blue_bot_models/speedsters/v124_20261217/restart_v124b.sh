#!/bin/zsh
# 13:58: when V124 has written its 12000k checkpoint, stop it (verified PID) and continue as V124b from that checkpoint with the
# straightness terms (user: "make sure the diagonal walk away from the green line is fixed") + the wider speed terms, until 20:32.
cd "$(dirname "$0")"
export PYTHONDONTWRITEBYTECODE=1
OLD=46471
until [ -f runs/v124/checkpoints/v124_12000k_state.json ]; do sleep 20; done
sleep 15
if ps -p $OLD -o command= | grep -q "train_v124.py --hours 8.0 --envs 9 --run v124"; then
  kill -TERM $OLD
  for i in $(seq 1 60); do ps -p $OLD >/dev/null || break; sleep 2; done
fi
HRS=$(../../.venv/bin/python -c "import time,datetime as D; end=D.datetime(2026,12,17,20,32).timestamp(); print(round((end-time.time())/3600,3))")
nohup ../../.venv/bin/python train_v124.py --resume --init runs/v124/checkpoints/v124_12000k --run v124b --hours $HRS --envs 9 > logs/train_v124b_stdout.log 2>&1 &
TP=$!
echo $TP > runs/train_v124b.pid
nohup caffeinate -i -m -s -w $TP > /dev/null 2>&1 &
echo "$(date '+%H:%M:%S') v124 stopped after 12000k; v124b trainer $TP for $HRS h" | tee -a logs/restart_v124b.log
