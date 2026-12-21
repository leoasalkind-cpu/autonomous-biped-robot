#!/bin/zsh
# 16:45 3-hour review #1: when V124b has written its 24000k checkpoint, stop it (verified PID) and continue as V124c from that checkpoint
# with the SELF-PACED speed plan (user 16:36: "the speed should increase naturally so the robot gets the best natural transition from
# walking to jogging to running"): pace 'self' (speed_gov.py: Pi-available leg-speed estimate + 0.06 m/s lead), 25 % timed-ramp
# episodes as a fallback, k_speed_top 0.08 (pull toward the top speed). Everything else as V124b. Until 20:32.
cd "$(dirname "$0")"
export PYTHONDONTWRITEBYTECODE=1
OLD=48324
until [ -f runs/v124b/checkpoints/v124b_24000k_state.json ]; do sleep 15; done
sleep 15
if ps -p $OLD -o command= | grep -q "train_v124.py --resume --init runs/v124/checkpoints/v124_12000k --run v124b"; then
  kill -TERM $OLD
  for i in $(seq 1 60); do ps -p $OLD >/dev/null || break; sleep 2; done
fi
HRS=$(../../.venv/bin/python -c "import time,datetime as D; end=D.datetime(2026,12,17,20,32).timestamp(); print(round((end-time.time())/3600,3))")
nohup ../../.venv/bin/python train_v124.py --resume --init runs/v124b/checkpoints/v124b_24000k --run v124c --hours $HRS --envs 9 > logs/train_v124c_stdout.log 2>&1 &
TP=$!
echo $TP > runs/train_v124c.pid
nohup caffeinate -i -m -s -w $TP > /dev/null 2>&1 &
echo "$(date '+%H:%M:%S') v124b stopped after 24000k; v124c trainer $TP for $HRS h (self pace)" | tee -a logs/restart_v124c.log
