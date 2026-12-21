#!/bin/zsh
# V13.2 "strait improved" queue (SIMULATION ONLY). Waits until the V23 pipeline has fully exited (no train23 / supervisor23 /
# finish_c_only process), so the two full training jobs never run at the same time; then trains V13.2 and runs selection + FINAL + report.
cd ~/BlueBot-turning-20261127/BlueBot_models_20261123
export PYTHONDONTWRITEBYTECODE=1
R=experiments/walk_v13_2/runs/v132_strait_improved
mkdir -p $R
echo "$(date '+%F %T') queued: waiting for V23 (train23 / supervisor23 / finish_c_only) to exit" >> $R/queue.log
while pgrep -f "walk_v23/v23/(train23|supervisor23)|finish_c_only" >/dev/null; do sleep 60; done
echo "$(date '+%F %T') V23 finished; starting V13.2 training" >> $R/queue.log
.venv/bin/python experiments/walk_v13_2/v132/train132.py --run $R --steps 8000000 --hours 3 --n-envs 9 --ckpt-every 500000 >> $R/train.log 2>&1
echo "$(date '+%F %T') training exited rc $?; selection + FINAL + report" >> $R/queue.log
.venv/bin/python experiments/walk_v13_2/v132/select132.py --run $R --workers 9 --dev-seeds 10 --final-seeds 40 >> $R/select.out 2>&1
echo "$(date '+%F %T') selection exited rc $?; report: experiments/walk_v13_2/results/REPORT_V13_2.md" >> $R/queue.log
