#!/bin/bash
# V13 footprint-line run supervisor (SIMULATION ONLY): line.ACTIVE_FOOT arms from the tilt-fix walker for 1 h in parallel (5 envs each),
# then eval_foot.py (quick DEV check, 3 robot types) -> REPORT_FOOT.md
cd "$(dirname "$0")/../.." || exit 1
D=experiments/v13_line_20261209
ev() { echo "$(date '+%F %T') $*" >> $D/events.log; }
export PYTHONDONTWRITEBYTECODE=1
ev "foot supervisor start pid $$"
pids=()
for arm in v13_foot_rand v13_foot_rweak; do
  .venv/bin/python $D/train_line.py --arm $arm --run $D/runs/$arm --hours 1.0 --steps 100000000 --n-envs 5 > $D/runs_$arm.log 2>&1 &
  pids+=($!); ev "$arm trainer pid $!"
done
for p in "${pids[@]}"; do wait $p; ev "trainer $p exited $?"; done
.venv/bin/python $D/eval_foot.py >> $D/eval_foot.log 2>&1 && ev "foot eval done" || ev "foot eval failed"
ev "foot supervisor exit"
