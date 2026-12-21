#!/bin/bash
# V13 direction-cost run supervisor (SIMULATION ONLY): line.ACTIVE_DIR arms (from both 30 s picks) for 1 h in parallel (5 envs each),
# then eval_dir.py (quick DEV check) -> REPORT_DIR.md
cd "$(dirname "$0")/../.." || exit 1
D=experiments/v13_line_20261209
ev() { echo "$(date '+%F %T') $*" >> $D/events.log; }
export PYTHONDONTWRITEBYTECODE=1
ev "dir supervisor start pid $$"
pids=()
for arm in v13_dir_s6258 v13_dir_sp5600; do
  .venv/bin/python $D/train_line.py --arm $arm --run $D/runs/$arm --hours 1.0 --steps 100000000 --n-envs 5 > $D/runs_$arm.log 2>&1 &
  pids+=($!); ev "$arm trainer pid $!"
done
for p in "${pids[@]}"; do wait $p; ev "trainer $p exited $?"; done
.venv/bin/python $D/eval_dir.py >> $D/eval_dir.log 2>&1 && ev "dir eval done" || ev "dir eval failed"
ev "dir supervisor exit"
