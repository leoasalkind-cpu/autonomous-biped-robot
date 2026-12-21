#!/bin/bash
# V13 line campaign supervisor (SIMULATION ONLY): 30 s walks, slope arms + forward-pitch cost (line.ACTIVE) for 2 h in parallel (5 envs each), then eval_line.py (one retry) -> REPORT_LINE.md
cd "$(dirname "$0")/../.." || exit 1
D=experiments/v13_line_20261209
ev() { echo "$(date '+%F %T') $*" >> $D/events.log; }
export PYTHONDONTWRITEBYTECODE=1
ev "supervisor start pid $$"
pids=()
for arm in v13_line30p_slope v13_line30p_slope_pos; do
  .venv/bin/python $D/train_line.py --arm $arm --run $D/runs/$arm --hours 2.0 --steps 100000000 --n-envs 5 > $D/runs_$arm.log 2>&1 &
  pids+=($!); ev "$arm trainer pid $!"
done
for p in "${pids[@]}"; do wait $p; ev "trainer $p exited $?"; done
for i in 1 2; do
  if [ -f $D/eval_line.py ]; then
    ev "eval attempt $i start"; .venv/bin/python $D/eval_line.py >> $D/eval.log 2>&1 && { ev "eval done"; break; }; ev "eval attempt $i failed"
  else ev "eval_line.py missing"; break; fi
done
ev "supervisor exit"
