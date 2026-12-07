#!/bin/bash
# V06-B3 - three independent 0.070 m/s mastery experiments, run sequentially, then ONE consolidated selection + locked final + report.
# Run by the user; nothing starts automatically. 0.075 training is NOT started.
#   cd ~/Downloads/blue_bot_rl_mac && nohup caffeinate -i -m -s bash v06_stable_start/b3/run_v06b3.sh > runs_v2/v06b3_sequence_$(date +%Y%m%d_%H%M).log 2>&1 &
# Per experiment: dry run (no PPO update; a failure here = shared infrastructure problem -> the whole sequence stops) -> training until
# 0.070 mastery / plateau / confirmed or severe safety failure / authorized budget. An experiment that stops early keeps its
# checkpoints and reason and the next experiment still runs. Optional: EXPS="A B" to run a subset (the report covers what ran).
set -u
cd "$(dirname "$0")/../.." || exit 1
PY=.venv/bin/python
STAMP=$(date +%Y%m%d_%H%M%S)
EXPS=${EXPS:-"A B C"}
MAX_STEPS=${MAX_STEPS:-3000000}
echo "[V06B3] start $(date); experiments: $EXPS; max steps per experiment $MAX_STEPS"
if [ ! -f v06_stable_start/results/V06A_PASSED.json ]; then echo "[V06B3] no promoted startup model - nothing trained"; exit 1; fi
for E in $EXPS; do
  if [ -e "runs_v2/v06_B3_$E" ]; then echo "[V06B3] runs_v2/v06_B3_$E already exists - refusing to overwrite (use b3_train.py --continue-from for extensions)"; exit 1; fi
done
$PY v06_stable_start/b3/b3_preflight.py --out "runs_v2/v06b3_preflight_$STAMP" || { echo "[V06B3] PREFLIGHT FAILED - nothing trained"; exit 1; }
RUNS=""
for E in $EXPS; do
  echo "[V06B3] ===== experiment $E: dry run $(date)"
  $PY v06_stable_start/b3/b3_train.py --exp "$E" --run-dir "runs_v2/v06b3_dry_${E}_$STAMP" --dry-run > "runs_v2/v06b3_dry_${E}_$STAMP.log" 2>&1 \
    || { echo "[V06B3] dry run of $E FAILED (shared infrastructure) - stopping the sequence; see runs_v2/v06b3_dry_${E}_$STAMP.log"; break; }
  echo "[V06B3] ===== experiment $E: training $(date)"
  $PY v06_stable_start/b3/b3_train.py --exp "$E" --run-dir "runs_v2/v06_B3_$E" --max-steps "$MAX_STEPS" 2>&1 | tee "runs_v2/v06_B3_$E.log"
  echo "[V06B3] experiment $E exit ${PIPESTATUS[0]} $(date)"
  if [ -f "runs_v2/v06_B3_$E/DONE.json" ]; then echo "[V06B3] $E result: $(cat runs_v2/v06_B3_$E/DONE.json | tr -d '\n' | cut -c1-400)"; fi
  if [ -f "runs_v2/v06_B3_$E/b3_state.json" ]; then RUNS="$RUNS $E=runs_v2/v06_B3_$E"; fi
done
if [ -n "$RUNS" ]; then
  echo "[V06B3] ===== consolidated selection + locked final + report $(date)"
  $PY v06_stable_start/b3/b3_post.py --runs $RUNS --video 2>&1 | tee "runs_v2/v06b3_post_$STAMP.log"
else
  echo "[V06B3] no experiment produced a checkpoint - nothing to evaluate"
fi
echo "[V06B3] done $(date)"
