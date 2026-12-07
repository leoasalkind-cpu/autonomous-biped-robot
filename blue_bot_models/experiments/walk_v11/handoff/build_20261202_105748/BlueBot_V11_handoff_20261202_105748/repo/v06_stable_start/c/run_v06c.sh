#!/bin/bash
# V06-C overnight progressive acceleration (run by the user; nothing starts automatically):
#   preflight (no training) -> ONE training run 0.070 -> 0.075 -> 0.080 -> 0.085 -> 0.090 m/s (mastery-gated; stops at plateau / safety stop /
#   TRAIN_HOURS wall clock / MAX_STEPS) -> per-stage selection + ONE locked final on every mastered speed -> report, registry, videos.
#   cd ~/Downloads/blue_bot_rl_mac && nohup caffeinate -i -m -s bash v06_stable_start/c/run_v06c.sh > runs_v2/v06c_sequence_$(date +%Y%m%d_%H%M).log 2>&1 &
# Budgets (environment variables): TRAIN_HOURS (default 6.5 h of training; the evaluation adds ~0.5-1.5 h), MAX_STEPS (default 6000000), FINAL_N (24).
set -u
cd "$(dirname "$0")/../.." || exit 1
PY=.venv/bin/python
RUN=runs_v2/v06_C_accel
STAMP=$(date +%Y%m%d_%H%M%S)
TRAIN_HOURS=${TRAIN_HOURS:-6.5}
MAX_STEPS=${MAX_STEPS:-6000000}
FINAL_N=${FINAL_N:-24}
echo "[V06C] start $(date); training budget ${TRAIN_HOURS} h / ${MAX_STEPS} steps"
if [ -e "$RUN" ]; then echo "[V06C] $RUN already exists - refusing to overwrite"; exit 1; fi
$PY v06_stable_start/c/c_preflight.py --out "runs_v2/v06c_preflight_$STAMP" || { echo "[V06C] PREFLIGHT FAILED - nothing trained"; exit 1; }
echo "[V06C] training $(date)"
$PY v06_stable_start/c/c_train.py --run-dir "$RUN" --hours "$TRAIN_HOURS" --max-steps "$MAX_STEPS" 2>&1 | tee runs_v2/v06_C_accel.log
echo "[V06C] training exit ${PIPESTATUS[0]} $(date)"
if [ -f "$RUN/c_state.json" ]; then
  $PY v06_stable_start/c/c_post.py "$RUN" --final-n "$FINAL_N" --video 2>&1 | tee "runs_v2/v06c_post_$STAMP.log"
else
  echo "[V06C] no training state - evaluation skipped"
fi
echo "[V06C] done $(date)"
