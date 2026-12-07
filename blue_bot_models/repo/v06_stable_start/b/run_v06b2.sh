#!/bin/bash
# V06-B2 Progressive Speed - full sequence (run by the user; nothing starts automatically):
#   preflight (no training) -> cruising-residual pilot (600k steps max; stages 0.065 -> 0.070 -> 0.075 gated on measured safety and speed)
#   -> selection (V06B2_SELECT, last safe stage) + FRESH locked final (V06B2_FINAL) at matched commands + gate + report + registry -> videos.
# Optional 0.080 stage (only after 0.070 and 0.075 pass):  ALLOW_080=1 bash v06_stable_start/b/run_v06b2.sh
# Launch from the repository root, kept awake and surviving a closed terminal:
#   cd ~/Downloads/blue_bot_rl_mac && nohup caffeinate -i -m -s bash v06_stable_start/b/run_v06b2.sh > runs_v2/v06b2_sequence_$(date +%Y%m%d_%H%M).log 2>&1 &
set -u
cd "$(dirname "$0")/../.." || exit 1
PY=.venv/bin/python
RUN=runs_v2/v06_B2_speed
STAMP=$(date +%Y%m%d_%H%M%S)
echo "[V06B2] start $(date)"
if [ ! -f v06_stable_start/results/V06A_PASSED.json ]; then echo "[V06B2] no startup model has passed - V06-B stays locked; nothing trained"; exit 1; fi
if [ -e "$RUN" ]; then echo "[V06B2] $RUN already exists - refusing to overwrite"; exit 1; fi
EXTRA=""; if [ "${ALLOW_080:-0}" = "1" ]; then EXTRA="--allow-080"; fi
$PY v06_stable_start/b/b_preflight.py --out "runs_v2/v06b2_preflight_$STAMP" || { echo "[V06B2] PREFLIGHT FAILED - nothing trained"; exit 1; }
echo "[V06B2] training $(date)"
$PY v06_stable_start/b/b_train.py --run-dir "$RUN" --timesteps 600000 $EXTRA 2>&1 | tee runs_v2/v06_B2_speed.log
echo "[V06B2] train exit ${PIPESTATUS[0]} $(date)"
if [ -f "$RUN/DONE.json" ] && [ -f "$RUN/v06b_state.json" ]; then
  $PY v06_stable_start/b/b_post.py "$RUN" --video 2>&1 | tee "runs_v2/v06b2_post_$STAMP.log"
else
  echo "[V06B2] no finished run - evaluation skipped"
fi
echo "[V06B2] done $(date)"
