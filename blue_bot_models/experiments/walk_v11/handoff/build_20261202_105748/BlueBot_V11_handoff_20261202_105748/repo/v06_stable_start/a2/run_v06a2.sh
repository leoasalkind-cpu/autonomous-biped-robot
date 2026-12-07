#!/bin/bash
# V06-A2 startup controller - full sequence (run by the user; nothing starts automatically):
#   preflight (no training) -> pilot (400k learner steps max; stops at 150k / 300k if the surge is not falling enough)
#   -> selection (V06A2_SELECT) + FRESH locked final (V06A2_FINAL) on both start protocols + gate + report + registry -> videos.
# Launch from the repository root, kept awake and surviving a closed terminal:
#   cd ~/Downloads/blue_bot_rl_mac && nohup caffeinate -i -m -s bash v06_stable_start/a2/run_v06a2.sh > runs_v2/v06a2_sequence_$(date +%Y%m%d_%H%M).log 2>&1 &
set -u
cd "$(dirname "$0")/../.." || exit 1
PY=.venv/bin/python
RUN=runs_v2/v06_A2_startup
STAMP=$(date +%Y%m%d_%H%M%S)
echo "[V06A2] start $(date)"
if [ -e "$RUN" ]; then echo "[V06A2] $RUN already exists - refusing to overwrite"; exit 1; fi
$PY v06_stable_start/a2/a2_preflight.py --out "runs_v2/v06a2_preflight_$STAMP" || { echo "[V06A2] PREFLIGHT FAILED - nothing trained"; exit 1; }
echo "[V06A2] training $(date)"
$PY v06_stable_start/a2/a2_train.py --run-dir "$RUN" --timesteps 400000 2>&1 | tee runs_v2/v06_A2_startup.log
echo "[V06A2] train exit ${PIPESTATUS[0]} $(date)"
if [ -f "$RUN/DONE.json" ] && ls "$RUN"/checkpoints/checkpoint_*k.zip >/dev/null 2>&1; then
  $PY v06_stable_start/a2/a2_post.py "$RUN" --video 2>&1 | tee "runs_v2/v06a2_post_$STAMP.log"
else
  echo "[V06A2] no finished run / no checkpoint - evaluation skipped"
fi
echo "[V06A2] done $(date)"
