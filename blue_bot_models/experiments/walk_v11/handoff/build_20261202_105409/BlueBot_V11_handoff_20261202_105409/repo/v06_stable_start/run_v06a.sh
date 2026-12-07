#!/bin/bash
# V06-A Stable Startup - full sequence (run by the user; nothing starts automatically):
#   preflight (no training) -> 500k-step startup-correction pilot (frozen V05-A 450K inside)
#   -> selection (V06_SELECT) + LOCKED final (V06_FINAL) on both start protocols + gate + report + registry -> videos.
# Launch from the repository root, kept awake and surviving a closed terminal:
#   cd ~/Downloads/blue_bot_rl_mac && nohup caffeinate -i -m -s bash v06_stable_start/run_v06a.sh > runs_v2/v06a_sequence.log 2>&1 &
set -u
cd "$(dirname "$0")/.." || exit 1
PY=.venv/bin/python
RUN=runs_v2/v06_A_startup
STAMP=$(date +%Y%m%d_%H%M%S)
echo "[V06] start $(date)"
if [ -e "$RUN" ]; then echo "[V06] $RUN already exists - refusing to overwrite"; exit 1; fi
$PY v06_stable_start/v06_preflight.py --out "runs_v2/v06_preflight_$STAMP" || { echo "[V06] PREFLIGHT FAILED - nothing trained"; exit 1; }
echo "[V06] training V06-A $(date)"
$PY v06_stable_start/v06_train.py --run-dir "$RUN" --timesteps 500000 2>&1 | tee runs_v2/v06_A_startup.log
echo "[V06] V06-A exit ${PIPESTATUS[0]} $(date)"
if [ -f "$RUN/DONE.json" ] && ls "$RUN"/checkpoints/checkpoint_*k.zip >/dev/null 2>&1; then
  $PY v06_stable_start/v06_post.py "$RUN" --video 2>&1 | tee "runs_v2/v06a_post_$STAMP.log"
else
  echo "[V06] no finished run / no checkpoint - post-training evaluation skipped"
fi
echo "[V06] done $(date)"
