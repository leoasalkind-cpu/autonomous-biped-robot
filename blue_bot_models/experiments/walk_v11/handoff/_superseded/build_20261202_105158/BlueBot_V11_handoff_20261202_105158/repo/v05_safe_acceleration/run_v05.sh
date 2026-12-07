#!/bin/bash
# V05 full sequence (run by the user; nothing starts automatically):
#   preflight (no training) -> V05-A conservative (0.065 m/s, 500k) -> V05-B higher speed (0.08 m/s, gated, 500k)
#   -> selection + LOCKED final at 0.05 / 0.065 / 0.08 + reports + registry -> comparison videos.
# Launch from the repository root, kept awake and surviving a closed terminal:
#   cd ~/Downloads/blue_bot_rl_mac && nohup caffeinate -i -m -s bash v05_safe_acceleration/run_v05.sh > runs_v2/v05_sequence.log 2>&1 &
set -u
cd "$(dirname "$0")/.." || exit 1
PY=.venv/bin/python
STAMP=$(date +%Y%m%d_%H%M%S)
echo "[V05] start $(date)"
for ARM in A_cons B_fast; do
  if [ -e "runs_v2/v05_$ARM" ]; then echo "[V05] runs_v2/v05_$ARM already exists - refusing to overwrite"; exit 1; fi
done
$PY v05_safe_acceleration/v05_preflight.py --out "runs_v2/v05_preflight_$STAMP" || { echo "[V05] PREFLIGHT FAILED - nothing trained"; exit 1; }
for ARM in A_cons B_fast; do
  echo "[V05] training $ARM $(date)"
  $PY v05_safe_acceleration/v05_train.py --arm "$ARM" --run-dir "runs_v2/v05_$ARM" --timesteps 500000 2>&1 | tee "runs_v2/v05_$ARM.log"
  echo "[V05] $ARM exit ${PIPESTATUS[0]} $(date)"
done
if [ -f runs_v2/v05_A_cons/DONE.json ] && [ -f runs_v2/v05_B_fast/DONE.json ]; then
  $PY v05_safe_acceleration/v05_post.py runs_v2/v05_A_cons runs_v2/v05_B_fast --video 2>&1 | tee "runs_v2/v05_post_$STAMP.log"
else
  echo "[V05] an arm did not finish (no DONE.json) - post-training comparison skipped"
fi
echo "[V05] done $(date)"
