#!/bin/bash
# V04 full sequence (run by the user; nothing starts automatically):
#   preflight (no training) -> Arm A (Goal V2, 500k) -> Arm B (Juan 500K, 500k) -> selection + LOCKED final + reports
#   -> comparison video.
# Launch from the repository root, kept awake and surviving a closed terminal:
#   cd ~/Downloads/blue_bot_rl_mac && nohup caffeinate -i -m -s bash v04_impact_robust/run_v04.sh > runs_v2/v04_sequence.log 2>&1 &
set -u
cd "$(dirname "$0")/.." || exit 1
PY=.venv/bin/python
STAMP=$(date +%Y%m%d_%H%M%S)
echo "[V04] start $(date)"
$PY v04_impact_robust/v04_preflight.py --out "runs_v2/v04_preflight_$STAMP" || { echo "[V04] PREFLIGHT FAILED - nothing trained"; exit 1; }
for ARM in A_v2 B_j500; do
  if [ -e "runs_v2/v04_$ARM" ]; then echo "[V04] runs_v2/v04_$ARM already exists - refusing to overwrite"; exit 1; fi
done
for ARM in A_v2 B_j500; do
  echo "[V04] training $ARM $(date)"
  $PY v04_impact_robust/v04_train.py --arm "$ARM" --run-dir "runs_v2/v04_$ARM" --timesteps 500000 2>&1 | tee "runs_v2/v04_$ARM.log"
  echo "[V04] $ARM exit ${PIPESTATUS[0]} $(date)"
done
if [ -f runs_v2/v04_A_v2/DONE.json ] && [ -f runs_v2/v04_B_j500/DONE.json ]; then
  $PY v04_impact_robust/v04_post.py runs_v2/v04_A_v2 runs_v2/v04_B_j500 --video 2>&1 | tee "runs_v2/v04_post_$STAMP.log"
else
  echo "[V04] an arm did not finish (no DONE.json) - post-training comparison skipped"
fi
echo "[V04] done $(date)"
