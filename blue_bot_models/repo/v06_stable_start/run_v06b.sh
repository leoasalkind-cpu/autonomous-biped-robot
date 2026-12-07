#!/bin/bash
# V06-B Progressive Speed - PREPARED. Refuses to start unless V06-A passed its locked-final gate
# (v06_stable_start/results/V06A_PASSED.json, written only by v06_post.py on PASS).
#   cd ~/Downloads/blue_bot_rl_mac && nohup caffeinate -i -m -s bash v06_stable_start/run_v06b.sh > runs_v2/v06b_sequence.log 2>&1 &
# Optional 0.080 m/s challenge stage (only after 0.070 and 0.075 pass):  ALLOW_080=1 bash v06_stable_start/run_v06b.sh
set -u
cd "$(dirname "$0")/.." || exit 1
PY=.venv/bin/python
RUN=runs_v2/v06_B_speed
STAMP=$(date +%Y%m%d_%H%M%S)
echo "[V06B] this first V06-B design is SUPERSEDED (never trained) - use v06_stable_start/b/run_v06b2.sh"; exit 1
echo "[V06B] start $(date)"
if [ ! -f v06_stable_start/results/V06A_PASSED.json ]; then echo "[V06B] V06-A has not passed its gate - V06-B stays locked; nothing trained"; exit 1; fi
if [ -e "$RUN" ]; then echo "[V06B] $RUN already exists - refusing to overwrite"; exit 1; fi
EXTRA=""; if [ "${ALLOW_080:-0}" = "1" ]; then EXTRA="--allow-080"; fi
$PY v06_stable_start/v06b_train.py --run-dir "runs_v2/v06b_dry_$STAMP" --dry-run $EXTRA || { echo "[V06B] DRY RUN FAILED - nothing trained"; exit 1; }
$PY v06_stable_start/v06b_train.py --run-dir "$RUN" --timesteps 600000 $EXTRA 2>&1 | tee runs_v2/v06_B_speed.log
echo "[V06B] exit ${PIPESTATUS[0]} $(date)"
if [ -f "$RUN/DONE.json" ] && [ -f "$RUN/v06b_state.json" ]; then
  $PY v06_stable_start/v06_post.py "$RUN" --mode B --video 2>&1 | tee "runs_v2/v06b_post_$STAMP.log"
fi
echo "[V06B] done $(date)"
