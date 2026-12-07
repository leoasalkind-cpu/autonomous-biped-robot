#!/bin/bash
# BlueBot Walk V7 - preflight -> training -> matched V06/V7 evaluation + videos -> integrity check. SIMULATION ONLY.
# Run by the user; nothing starts automatically. Nothing is deployed and no powered robot test is part of this.
#   cd ~/BlueBot-turning-20261127/BlueBot_models_20261123 && nohup caffeinate -i -m -s bash experiments/walk_v7/run_v7.sh > experiments/walk_v7/runs/v7_sequence_$(date +%Y%m%d_%H%M).log 2>&1 &
# Options (environment): RUN=experiments/walk_v7/runs/v7_A  MAX_STEPS=1500000
set -u
cd "$(dirname "$0")/../.." || exit 1
PY=.venv/bin/python
export PYTHONDONTWRITEBYTECODE=1
RUN=${RUN:-experiments/walk_v7/runs/v7_A}
MAX_STEPS=${MAX_STEPS:-1500000}
STAMP=$(date +%Y%m%d_%H%M%S)
mkdir -p experiments/walk_v7/runs
echo "[V7] start $(date); run $RUN; max steps $MAX_STEPS"
if [ -e "$RUN" ]; then echo "[V7] $RUN already exists - refusing to overwrite"; exit 1; fi
$PY experiments/walk_v7/v7/v7_preflight.py --out "experiments/walk_v7/runs/v7_preflight_$STAMP" || { echo "[V7] PREFLIGHT FAILED - nothing trained"; exit 1; }
echo "[V7] ===== training $(date)"
$PY experiments/walk_v7/v7/v7_train.py --run-dir "$RUN" --max-steps "$MAX_STEPS" 2>&1 | tee "$RUN.log"
echo "[V7] training exit ${PIPESTATUS[0]} $(date)"
[ -f "$RUN/DONE.json" ] && echo "[V7] result: $(tr -d '\n' < "$RUN/DONE.json" | cut -c1-400)"
if [ -f "$RUN/best_safe.json" ]; then
  echo "[V7] ===== matched V06 / V7 evaluation + videos $(date)"
  $PY experiments/walk_v7/v7/v7_post.py --run "$RUN" 2>&1 | tee "$RUN/post.log"
else
  echo "[V7] no SAFE checkpoint - nothing to evaluate"
fi
$PY experiments/walk_v7/v7/integrity.py verify
echo "[V7] done $(date)"
