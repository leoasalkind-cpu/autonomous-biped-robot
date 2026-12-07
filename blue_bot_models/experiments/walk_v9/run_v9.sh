#!/bin/bash
# BlueBot Walk V9 overnight sequence (SIMULATION ONLY; launched by the user; nothing touches the Pi).
# RESUMABLE: rerun the same command after an interruption - finished branches (DONE.json) are skipped, an unfinished branch continues
# from its latest checkpoint, the held-out final + videos run once.
#   cd ~/BlueBot-turning-20261127/BlueBot_models_20261123
#   nohup caffeinate -i -m -s bash experiments/walk_v9/run_v9.sh >> experiments/walk_v9/runs/v9_sequence.log 2>&1 &
# Options (environment): MAX_STEPS (per branch; default from results/budget.json), RUNS (default experiments/walk_v9/runs)
set -u
cd "$(dirname "$0")/../.." || exit 1
export PYTHONDONTWRITEBYTECODE=1
PY=.venv/bin/python
EXP=experiments/walk_v9
RUNS=${RUNS:-$EXP/runs}
MAX_STEPS=${MAX_STEPS:-$($PY -c "import json; print(json.load(open('$EXP/results/budget.json'))['steps_per_branch'])")}
STAMP=$(date +%Y%m%d_%H%M%S)
log() { echo "[V9 $(date '+%Y-%m-%d %H:%M:%S')] $*"; }
mkdir -p "$RUNS"
if [ ! -f "$RUNS/config_used.json" ]; then cp "$EXP/config9.json" "$RUNS/config_used.json"; log "config frozen -> $RUNS/config_used.json"; fi
log "sequence start (pid $$), budget ${MAX_STEPS} steps per branch x 5 (A B C D E), runs in $RUNS"
$PY $EXP/v9/v9_preflight.py --quick --config "$RUNS/config_used.json" --out "$RUNS/preflight_$STAMP" 2>&1 | grep -E "^\[(PASS|FAIL)\]|PREFLIGHT" | cut -c1-400 | sed "s/^/[V9 $(date '+%H:%M:%S') preflight] /"
if [ "${PIPESTATUS[0]}" -ne 0 ]; then log "PREFLIGHT FAILED - nothing trained"; exit 1; fi
for B in A B C D E; do
  D="$RUNS/v9_$B"
  if [ -f "$D/DONE.json" ]; then log "branch $B complete (DONE.json) - skipped"; continue; fi
  log "branch $B: start / resume"
  $PY $EXP/v9/v9_train.py --branch $B --run-dir "$D" --max-steps "$MAX_STEPS" --config "$RUNS/config_used.json" 2>&1 | grep --line-buffered -v -i "warn" | tee -a "$RUNS/v9_$B.log"
  if [ ! -f "$D/DONE.json" ]; then log "branch $B did not finish - stopping here; rerun the same command to resume"; exit 1; fi
  log "branch $B done: $(tr -d '\n' < "$D/DONE.json" | cut -c1-300)"
done
if [ -f "$RUNS/final/final.json" ] && [ -f "$RUNS/final/video_low/meta.json" ] && [ -f "$RUNS/final/video_normal/meta.json" ]; then
  log "held-out final and videos already done - skipped"
else
  log "held-out final (fresh seeds, 3 grips) + matched videos"
  $PY $EXP/v9/v9_final.py --runs "$RUNS" --out "$RUNS/final" 2>&1 | grep --line-buffered -v -i "warn" | tee -a "$RUNS/v9_final.log"
fi
$PY $EXP/v9/integrity.py verify | sed "s/^/[V9 $(date '+%H:%M:%S')] /"
log "sequence done: test first -> $($PY -c "import json; print(json.load(open('$RUNS/final/final.json'))['draft_recommendation']['test_first'])" 2>/dev/null)"
