#!/bin/bash
# BlueBot Walk V10 overnight sequence (SIMULATION ONLY; launched by the user on the Mac mini; nothing touches the Pi).
# RESUMABLE: rerun the same command after an interruption - finished arms (DONE.json) are skipped, an unfinished arm continues from its
# latest checkpoint, the held-out final + videos run once.
#   cd ~/BlueBot-turning-20261127/BlueBot_models_20261123
#   nohup caffeinate -i -m -s bash experiments/walk_v10/run_v10.sh >> experiments/walk_v10/runs/v10_sequence.log 2>&1 &
# Options (environment): MAX_STEPS (per arm; default from results/budget.json), RUNS (default experiments/walk_v10/runs)
set -u
cd "$(dirname "$0")/../.." || exit 1
export PYTHONDONTWRITEBYTECODE=1
PY=.venv/bin/python
EXP=experiments/walk_v10
RUNS=${RUNS:-$EXP/runs}
MAX_STEPS=${MAX_STEPS:-$($PY -c "import json; print(json.load(open('$EXP/results/budget.json'))['steps_per_arm'])")}
STAMP=$(date +%Y%m%d_%H%M%S)
log() { echo "[V10 $(date '+%Y-%m-%d %H:%M:%S')] $*"; }
mkdir -p "$RUNS"
if [ ! -f "$RUNS/config_used.json" ]; then cp "$EXP/config10.json" "$RUNS/config_used.json"; log "config frozen -> $RUNS/config_used.json"; fi
log "sequence start (pid $$), budget ${MAX_STEPS} steps per arm x 5 (A B C D E), runs in $RUNS"
$PY $EXP/v10/integrity.py verify | sed "s/^/[V10 $(date '+%H:%M:%S') pre-integrity] /"
if [ "${PIPESTATUS[0]}" -ne 0 ]; then log "PRE-RUN INTEGRITY MISMATCH - nothing trained"; exit 1; fi
$PY $EXP/v10/v10_preflight.py --quick --config "$RUNS/config_used.json" --out "$RUNS/preflight_$STAMP" 2>&1 | grep -E "^\[(PASS|FAIL)\]|PREFLIGHT" | cut -c1-400 | sed "s/^/[V10 $(date '+%H:%M:%S') preflight] /"
if [ "${PIPESTATUS[0]}" -ne 0 ]; then log "PREFLIGHT FAILED - nothing trained"; exit 1; fi
for A in A B C D E; do
  D="$RUNS/v10_$A"
  if [ -f "$D/DONE.json" ]; then log "arm $A complete (DONE.json) - skipped"; continue; fi
  log "arm $A: start / resume"
  $PY $EXP/v10/v10_train.py --branch $A --run-dir "$D" --max-steps "$MAX_STEPS" --config "$RUNS/config_used.json" 2>&1 | grep --line-buffered -v -i "warn" | tee -a "$RUNS/v10_$A.log"
  if [ ! -f "$D/DONE.json" ]; then log "arm $A did not finish - stopping here; rerun the same command to resume"; exit 1; fi
  log "arm $A done: $(tr -d '\n' < "$D/DONE.json" | cut -c1-300)"
done
if [ -f "$RUNS/final/final.json" ] && [ -f "$RUNS/final/video_representative/meta.json" ] && [ -f "$RUNS/final/video_failure/meta.json" ]; then
  log "held-out final and videos already done - skipped"
else
  log "held-out final (fresh seeds, 4 grips, frozen ranking) + videos"
  $PY $EXP/v10/v10_final.py --runs "$RUNS" --out "$RUNS/final" 2>&1 | grep --line-buffered -v -i "warn" | tee -a "$RUNS/v10_final.log"
fi
$PY $EXP/v10/integrity.py verify | sed "s/^/[V10 $(date '+%H:%M:%S') post-integrity] /"
log "sequence done: parquet ranking first -> $($PY -c "import json; print(json.load(open('$RUNS/final/final.json'))['ranking']['first'])" 2>/dev/null)"
