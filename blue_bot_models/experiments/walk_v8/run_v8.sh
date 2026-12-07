#!/bin/bash
# BlueBot Walk V8 overnight sequence (SIMULATION ONLY; launched by the user; nothing touches the Pi).
# RESUMABLE: rerun the same command after an interruption - finished branches (DONE.json) are skipped, an unfinished branch continues
# from its latest checkpoint, the held-out final runs once (skipped if final/final.json exists).
#   cd ~/BlueBot-turning-20261127/BlueBot_models_20261123
#   nohup caffeinate -i -m -s bash experiments/walk_v8/run_v8.sh >> experiments/walk_v8/runs/v8_sequence.log 2>&1 &
# Options (environment): MAX_STEPS (per branch, default 8750000 = the preflight's 6-8 h budget), RUNS (default experiments/walk_v8/runs)
set -u
cd "$(dirname "$0")/../.." || exit 1
export PYTHONDONTWRITEBYTECODE=1
PY=.venv/bin/python
EXP=experiments/walk_v8
RUNS=${RUNS:-$EXP/runs}
MAX_STEPS=${MAX_STEPS:-8750000}
STAMP=$(date +%Y%m%d_%H%M%S)
log() { echo "[V8 $(date '+%Y-%m-%d %H:%M:%S')] $*"; }
mkdir -p "$RUNS"
log "sequence start (pid $$), budget ${MAX_STEPS} steps per branch, runs in $RUNS"
$PY $EXP/v8/v8_preflight.py --quick --out "$RUNS/preflight_$STAMP" 2>&1 | grep -E "^\[(PASS|FAIL)\]|PREFLIGHT" | sed "s/^/[V8 $(date '+%H:%M:%S') preflight] /"
if [ "${PIPESTATUS[0]}" -ne 0 ]; then log "PREFLIGHT FAILED - nothing trained"; exit 1; fi
for B in A B C; do
  D="$RUNS/v8_$B"
  if [ -f "$D/DONE.json" ]; then log "branch $B complete (DONE.json) - skipped"; continue; fi
  log "branch $B: start / resume"
  $PY $EXP/v8/v8_train.py --branch $B --run-dir "$D" --max-steps "$MAX_STEPS" 2>&1 | grep --line-buffered -v -i "warn" | tee -a "$RUNS/v8_$B.log"
  if [ ! -f "$D/DONE.json" ]; then log "branch $B did not finish - stopping here; rerun the same command to resume"; exit 1; fi
  log "branch $B done: $(cat "$D/DONE.json" | tr -d '\n' | cut -c1-300)"
done
if [ -f "$RUNS/final/final.json" ]; then
  log "held-out final already done - skipped"
else
  log "held-out final + matched videos"
  $PY $EXP/v8/v8_final.py --runs "$RUNS" --out "$RUNS/final" 2>&1 | grep --line-buffered -v -i "warn" | tee -a "$RUNS/v8_final.log"
fi
$PY $EXP/v8/integrity.py verify | sed "s/^/[V8 $(date '+%H:%M:%S')] /"
log "sequence done: $(cat "$RUNS/final/WINNER.json" 2>/dev/null | tr -d '\n')"
