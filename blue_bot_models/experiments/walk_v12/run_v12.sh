#!/bin/bash
# BlueBot Walk V12 (SIMULATION ONLY; nothing touches the Pi). Three arms (AL, CL, AC) from V11 V9B-C1 1500k in parallel, then the held-out
# final (report, videos, hashes). RESUMABLE: rerun the same command; finished arms (DONE.json) are skipped, unfinished arms continue from
# their latest complete checkpoint with stage / lift ramp / state restored.
#   cd ~/BlueBot-turning-20261127/BlueBot_models_20261123
#   nohup caffeinate -i -m -s bash experiments/walk_v12/run_v12.sh <RUN_ID> >> experiments/walk_v12/runs/<RUN_ID>.log 2>&1 &
set -u
cd "$(dirname "$0")/../.." || exit 1
export PYTHONDONTWRITEBYTECODE=1
PY=.venv/bin/python
EXP=experiments/walk_v12
RUN=${1:-}
[ -z "$RUN" ] && { echo "usage: run_v12.sh <RUN_ID>"; exit 2; }
ROOT=$EXP/runs/$RUN
log() { echo "[V12 $(date '+%Y-%m-%d %H:%M:%S')] $*"; }
mkdir -p "$ROOT"
$PY $EXP/v12/integrity12.py verify | sed "s/^/[V12 pre-integrity] /"
[ "${PIPESTATUS[0]}" -ne 0 ] && { log "PRE-RUN INTEGRITY MISMATCH - nothing trained"; exit 1; }
if [ ! -f "$ROOT/config_used.json" ]; then
  [ -f $EXP/results/preflight/preflight.json ] && grep -q '"ok": true' $EXP/results/preflight/preflight.json || { log "no passing preflight (results/preflight)"; exit 1; }
  [ -f $EXP/results/budget.json ] || { log "no measured budget (results/budget.json)"; exit 1; }
  cp $EXP/config12.json "$ROOT/config_used.json"
  cp $EXP/results/preflight/feasibility.json "$ROOT/feasibility.json"
  cp $EXP/results/budget.json "$ROOT/budget.json"
  cp $EXP/results/preflight/preflight.json "$ROOT/preflight.json"
  $PY $EXP/v12/rules12.py --run "$RUN" | sed "s/^/[V12 rules] /"
  log "frozen into $ROOT: config, feasibility, budget, rules"
fi
log "run $RUN (pid $$): parent $($PY -c "import json; c=json.load(open('$ROOT/config_used.json')); print(c['parent']['label'], c['parent']['zip_sha256'][:12])"); budget $($PY -c "import json; print(json.load(open('$ROOT/budget.json'))['steps'])") steps per arm"
lane() {   # $1 = arm
  if [ -f "$ROOT/$1/DONE.json" ]; then log "V12-$1 complete - skipped"; echo 0 > "$ROOT/$1.lane_exit"; return 0; fi
  $PY $EXP/v12/train12.py --run "$RUN" --arm "$1" 2>&1 | grep --line-buffered -v -i "warn" >> "$ROOT/$1.log"
  if [ -f "$ROOT/$1/DONE.json" ]; then echo 0 > "$ROOT/$1.lane_exit"; else echo 1 > "$ROOT/$1.lane_exit"; fi
}
rm -f "$ROOT"/*.lane_exit
for A in AL CL AC; do lane $A & sleep 20; done
wait
for A in AL CL AC; do
  if [ "$(cat "$ROOT/$A.lane_exit" 2>/dev/null)" != "0" ]; then log "V12-$A did not finish - rerun the same command to resume (tail $ROOT/$A.log)"; exit 1; fi
  log "V12-$A done: $(tr -d '\n' < "$ROOT/$A/DONE.json" | cut -c1-240)"
done
log "held-out final + videos"
$PY $EXP/v12/final12.py --run "$RUN" 2>&1 | grep --line-buffered -v -i "warn" | tee -a "$ROOT/final.log"
[ "${PIPESTATUS[0]}" -ne 0 ] && { log "FINAL FAILED - rerun the same command (finished parts are cached)"; exit 1; }
$PY $EXP/v12/integrity12.py verify | sed "s/^/[V12 post-integrity] /"
log "run $RUN finished -> $ROOT/final/report.md"
