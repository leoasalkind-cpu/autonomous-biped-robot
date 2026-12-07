#!/bin/bash
# BlueBot Walk V11 sequence (SIMULATION ONLY; launched by the user on the Mac mini; nothing touches the Pi).
#   cd ~/BlueBot-turning-20261127/BlueBot_models_20261123
#   nohup caffeinate -i -m -s bash experiments/walk_v11/run_v11.sh <STAGE> <RUN_TAG> >> experiments/walk_v11/runs/<RUN_TAG>.log 2>&1 &
# STAGE: A     -> V11-A25 + V11-A50 from the frozen parent, then the shared-A evaluation + recommendation (nothing frozen)
#        AB    -> A, then freeze the shared A by the simulation rule (stops if INCONCLUSIVE), then B1 + B2
#        B     -> B1 + B2 from the frozen shared A (select_A.json), then freeze B1 / B2 for C (select_B.json)
#        C     -> C1 (from B1) + C2 (from B2), then the held-out final + videos
#        final -> the held-out comparison + videos for every finished branch
#        tree  -> A, freeze the shared A by the frozen rule, B, freeze B, C (the whole tree, no final; the overnight launcher runs one lane per parent)
#        all   -> tree, then this run's own held-out final + videos
# RESUMABLE: rerun the same command. Finished branches (DONE.json) are skipped; an unfinished branch continues from its latest complete
# checkpoint with its lineage, budget and completed evaluations; frozen selections are never changed. The parent is NEVER chosen here:
# freeze it first with v11/parent.py select (no default).
set -u
cd "$(dirname "$0")/../.." || exit 1
export PYTHONDONTWRITEBYTECODE=1
PY=.venv/bin/python
EXP=experiments/walk_v11
STAGE=${1:-}
RUN=${2:-}
log() { echo "[V11 $(date '+%Y-%m-%d %H:%M:%S')] $*"; }
if [ -z "$STAGE" ] || [ -z "$RUN" ]; then echo "usage: run_v11.sh A|AB|B|C|final|tree|all <RUN_TAG>"; exit 2; fi
ROOT=$EXP/runs/$RUN
FX=""
case "$RUN" in FIXTURE_*) ROOT=$EXP/runs_fixture/$RUN; FX="--fixture" ;; esac      # labelled preflight / test fixtures only
NOVID=""
[ "${V11_NO_VIDEO:-0}" = "1" ] && NOVID="--no-video"
if [ ! -f "$ROOT/parent.json" ]; then log "no frozen parent for run '$RUN' ($ROOT/parent.json) - select it first: $PY $EXP/v11/parent.py select --tag $RUN --checkpoint <stem>"; exit 2; fi
mkdir -p "$ROOT"
log "run $RUN stage $STAGE (pid $$); parent: $($PY -c "import json; p=json.load(open('$ROOT/parent.json')); print(p['label'], p['stem'], p['zip_sha256'][:12])")"
integrity() {
  $PY $EXP/v11/integrity.py verify | sed "s/^/[V11 $(date '+%H:%M:%S') $1-integrity] /"
  return "${PIPESTATUS[0]}"
}
integrity pre || { log "PRE-RUN INTEGRITY MISMATCH - nothing trained"; exit 1; }
$PY $EXP/v11/v11_preflight.py --quick --out "$ROOT/preflight_$(date +%Y%m%d_%H%M%S)" 2>&1 | grep -E "^\[(PASS|FAIL)\]|PREFLIGHT" | cut -c1-300 | sed "s/^/[V11 $(date '+%H:%M:%S') preflight] /"
if [ "${PIPESTATUS[0]}" -ne 0 ]; then log "PREFLIGHT FAILED - nothing trained"; exit 1; fi

train() {   # $1 = branch
  if [ -f "$ROOT/$1/DONE.json" ]; then log "V11-$1 complete (DONE.json) - skipped"; return 0; fi
  log "V11-$1: start / resume"
  $PY $EXP/v11/v11_train.py --run "$RUN" $FX --branch "$1" 2>&1 | grep --line-buffered -v -i "warn" | tee -a "$ROOT/$1.log"
  if [ ! -f "$ROOT/$1/DONE.json" ]; then log "V11-$1 did not finish - stopping; rerun the same command to resume"; exit 1; fi
  log "V11-$1 done: $(tr -d '\n' < "$ROOT/$1/DONE.json" | cut -c1-300)"
}
stage_A() { train A25; train A50; $PY $EXP/v11/v11_select.py A --run "$RUN" $FX 2>&1 | grep -v -i warn | sed "s/^/[V11 select A] /"; }
freeze_A_auto() {
  if [ -f "$ROOT/select_A.json" ]; then log "shared A already frozen: $(tr -d '\n' < "$ROOT/select_A.json" | cut -c1-200)"; return 0; fi
  $PY $EXP/v11/v11_select.py A --run "$RUN" $FX --choose auto 2>&1 | grep -v -i warn | sed "s/^/[V11 select A] /"
  if [ ! -f "$ROOT/select_A.json" ]; then log "shared A NOT frozen (selection failed - see the log above)"; exit 3; fi
}
stage_B() {
  if [ ! -f "$ROOT/select_A.json" ]; then log "no frozen shared A ($ROOT/select_A.json) - run stage A and freeze it first"; exit 3; fi
  train B1; train B2
  $PY $EXP/v11/v11_select.py B --run "$RUN" $FX 2>&1 | grep -v -i warn | sed "s/^/[V11 select B] /"
}
stage_C() {
  if [ ! -f "$ROOT/select_B.json" ]; then
    if [ -f "$ROOT/B1/DONE.json" ] && [ -f "$ROOT/B2/DONE.json" ]; then $PY $EXP/v11/v11_select.py B --run "$RUN" $FX 2>&1 | grep -v -i warn | sed "s/^/[V11 select B] /"; fi
    if [ ! -f "$ROOT/select_B.json" ]; then log "B1 / B2 not finished - run stage B first"; exit 3; fi
  fi
  train C1; train C2
}
final() { log "held-out final + videos"; $PY $EXP/v11/v11_final.py --run "$RUN" $FX $NOVID 2>&1 | grep --line-buffered -v -i "warn" | tee -a "$ROOT/final.log"; }
case "$STAGE" in
  A) stage_A ;;
  AB) stage_A; freeze_A_auto; stage_B ;;
  B) stage_B ;;
  C) stage_C; final ;;
  final) final ;;
  tree) stage_A; freeze_A_auto; stage_B; stage_C ;;
  all) stage_A; freeze_A_auto; stage_B; stage_C; final ;;
  *) echo "unknown stage $STAGE"; exit 2 ;;
esac
integrity post
log "stage $STAGE of run $RUN finished"
