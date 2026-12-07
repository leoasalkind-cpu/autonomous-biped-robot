#!/bin/zsh
# turn_90_v1 (SIMULATION ONLY) unattended launcher: P90 (pivot, from A1) training, then C90 (arc R 0.30 m, from C2) training, then for each
# run that finished: checkpoint selection on T90_SELECT and the matched nominal + difficult 90 deg joint-motion videos and CSVs.
# B2 is not trained (the frozen 20 cm comparison). T90_FINAL is never read. Nothing existing is overwritten (each step refuses an
# existing target). Integrity (362 protected files, all of turn_compare_v1, the parent copies, the frozen code) is verified before the
# first run, at every checkpoint inside training, and at the end; a failure stops that run (no DONE.json -> no selection / videos).
#   launch:  see experiments/turn_90_v1/REPORT.md ("Launch")       logs: experiments/turn_90_v1/runs/logs/
#   dry run: T90_DRY=1 T90_DRY_ROOT=<scratch folder> (tiny budgets, everything written under that folder)
set -u
cd "${0:A:h}/../.."                      # package root (this script lives in experiments/turn_90_v1/)
export PYTHONPATH=portable PYTHONDONTWRITEBYTECODE=1
PY=.venv/bin/python
E=experiments/turn_90_v1
if [[ "${T90_DRY:-0}" == 1 ]]; then
  ROOT=${T90_DRY_ROOT:?set T90_DRY_ROOT for a dry run}
  typeset -A STEPS; STEPS=(P90 14336 C90 14336); EVERY=7168
  GATE_N=(--n90 1 --nreg 1); SEL_N=(--n90 1 --nreg 1 --top-k 1)
else
  ROOT=$E
  typeset -A STEPS; STEPS=(P90 6000000 C90 4000000); EVERY=100000
  GATE_N=(); SEL_N=()
fi
RUNS=$ROOT/runs; LOGS=$RUNS/logs; CANDS=$ROOT/candidates; RES=$ROOT/results; VID=$RES/motion_videos
mkdir -p $LOGS $RES
echo "turn_90_v1 start $(date '+%F %T') (dry=${T90_DRY:-0}, root $ROOT)"
if ! $PY $E/t90/t90_integrity.py verify > $LOGS/integrity_before.log 2>&1; then
  echo "integrity check FAILED before launch: nothing started ($(tail -1 $LOGS/integrity_before.log))"; exit 1
fi
echo "integrity before: $(tail -1 $LOGS/integrity_before.log)"
for b in P90 C90; do
  echo "[$b] training start $(date '+%F %T') (${STEPS[$b]} steps max)"
  $PY $E/t90/t90_train.py --branch $b --run-dir $RUNS/$b --steps ${STEPS[$b]} --every $EVERY $GATE_N > $LOGS/$b.train.log 2>&1
  echo "[$b] training exit $? $(date '+%F %T'): $(tail -1 $LOGS/$b.train.log)"
done
for b in P90 C90; do
  if [[ -f $RUNS/$b/DONE.json ]]; then
    $PY $E/t90/select_t90.py --branch $b --run $RUNS/$b --cand-root $CANDS --results $RES $SEL_N > $LOGS/$b.select.log 2>&1
    echo "[$b] selection exit $? $(date '+%F %T'): $(tail -1 $LOGS/$b.select.log)"
    if [[ -f $CANDS/$b/$b.json ]]; then
      for k in nominal difficult; do
        $PY $E/t90/t90_video.py --cand $b --case $k --cand-root $CANDS --out-root $VID > $LOGS/$b.$k.video.log 2>&1
        echo "[$b] $k video exit $? $(date '+%F %T')"
      done
    fi
  else
    echo "[$b] no DONE.json: selection and videos skipped"
  fi
done
$PY $E/t90/t90_integrity.py verify > $LOGS/integrity_after.log 2>&1
echo "integrity after: $(tail -1 $LOGS/integrity_after.log)"
echo "turn_90_v1 end $(date '+%F %T')"
