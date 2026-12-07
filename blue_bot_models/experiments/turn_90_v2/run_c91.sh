#!/bin/zsh
# turn_90_v2 (SIMULATION ONLY) unattended launcher: C91 training (arc R 0.30 m from c90_0k, revised reward, unchanged C90 controller),
# then checkpoint selection on T91_SELECT and the independent confirmation on T91_CONFIRM. T90_FINAL is never read. P90 has no
# training run (its probe was evaluation only). Nothing existing is overwritten (each step refuses an existing target). Integrity
# (362 protected files, all of turn_compare_v1 and turn_90_v1 incl. p90_0k / c90_0k, the frozen turn_90_v2 code, the baseline hardware
# profile) is verified before the run, at every checkpoint, and at the end; a failure stops the run (no DONE.json -> no selection).
#   launch: see experiments/turn_90_v2/REPORT.md ("Launch")        logs: experiments/turn_90_v2/runs/logs/
#   dry run: T91_DRY=1 T91_DRY_ROOT=<scratch folder> (tiny budgets, everything written under that folder)
set -u
cd "${0:A:h}/../.."                      # package root
export PYTHONPATH=portable PYTHONDONTWRITEBYTECODE=1
PY=.venv/bin/python
E=experiments/turn_90_v2
if [[ "${T91_DRY:-0}" == 1 ]]; then
  ROOT=${T91_DRY_ROOT:?set T91_DRY_ROOT for a dry run}
  STEPS=14336; EVERY=7168; GATE_N=(--n90 1 --nreg 1); SEL_N=(--n90 1 --nreg 1 --top-k 1); CONF_N=(--n90 1 --nreg 1)
  EXTRA=(--results $ROOT/results --cand-root $ROOT/candidates)
else
  ROOT=$E
  STEPS=4000000; EVERY=200000; GATE_N=(); SEL_N=(); CONF_N=(); EXTRA=()
fi
RUNS=$ROOT/runs; LOGS=$RUNS/logs
mkdir -p $LOGS $ROOT/results $ROOT/candidates
echo "turn_90_v2 C91 start $(date '+%F %T') (dry=${T91_DRY:-0}, root $ROOT)"
if ! $PY $E/t91/t91_integrity.py verify > $LOGS/integrity_before.log 2>&1; then
  echo "integrity check FAILED before launch: nothing started ($(tail -1 $LOGS/integrity_before.log))"; exit 1
fi
echo "integrity before: $(tail -1 $LOGS/integrity_before.log)"
echo "[C91] training start $(date '+%F %T') ($STEPS steps max)"
$PY $E/t91/t91_train.py --run-dir $RUNS/C91 --steps $STEPS --every $EVERY $GATE_N > $LOGS/C91.train.log 2>&1
echo "[C91] training exit $? $(date '+%F %T'): $(tail -1 $LOGS/C91.train.log)"
if [[ -f $RUNS/C91/DONE.json ]]; then
  $PY $E/t91/t91_select.py select --run $RUNS/C91 $EXTRA $SEL_N > $LOGS/C91.select.log 2>&1
  echo "[C91] selection exit $? $(date '+%F %T'): $(tail -1 $LOGS/C91.select.log)"
  $PY $E/t91/t91_select.py confirm --run $RUNS/C91 $EXTRA $CONF_N > $LOGS/C91.confirm.log 2>&1
  echo "[C91] confirmation exit $? $(date '+%F %T'): $(tail -1 $LOGS/C91.confirm.log)"
else
  echo "[C91] no DONE.json: selection and confirmation skipped"
fi
$PY $E/t91/t91_integrity.py verify > $LOGS/integrity_after.log 2>&1
echo "integrity after: $(tail -1 $LOGS/integrity_after.log)"
echo "turn_90_v2 C91 end $(date '+%F %T')"
