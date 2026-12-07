#!/bin/bash
# BlueBot Walk V11 OVERNIGHT (SIMULATION ONLY; launched by the user on the Mac mini; nothing touches the Pi).
#   cd ~/BlueBot-turning-20261127/BlueBot_models_20261123
#   nohup caffeinate -i -m -s bash experiments/walk_v11/run_overnight.sh p_v9b_6500k p_v10b_6000k >> experiments/walk_v11/runs/overnight.log 2>&1 &
# Two lanes run in parallel (one per frozen parent; measured: 2 lanes give ~1.3x the throughput of one), each the whole tree
# (run_v11.sh tree: A25 + A50 -> shared A by the frozen rule -> B1 + B2 -> freeze B -> C1 + C2), then ONE held-out final for both
# parents and all twelve candidates on identical episodes + the forward-pitch allowance study + matched videos + report
# (v11/v11_overnight.py -> runs/overnight_<tagA>__<tagB>/).
# RESUMABLE: rerun the same command. Finished branches are skipped, an unfinished branch continues from its latest complete checkpoint,
# frozen selections never change, cached evaluations are reused.
set -u
cd "$(dirname "$0")/../.." || exit 1
export PYTHONDONTWRITEBYTECODE=1
PY=.venv/bin/python
EXP=experiments/walk_v11
A=${1:-}; B=${2:-}
log() { echo "[V11 overnight $(date '+%Y-%m-%d %H:%M:%S')] $*"; }
if [ -z "$A" ] || [ -z "$B" ]; then echo "usage: run_overnight.sh <tag parent 1> <tag parent 2>"; exit 2; fi
FX=""; RUNS=$EXP/runs
case "$A" in FIXTURE_*) FX="--fixture"; RUNS=$EXP/runs_fixture ;; esac
for t in "$A" "$B"; do
  if [ ! -f "$RUNS/$t/parent.json" ]; then log "no frozen parent for $t - select it first (v11/parent.py select --tag $t --checkpoint ...)"; exit 2; fi
done
T0=$(date +%s)
log "start: lanes $A and $B (pid $$)"
$PY $EXP/v11/v11_progress.py --run "$A" $FX 2>/dev/null | head -3
lane() {
  bash $EXP/run_v11.sh tree "$1" >> "$RUNS/$1.lane.log" 2>&1
  echo $? > "$RUNS/$1.lane_exit"
}
lane "$A" & PA=$!
sleep 20
lane "$B" & PB=$!
wait $PA $PB
EA=$(cat "$RUNS/$A.lane_exit"); EB=$(cat "$RUNS/$B.lane_exit")
log "lanes finished: $A exit $EA, $B exit $EB ($(( ($(date +%s) - T0) / 60 )) min)"
if [ "$EA" != "0" ] || [ "$EB" != "0" ]; then log "a lane stopped early - see $RUNS/<tag>.lane.log; rerun the same command to resume"; exit 1; fi
NOVID=""; [ "${V11_NO_VIDEO:-0}" = "1" ] && NOVID="--no-video"
log "held-out final (both parents + twelve candidates), allowance study, videos, report"
$PY $EXP/v11/v11_overnight.py --runs "$A" "$B" $FX $NOVID 2>&1 | grep --line-buffered -v -i "warn"
RC=${PIPESTATUS[0]}
$PY $EXP/v11/integrity.py verify | sed "s/^/[V11 overnight post-integrity] /"
log "finished (exit $RC) in $(( ($(date +%s) - T0) / 60 )) min -> $RUNS/overnight_${A}__${B}/report.md"
exit $RC
