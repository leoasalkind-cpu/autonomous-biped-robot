#!/bin/zsh
# turn_compare_v1 Phase 2 (SIMULATION ONLY): A2 -> B2 -> C2 training, one after the other (3M steps each, warm-started from A1 / B1 / C1),
# then for every run that finished: selection on CMP_DEV (the Phase 1 rule) and the matched nominal + difficult joint-motion videos and
# CSVs (results/motion_videos/<cand>_<case>/). Nothing reads CMP_VALID or CMP_FINAL. Existing checkpoints, candidates and videos are
# never overwritten (each step refuses an existing target). Logs: experiments/turn_compare_v1/runs/phase2_logs/.
set -u
cd "${0:A:h}/../../../.."                      # package root (the script lives in experiments/turn_compare_v1/cmp/phase2/)
export PYTHONPATH=portable PYTHONDONTWRITEBYTECODE=1
PY=.venv/bin/python
E=experiments/turn_compare_v1
L=$E/runs/phase2_logs
mkdir -p $E/runs $L
echo "phase 2 start $(date '+%F %T')"
for c in A2 B2 C2; do
  echo "[$c] training start $(date '+%F %T')"
  $PY $E/cmp/phase2/p2_train.py --cand $c --run-dir $E/runs/$c --steps 3000000 > $L/$c.train.log 2>&1
  echo "[$c] training exit $? $(date '+%F %T')"
done
for c in A2 B2 C2; do
  if [[ -f $E/runs/$c/DONE.json ]]; then
    $PY $E/cmp/phase2/select_p2.py --name $c --run $E/runs/$c > $L/$c.select.log 2>&1
    echo "[$c] selection exit $? $(date '+%F %T')"
    if [[ -f $E/candidates/$c/$c.json ]]; then
      for k in nominal difficult; do
        $PY $E/cmp/motion_video.py --cand $c --case $k > $L/$c.$k.video.log 2>&1
        echo "[$c] $k video exit $? $(date '+%F %T')"
      done
    fi
  else
    echo "[$c] no DONE.json: selection and videos skipped"
  fi
done
$PY $E/cmp/integrity.py verify > $L/integrity_after.log 2>&1
echo "integrity: $(tail -1 $L/integrity_after.log)"
echo "phase 2 end $(date '+%F %T')"
