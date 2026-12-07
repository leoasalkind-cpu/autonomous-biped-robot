#!/bin/zsh
cd "${0:A:h}/../../../.."
export PYTHONPATH=portable PYTHONDONTWRITEBYTECODE=1
L=experiments/turn_90_v1/results/review
for b in P90 C90; do
  .venv/bin/python experiments/turn_90_v1/t90/review_runs.py replay --branch $b > $L/$b.replay.log 2>&1; echo "$b replay exit $?"
  .venv/bin/python experiments/turn_90_v1/t90/review_runs.py reward --branch $b --episodes 12 > $L/$b.reward.log 2>&1; echo "$b reward exit $?"
done
