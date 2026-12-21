#!/bin/zsh
# 12-18 21:15 calibrate the fixed disturbance test on the two V127 parents (single disturbance at 4 s, mu 1.5, n 48)
cd "$(dirname "$0")/.."
export PYTHONDONTWRITEBYTECODE=1
PY=../../.venv/bin/python
C=../v125_20261217/runs
S=($C/v126_fric1/checkpoints/v126_fric1_8000k $C/v126_fric2/checkpoints/v126_fric2_8000k)
$PY eval_v127.py --stems $S --pace self --n 48 --mu 1.5 --tag calib_none --procs 10 --chunk 4 > /dev/null 2>logs/calib.err
for k in push trip slip sag; do for s in 0.5 0.75 1.0; do
  $PY eval_v127.py --stems $S --pace self --n 48 --mu 1.5 --pert "[[4.0, \"$k\", $s, null]]" --tag calib_${k}_${s} --procs 10 --chunk 4 > /dev/null 2>>logs/calib.err
done; done
date > results/calib_2115.done
