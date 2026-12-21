#!/bin/zsh
# 12-18 17:15 wrap-up: extra cross-friction evals (trained governor lead, --gov own), new tags xmu_* only
cd "$(dirname "$0")/.."
export PYTHONDONTWRITEBYTECODE=1
PY=../../.venv/bin/python
C1=runs/v126_fric1/checkpoints; C15=runs/v126_fric1p5/checkpoints; C2=runs/v126_fric2/checkpoints; C25=runs/v126_fric2p5/checkpoints
XH=($C1/v126_fric1_8000k $C2/v126_fric2_8000k $C25/v126_fric2p5_10000k $C25/v126_fric2p5_8000k runs/v125_stable/checkpoints/v125_stable_final_48752k runs/v125_run60/checkpoints/v125_run60_final_47723k)
PK=($C1/v126_fric1_final_19837k $C1/v126_fric1_8000k $C15/v126_fric1p5_final_19285k $C2/v126_fric2_final_18945k $C2/v126_fric2_8000k $C25/v126_fric2p5_final_18141k $C25/v126_fric2p5_10000k runs/v125_stable/checkpoints/v125_stable_34000k runs/v125_stable/checkpoints/v125_stable_final_48752k runs/v125_run60/checkpoints/v125_run60_final_47723k)
for mu in 1.0 1.5 2.0 2.5; do
  $PY eval_v125.py --stems $XH --pace self --n 96 --tag xmu_extra_mu${mu}_n96 --procs 10 --chunk 8 --mu $mu > logs/eval_xmu_extra_mu${mu}.out 2>&1
done
for mu in 1.0 1.5 2.0 2.5; do
  $PY eval_v125.py --stems $PK --pace self --n 48 --weak 1 --tag xmu_pkg_mu${mu}_weak_n48 --procs 10 --chunk 8 --mu $mu > logs/eval_xmu_pkg_weak_mu${mu}.out 2>&1
done
date > results/xmu_1715.done
