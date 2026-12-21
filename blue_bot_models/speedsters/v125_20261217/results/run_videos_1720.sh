#!/bin/zsh
# 12-18 17:20 V126 wrap-up videos (simulation only): one per friction (V125 pick = parent vs per-arm best vs final at that mu) + V125
cd "$(dirname "$0")/.."
export PYTHONDONTWRITEBYTECODE=1
PY=../../.venv/bin/python
P=runs/v125_stable/checkpoints/v125_stable_34000k
C1=runs/v126_fric1/checkpoints; C15=runs/v126_fric1p5/checkpoints; C2=runs/v126_fric2/checkpoints; C25=runs/v126_fric2p5/checkpoints
SEED=12618
v() { $PY video_v126.py --workers 3 --seed $SEED "$@" ; }
v --name v126_mu1.0 --title "V126 friction mu 1.0: parent vs best vs final (own speed plan, lead 0.03)" \
  --model $P self 1.0 "V125 pick 34000k (parent)" "parent, trained mu 0.5-1.2" \
  --model $C1/v126_fric1_8000k self 1.0 "fric1 8000k (best)" "trained mu 1.0, stage-2 best" \
  --model $C1/v126_fric1_final_19837k self 1.0 "fric1 final 19837k" "trained mu 1.0, final" > logs/video_v126_mu1.0.out 2>&1
v --name v126_mu1.5 --title "V126 friction mu 1.5: parent vs final (= best)" \
  --model $P self 1.5 "V125 pick 34000k (parent)" "parent, trained mu 0.5-1.2" \
  --model $C15/v126_fric1p5_final_19285k self 1.5 "fric1p5 final 19285k (best)" "trained mu 1.5, final = stage-2 best" > logs/video_v126_mu1.5.out 2>&1
v --name v126_mu2.0 --title "V126 friction mu 2.0: parent vs best vs final" \
  --model $P self 2.0 "V125 pick 34000k (parent)" "parent, trained mu 0.5-1.2" \
  --model $C2/v126_fric2_8000k self 2.0 "fric2 8000k (best)" "trained mu 2.0, stage-2 best" \
  --model $C2/v126_fric2_final_18945k self 2.0 "fric2 final 18945k" "trained mu 2.0, final" > logs/video_v126_mu2.0.out 2>&1
v --name v126_mu2.5 --title "V126 friction mu 2.5: parent vs best vs final" \
  --model $P self 2.5 "V125 pick 34000k (parent)" "parent, trained mu 0.5-1.2" \
  --model $C25/v126_fric2p5_10000k self 2.5 "fric2p5 10000k (best)" "trained mu 2.5, stage-2 best" \
  --model $C25/v126_fric2p5_final_18141k self 2.5 "fric2p5 final 18141k" "trained mu 2.5, final" > logs/video_v126_mu2.5.out 2>&1
v --name v125_finals --title "V125: pick vs stable final vs run60 final (random mu 0.5-1.2, own speed plans)" \
  --model $P self rand "V125 pick stable 34000k" "lead 0.03, top 0.53" \
  --model runs/v125_stable/checkpoints/v125_stable_final_48752k self rand "stable final 48752k" "lead 0.03, top 0.53" \
  --model runs/v125_run60/checkpoints/v125_run60_final_47723k self rand "run60 final 47723k" "lead 0.10, top 0.60" > logs/video_v125_finals.out 2>&1
date > results/videos_1720.done
