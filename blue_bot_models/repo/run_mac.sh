#!/usr/bin/env bash
# Blue Bot RL launcher (macOS / Linux). SIMULATION ONLY: never touches serial ports or real servos.
#   bash run_mac.sh setup        # create .venv and install requirements-mac.txt
#   bash run_mac.sh validate     # 8 pre-training checks (must end with ALL CHECKS PASSED)
#   bash run_mac.sh smoke        # 10,000-step PPO smoke test   -> runs/smoke_10k
#   bash run_mac.sh train        # 250,000-step PPO training run -> runs/walk_250k
#   bash run_mac.sh evaluate [run]   # walking metrics (default runs/walk_250k)
#   bash run_mac.sh tensorboard      # charts at http://localhost:6006
#   bash run_mac.sh continue-test [src]     # short resume test of runs/walk_250k (one PPO update, throwaway dir)
#   bash run_mac.sh continue [src] [total]  # resume test, then continue src to TOTAL timesteps (default 3,000,000),
#                                           # checkpoint every 250k, then held-out comparison of every checkpoint
#   bash run_mac.sh compare [run]           # (re)build the held-out comparison table for a continuation run
#   bash run_mac.sh train20m    # walk_250k -> runs/walk_20m, 20M TOTAL timesteps: short resume test, then the full
#                               # run detached under caffeinate (log: runs/walk_20m/training.log). Re-run it after an
#                               # interruption to resume walk_20m in place from its newest checkpoint.
#   bash run_mac.sh status [run]   # progress, checkpoints, held-out results, last log lines (default walk_20m)
#   bash run_mac.sh stop [run]     # stop gracefully (saves final_model; checkpoints are kept)
# N_ENVS=<n> overrides the number of parallel simulations (default: CPU cores, capped at 10).
set -euo pipefail
cd "$(dirname "$0")"
PY="${PYTHON:-python3}"
VPY=".venv/bin/python"
CORES="$("$PY" -c 'import os; print(min(os.cpu_count() or 4, 10))')"
N_ENVS="${N_ENVS:-$CORES}"
case "${1:-help}" in
  setup)
    "$PY" -m venv .venv
    .venv/bin/pip install --upgrade pip
    .venv/bin/pip install -r requirements-mac.txt ;;
  validate)
    "$VPY" scripts/validate_model.py ;;
  smoke)
    "$VPY" scripts/train.py --run-name smoke_10k --stage walk --timesteps 10000 --n-envs "$N_ENVS" \
      --rollout 2048 --batch-size 512 --checkpoint-every 5000 --eval-every 5000 --eval-episodes 2 --check-finite ;;
  train)
    "$VPY" scripts/train.py --run-name walk_250k --stage walk --timesteps 250000 --n-envs "$N_ENVS" \
      --rollout 8192 --batch-size 2048 --checkpoint-every 25000 --eval-every 25000 --eval-episodes 5 ;;
  evaluate)
    "$VPY" scripts/evaluate.py "runs/${2:-walk_250k}" --episodes 20 --speed 0.05 --seconds 10 ;;
  tensorboard)
    .venv/bin/tensorboard --logdir runs ;;
  continue-test)
    "$VPY" scripts/continue_training.py --from "runs/${2:-walk_250k}" --test ;;
  continue)
    SRC="${2:-walk_250k}"; TOTAL="${3:-3000000}"; OUT="${SRC}_to_$((TOTAL / 1000))k"
    "$VPY" scripts/continue_training.py --from "runs/$SRC" --test
    "$VPY" scripts/continue_training.py --from "runs/$SRC" --run-name "$OUT" --total-timesteps "$TOTAL" --checkpoint-every 250000
    "$VPY" scripts/evaluate_checkpoints.py "runs/$OUT" --episodes 100 ;;
  train20m)
    RUN="${RUN:-walk_20m}"; SRC="${SRC:-walk_250k}"; TOTAL="${TOTAL:-20000000}"
    CKPT="${CKPT_EVERY:-500000}"; EVERY="${EVAL_EVERY:-1000000}"; EPS="${EVAL_EPISODES:-20}"; OUT="runs/$RUN"
    EXTRA=(); [ -n "${EVAL_SECONDS:-}" ] && EXTRA+=(--eval-seconds "$EVAL_SECONDS")
    if [ -f "$OUT/train.pid" ] && kill -0 "$(cat "$OUT/train.pid")" 2>/dev/null; then
      echo "$RUN is already running (PID $(cat "$OUT/train.pid")). Use: bash run_mac.sh status $RUN"; exit 1
    fi
    if [ -f "$OUT/continuation_info.json" ]; then
      echo "Resuming $OUT in place from its newest saved state."
      MODE=(--resume-run "$OUT")
    else
      echo "=== short resume test of runs/$SRC (one PPO update, throwaway directory)"
      "$VPY" scripts/continue_training.py --from "runs/$SRC" --test --eval-episodes 2 ${EVAL_SECONDS:+--eval-seconds "$EVAL_SECONDS"}
      MODE=(--from "runs/$SRC" --run-name "$RUN")
    fi
    mkdir -p "$OUT"
    WRAP=(); if command -v caffeinate >/dev/null; then WRAP=(caffeinate -i -m -s); else echo "(caffeinate not found: not macOS)"; fi
    echo "=== $(date) starting: ${MODE[*]} --total-timesteps $TOTAL" >> "$OUT/training.log"
    nohup "${WRAP[@]}" "$VPY" -u scripts/continue_training.py "${MODE[@]}" --total-timesteps "$TOTAL"       --checkpoint-every "$CKPT" --eval-every "$EVERY" --eval-episodes "$EPS" ${EXTRA[@]+"${EXTRA[@]}"} >> "$OUT/training.log" 2>&1 &
    echo $! > "$OUT/caffeinate.pid"
    for _ in $(seq 1 90); do
      sleep 2
      if grep -q "training .* more timesteps" "$OUT/training.log" 2>/dev/null; then break; fi
      if ! kill -0 "$(cat "$OUT/caffeinate.pid")" 2>/dev/null; then echo "Training exited early:"; tail -30 "$OUT/training.log"; exit 1; fi
    done
    tail -25 "$OUT/training.log"
    echo
    echo "Training PID: $(cat "$OUT/train.pid" 2>/dev/null)   (wrapper PID $(cat "$OUT/caffeinate.pid"))"
    echo "Log: $OUT/training.log   Checkpoints: $OUT/checkpoints/   Inspect: bash run_mac.sh status $RUN" ;;
  status)
    RUN="${2:-walk_20m}"; OUT="runs/$RUN"
    if [ -f "$OUT/train.pid" ] && kill -0 "$(cat "$OUT/train.pid")" 2>/dev/null; then echo "RUNNING: PID $(cat "$OUT/train.pid")"; else echo "NOT RUNNING"; fi
    [ -f "$OUT/progress.json" ] && "$VPY" -c "import json;p=json.load(open('$OUT/progress.json'));print(f\"timesteps {p['num_timesteps']:,}/{p['target']:,} ({p['percent']}%), {p['session_steps_per_second']} steps/s, ETA {p['eta_h']} h, updated {p['updated_utc']}\");print('latest checkpoint:',p['latest_checkpoint'],' best walking score:',p['best_walking_score'])"
    ls "$OUT/checkpoints/" 2>/dev/null | grep -E '^blue_bot_[0-9].*\.zip$' | sed 's/^/  /'
    [ -f "$OUT/heldout_inline.jsonl" ] && echo "held-out evaluations:" && "$VPY" -c "
import json
for l in open('$OUT/heldout_inline.jsonl'):
    r=json.loads(l); print(f\"  {r['num_timesteps']:>10,}  score {r['walking_score']:.3f}  survival {r['survival_rate']:.2f}  forward {r['mean_forward_m']:.3f} m  alt steps {r['mean_alternating_steps']:.1f}  slip/fwd {r['stance_slip_per_forward_m']:.2f}  leg-contact eps {r['episodes_with_leg_contact']}\")"
    echo "--- last log lines ($OUT/training.log)"; tail -8 "$OUT/training.log" 2>/dev/null ;;
  stop)
    RUN="${2:-walk_20m}"; OUT="runs/$RUN"
    if [ -f "$OUT/train.pid" ] && kill -0 "$(cat "$OUT/train.pid")" 2>/dev/null; then
      kill -TERM "$(cat "$OUT/train.pid")"; echo "Sent graceful stop to PID $(cat "$OUT/train.pid"); it saves final_model, then exits."
    else echo "$RUN is not running"; fi ;;
  compare)
    "$VPY" scripts/evaluate_checkpoints.py "runs/${2:-walk_250k_to_3000k}" --episodes 100 ;;
  *)
    sed -n '2,19p' "$0" ;;
esac
