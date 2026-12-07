#!/usr/bin/env python3
"""Goal V4 progress monitor (read-only; safe to run while training). Prints the quick-gate learning curve, the large
evaluations with the rolling BEST, PPO health, safety and the latest adaptive-budget decisions.

    .venv/bin/python scripts/v4_monitor.py runs_v2/walk_v4_human_gait_30m            # once
    .venv/bin/python scripts/v4_monitor.py runs_v2/walk_v4_human_gait_30m --every 300  # refresh every 5 min
    /opt/anaconda3/bin/python scripts/v4_plot.py curves runs_v2/walk_v4_human_gait_30m  # PNG learning curves
    .venv/bin/tensorboard --logdir runs_v2/walk_v4_human_gait_30m                      # every reward term (v2/rew, v2/pen), v4/*, quick/*, big/*, train/*
"""
import argparse
import csv
import json
import math
import statistics
import time
from pathlib import Path


def rows(p):
    return list(csv.DictReader(open(p))) if p.exists() else []


def fl(x):
    try:
        return float(x)
    except (TypeError, ValueError):
        return float('nan')


def show(run):
    st = json.loads((run / 'adaptive_state.json').read_text()) if (run / 'adaptive_state.json').exists() else {}
    q, b, h = rows(run / 'progress.csv'), rows(run / 'big_evals.csv'), rows(run / 'ppo_health.csv')
    print(f'\n==== {run.name}  {time.strftime("%H:%M:%S")} ====')
    if st:
        best = st.get('best', {})
        print(f'level {st.get("level", 0):.2f} | allowed until {st.get("allowed_end", 0):,} new steps (cap {st.get("params", {}).get("cap", 0):,}) | '
              f'BEST {best.get("name")} score {best.get("score", 0):+.2f} at {best.get("new_steps", 0):,}'
              + (f' | STOPPED: {st["stopped"]["reason"]}' if st.get('stopped') else ''))
    print(f'\nquick protected gate ({len(q)} checkpoints; last 12):')
    print(f'{"checkpoint":18s} {"pass":5s} {"lvl":>4s} {"1m ok":>5s} {"unsafe":>6s} {"roll":>5s} {"(V2)":>5s} {"backpk":>6s} {"fwd/lat":>7s} {"(V2)":>5s} '
          f'{"step mm":>7s} {"slip":>5s} {"alt/s":>5s} {"clear":>5s} {"lim":>4s}')
    for r in q[-12:]:
        print(f'{r["checkpoint"]:18s} {r["pass"][:5]:5s} {fl(r["level_used"]):4.2f} {fl(r["goal1m_success"]):5.2f} {fl(r["goal1m_unsafe"]):6.2f} '
              f'{fl(r["roll_rms_deg"]):5.2f} {fl(r["v2_roll_rms_deg"]):5.2f} {fl(r["pitch_back_peak_deg"]):6.2f} {fl(r["fwd_lat_ratio"]):7.2f} '
              f'{fl(r["v2_fwd_lat_ratio"]):5.2f} {fl(r["step_len_mm"]):7.1f} {fl(r["slip_per_forward"]):5.2f} {fl(r["alt_per_s"]):5.2f} '
              f'{fl(r["clear_mm"]):5.1f} {fl(r["lim_episodes"]):4.2f}' + ('' if r['pass'] == 'True' else f'  <- {r["failures"][:90]}'))
    if b:
        print(f'\nlarge evaluations ({len(b)}): score vs Goal V2 x1.15 (0 = equal), rolling best')
        print(f'{"checkpoint":18s} {"elig":5s} {"score":>6s} {"+-":>5s} {"best":>18s} {"1m ok":>5s} {"roll":>5s} {"backpk":>6s} {"fwd/lat":>7s} {"step":>5s} {"gains":s}')
        for r in b:
            print(f'{r["checkpoint"]:18s} {r["eligible"][:5]:5s} {fl(r["score"]):+6.2f} {fl(r["score_se"]):5.2f} {r["best"]:>18s} {fl(r["success"]):5.2f} '
                  f'{fl(r["roll_rms_deg"]):5.2f} {fl(r["pitch_back_peak_deg"]):6.2f} {fl(r["fwd_lat_ratio"]):7.2f} {fl(r["step_len_mm"]):5.1f} '
                  f'{r["gains"]}' + (' NEW BEST' if r['new_best'] == 'True' else ''))
    if h:
        kl = [fl(r['approx_kl']) for r in h[-50:]]
        ev = [fl(r['explained_variance']) for r in h[-50:]]
        kl = [x for x in kl if math.isfinite(x)]
        print(f'\nPPO health (last {len(kl)} updates): approx_kl median {statistics.median(kl) if kl else float("nan"):.4f} '
              f'(target 0.01; stop if median > 0.08), max {max(kl) if kl else float("nan"):.3f}; explained variance median '
              f'{statistics.median(ev) if ev else float("nan"):.2f}')
    log = run / 'decisions.log'
    if log.exists():
        print('\nlatest decisions:')
        for line in log.read_text().splitlines()[-6:]:
            print('  ' + line)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('run')
    ap.add_argument('--every', type=int, help='refresh period in seconds')
    a = ap.parse_args()
    while True:
        show(Path(a.run))
        if not a.every:
            break
        time.sleep(a.every)


if __name__ == '__main__':
    main()
