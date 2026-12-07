#!/usr/bin/env python3
"""READ-ONLY progress of a Goal V3 run: % of the NEW-step budget, elapsed time, ETA, last checkpoint evaluations vs Goal V2.
Reads runs_v2/<run>.log, checkpoint_info.json and progress.csv; never touches the training process.

    .venv/bin/python scripts/v3_progress.py runs_v2/walk_v2_goal3_25m
    .venv/bin/python scripts/v3_progress.py runs_v2/walk_v2_goal3_25m --evals [--last 10]
"""
import argparse
import csv
import json
import re
import time
from pathlib import Path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('run')
    ap.add_argument('--evals', action='store_true')
    ap.add_argument('--last', type=int, default=10)
    a = ap.parse_args()
    run = Path(a.run)
    log = run.parent / f'{run.name}.log'
    info_p = run / 'checkpoint_info.json'
    if not info_p.exists():
        print(f'{run.name}: not started yet (no checkpoint_info.json; it is written when training starts)')
        return
    info = json.loads(info_p.read_text())
    origin, budget = int(info['budget_origin_total_timesteps']), int(info['budget_new_timesteps'])
    text = log.read_text(errors='ignore') if log.exists() else ''
    tot = [int(x) for x in re.findall(r'total_timesteps\s*\|\s*(\d+)', text)]
    fps = [int(x) for x in re.findall(r'\|\s*fps\s*\|\s*(\d+)', text)]
    el = [int(x) for x in re.findall(r'time_elapsed\s*\|\s*(\d+)', text)]
    total = tot[-1] if tot else origin
    new = total - origin
    pct = 100.0 * min(new / budget, 1.0)
    # elapsed: time_elapsed restarts at each (continued) invocation -> sum the per-invocation maxima
    elapsed, last = 0, 0
    for e in el:
        if e < last:
            elapsed += last
        last = e
    elapsed += last
    rate = fps[-1] if fps else (new / elapsed if elapsed else 0)
    eta = (budget - new) / rate if rate and new < budget else 0
    finished = (run / 'final_model.zip').exists() and new >= budget - 20480
    age = time.time() - log.stat().st_mtime if log.exists() else float('nan')
    h = lambda s: f'{int(s // 3600)}h{int(s % 3600 // 60):02d}m'
    print(f'{run.name}: {new:,} / {budget:,} new steps ({pct:5.1f} %) | cumulative {total:,} (origin {origin:,}) | elapsed {h(elapsed)} | '
          + ('FINISHED' if finished else f'ETA {h(eta)} at {rate} steps/s | log updated {age:.0f} s ago'))
    if (run / 'best_goal_policy' / 'selection.json').exists():
        s = json.loads((run / 'best_goal_policy' / 'selection.json').read_text())
        print(f'best checkpoint: {s["winner"]} (new {s["new_steps"]:,}, total {s["total_steps"]:,})')
    if a.evals and (run / 'progress.csv').exists():
        rows = list(csv.DictReader(open(run / 'progress.csv')))
        f = lambda r, k: float(r.get(k) or 'nan')
        print(f'{"checkpoint":18s} {"new":>11s} {"mix":>4s} {"phys":>4s} | goal ok/unsafe 0.25 / 0.5 / 1.0 m | 1 m backfall | '
              f'vRMSE mm/s | stop cm | after cm | lat mm/s | alt/s | clr')
        show = rows[-a.last:]
        if rows and 'v2_goal_randomized_1.0_success' in rows[0]:
            show = [{**{k[3:]: v for k, v in rows[0].items() if k.startswith('v2_')}, 'checkpoint': 'Goal V2 (baseline)', 'new_steps': '0',
                     'mix_c_mean': 'nan', 'physics_level_mean': 'nan'}] + show
        for r in show:
            c = lambda k: f'{f(r, k + "_success"):.2f}/{f(r, k + "_unsafe"):.2f}'
            print(f'{r["checkpoint"]:18s} {int(r["new_steps"]):>11,} {f(r, "mix_c_mean"):4.2f} {f(r, "physics_level_mean"):4.2f} | '
                  f'{c("goal_randomized_0.25")} {c("goal_randomized_0.5")} {c("goal_randomized_1.0")} | {c("goal_backfall_1.0"):>12s} | '
                  f'{1000 * f(r, "vel_randomized_vel_rmse_moving"):10.1f} | {100 * f(r, "vel_randomized_stop_drift_m"):7.1f} | '
                  f'{100 * f(r, "vel_randomized_travel_after_stop_m"):8.1f} | {f(r, "vel_randomized_lat_rate_mm_s"):8.1f} | '
                  f'{f(r, "vel_randomized_moving_alt_per_s"):5.2f} | {f(r, "vel_randomized_clear_mm"):4.1f}')


if __name__ == '__main__':
    main()
