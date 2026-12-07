#!/usr/bin/env python3
"""READ-ONLY progress of a running (or finished) goal training run: completion %, ETA, latest checkpoint evaluations.
Reads the log, checkpoint_info.json and progress.csv; never touches the training process.

    .venv/bin/python scripts/v2_progress.py runs_v2/walk_v2_goal2_5m             # completion % + ETA
    .venv/bin/python scripts/v2_progress.py runs_v2/walk_v2_goal2_5m --evals     # + checkpoint evaluation table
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
    ap.add_argument('--target', type=int, default=5_000_000, help='new timesteps of this run')
    ap.add_argument('--evals', action='store_true')
    ap.add_argument('--last', type=int, default=8, help='checkpoint rows to show')
    a = ap.parse_args()
    run = Path(a.run)
    log = run.parent / f'{run.name}.log'
    info = json.loads((run / 'checkpoint_info.json').read_text()) if (run / 'checkpoint_info.json').exists() else {}
    start = info.get('resumed_from_total_timesteps')
    total = elapsed = None
    if log.exists():
        text = log.read_text(errors='ignore')
        t = re.findall(r'total_timesteps\s*\|\s*(\d+)', text)
        e = re.findall(r'time_elapsed\s*\|\s*(\d+)', text)
        total = int(t[-1]) if t else None
        elapsed = int(e[-1]) if e else None
        done = 'saved ' + str(run.resolve()) in text or f'saved {run}' in text
    else:
        done = False
    if start is None or total is None:
        print(f'{run.name}: no progress yet (log {log} {"found" if log.exists() else "missing"})')
    else:
        new = total - start
        pct = 100.0 * min(new / a.target, 1.0)
        eta = (a.target - new) / max(new, 1) * elapsed if elapsed else None
        age = time.time() - log.stat().st_mtime
        print(f'{run.name}: {new:,} / {a.target:,} new steps ({pct:5.1f} %), cumulative {total:,}; elapsed '
              f'{(elapsed or 0) / 60:5.1f} min' + (f', ETA {eta / 60:5.1f} min' if eta and not done else '')
              + (' - FINISHED' if done else f'; log updated {age:.0f} s ago'))
        if (run / 'best_goal_policy' / 'selection.json').exists():
            s = json.loads((run / 'best_goal_policy' / 'selection.json').read_text())
            print(f'best checkpoint selected: {s["winner"]} (new {s["new_steps"]:,}, total {s["total_steps"]:,})')
    if a.evals and (run / 'progress.csv').exists():
        rows = list(csv.DictReader(open(run / 'progress.csv')))[-a.last:]
        print(f'{"checkpoint":18s} {"total":>11s} {"mix":>4s} {"phys":>4s} | randomized ok/unsafe: {"0.25":>9s} {"0.5":>9s} {"1.0":>9s} '
              f'| backfall {"1.0":>9s} | 1 m: {"final d":>7s} {"|lat|":>6s} {"head":>5s} {"alt/s":>5s} {"clr":>5s}')
        f = lambda r, k: float(r.get(k) or 'nan')
        for r in rows:
            cell = lambda k: f'{f(r, k + "_success"):.2f}/{f(r, k + "_unsafe"):.2f}'
            print(f'{r["checkpoint"]:18s} {int(r["total_steps"]):>11,} {f(r, "mix_c_mean"):4.2f} {f(r, "physics_level_mean"):4.2f} | '
                  f'{"":21s}{cell("randomized_0.25"):>9s} {cell("randomized_0.5"):>9s} {cell("randomized_1.0"):>9s} | '
                  f'{"":9s}{cell("backfall_1.0"):>9s} |      {f(r, "rand1m_final_distance_m"):7.3f} {f(r, "rand1m_abs_lateral_m"):6.3f} '
                  f'{f(r, "rand1m_heading_dev_deg"):5.1f} {f(r, "rand1m_alt_per_s"):5.2f} {f(r, "rand1m_clear_mm"):5.1f}')


if __name__ == '__main__':
    main()
