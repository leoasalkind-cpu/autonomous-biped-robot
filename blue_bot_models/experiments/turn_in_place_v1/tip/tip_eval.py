#!/usr/bin/env python3
"""turn_in_place_v1 evaluation (SIMULATION ONLY). Left and right separately, matched (cell, seed) pairs, frozen criteria.

    .venv/bin/python experiments/turn_in_place_v1/tip/tip_eval.py --tag final_baseline --seeds TIP_FINAL --n 20 --angles 15 45 90
    .venv/bin/python experiments/turn_in_place_v1/tip/tip_eval.py --tag sel_ckpt --seeds TIP_SELECT --n 6 --angles 15 --policy <ckpt.zip>
-> results/<tag>/rows_<A>.json, summary.json (+ a printed table). TIP_FINAL is reserved for final evaluations.
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
EXP = HERE.parent
sys.path.insert(0, str(HERE))
import tip_criteria as TC  # noqa: E402
import tip_scenarios as SC  # noqa: E402


def table(res):
    lines = [f"angle {res['angle_deg']:.0f} deg  (excluded not-standable: {res['excluded_not_standable']}, errors: {res['errors']})",
             f"  {'criterion':24s} {'left':>10s} {'right':>10s}  {'limit':>8s}"]
    for k in res['left']:
        if k.startswith('_'):
            continue
        L, R = res['left'][k], res['right'][k]
        f = lambda v: f"{v['value']:.3g}{'' if v['pass'] else ' X'}"
        lines.append(f"  {k:24s} {f(L):>10s} {f(R):>10s}  {L['limit']:>8.3g}")
    lines.append(f"  n: left {res['left']['_n']}, right {res['right']['_n']}; T1-T6 left {'PASS' if res['left']['_pass_T1_T6'] else 'FAIL'}, "
                 f"right {'PASS' if res['right']['_pass_T1_T6'] else 'FAIL'}; T8 symmetry {res['T8_symmetry']['value']:.2f} deg "
                 f"{'PASS' if res['T8_symmetry']['pass'] else 'FAIL'}" + (f"; T7 commands {res['T7_commands']['value']:.2f} "
                 f"({'PASS' if res['T7_commands']['pass'] else 'FAIL'})" if 'T7_commands' in res else ''))
    return '\n'.join(lines)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--tag', required=True)
    ap.add_argument('--seeds', default='TIP_DEV')
    ap.add_argument('--n', type=int, default=6)
    ap.add_argument('--offset', type=int, default=0)
    ap.add_argument('--angles', type=float, nargs='+', default=[15.0])
    ap.add_argument('--n-commands', type=int, default=5, help='turn_commands episodes per cell (first angle only)')
    ap.add_argument('--policy', default=None)
    ap.add_argument('--workers', type=int, default=7)
    a = ap.parse_args()
    TC.check_frozen()
    out = EXP / 'results' / a.tag
    out.mkdir(parents=True, exist_ok=True)
    summary = {'tag': a.tag, 'seeds': a.seeds, 'n_per_cell': a.n, 'offset': a.offset, 'policy': a.policy,
               'started': time.strftime('%Y-%m-%d %H:%M:%S'), 'results': {}}
    for i, A in enumerate(a.angles):
        tasks = SC.matched_tasks(a.seeds, a.n, A, offset=a.offset, turn_policy=a.policy)
        if i == 0 and a.n_commands > 0:
            tasks += SC.matched_tasks(a.seeds, a.n_commands, A, scenario='turn_commands', offset=a.offset + 500, turn_policy=a.policy)
        t0 = time.time()
        rows = SC.run_many(tasks, a.workers, label=f'{a.tag} {A:.0f} deg')
        bad = [r for r in rows if 'error' in r]
        if bad:
            print(bad[0]['tb'])
        res = TC.evaluate(rows, A)
        res['wall_s'] = time.time() - t0
        summary['results'][f'{A:.0f}'] = res
        (out / f'rows_{A:.0f}.json').write_text(json.dumps(rows, indent=0, default=float))
        print(table(res), flush=True)
    summary['finished'] = time.strftime('%Y-%m-%d %H:%M:%S')
    (out / 'summary.json').write_text(json.dumps(summary, indent=1, default=float))


if __name__ == '__main__':
    main()
