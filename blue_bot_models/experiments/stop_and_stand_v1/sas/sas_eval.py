#!/usr/bin/env python3
"""stop_and_stand_v1 evaluation driver (SIMULATION ONLY).

    .venv/bin/python sas_eval.py run   --set SAS_DEV   --n 6  --params P.json --tag dev_x     # any seed set, any parameters
    .venv/bin/python sas_eval.py final --params results/baseline_params.json --n 20 --tag final_baseline   # FINAL seeds (reserved)
Seed sets (sas_sim.SEEDS, never used before in this project): SAS_DEV 12.1M (calibration / tuning), SAS_SELECT 12.3M (matched
candidate comparison), SAS_FINAL 12.6M (final evaluation only), SAS_TRAIN 12.9M (PPO pilot episodes only).
Writes results/<tag>/rows.json (one row per episode), summary.json (criteria + tables).
"""
import argparse
import hashlib
import json
import math
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
EXP = HERE.parent
sys.path.insert(0, str(HERE))
import sas_criteria as K  # noqa: E402
import sas_scenarios as SC  # noqa: E402


def check_criteria_frozen():
    f = json.loads((EXP / 'results' / 'PASS_CRITERIA.json').read_text())
    if f['criteria'] != K.CRITERIA:
        raise SystemExit('sas_criteria.CRITERIA differs from the frozen results/PASS_CRITERIA.json - refusing to evaluate')
    return f


def table(rows):
    """per scenario x cell: n, unsafe before / after the stop request, key metrics (sim-only)."""
    out = defaultdict(dict)
    keys = ('travel_after_stop_m', 'goal_err_m', 'lateral_err_m', 'settle_s', 'drift_m', 'foot_slide_m', 'both_loaded_frac',
            'pitch_change_deg', 'roll_change_deg', 'knee_asym_deg', 'odo_err_m')
    by = defaultdict(list)
    for r in rows:
        by[(r['scenario'], r['cell'])].append(r)
        by[(r['scenario'], 'ALL')].append(r)
    for (sc, c), rs in sorted(by.items()):
        d = {'n': len(rs), 'unsafe_before_stop': sum(r['unsafe_before_stop'] for r in rs),
             'unsafe_after_stop': sum(r['unsafe_after_stop'] for r in rs),
             'reasons': sorted({r['unsafe_reason'] for r in rs if r['unsafe_reason']}),
             'standing_reported': sum(r['settle_s'] is not None for r in rs)}
        for k in keys:
            v = [r[k] for r in rs if r.get(k) is not None and isinstance(r[k], (int, float)) and math.isfinite(r[k])]
            if v:
                d[k] = {'mean': float(np.mean(v)), 'p95': float(np.percentile(np.abs(v) if k.endswith('err_m') else v, 95)),
                        'max': float(np.max(np.abs(v) if k.endswith('err_m') else v)), 'min': float(np.min(v))}
        if sc == 'repeat_restart':
            d['restart_ok'] = sum(r['restart_ok'] for r in rs)
        d['stayed_standing'] = sum(r['stayed_standing'] for r in rs)
        out[sc][c] = d
    return out


def run(set_name, n, params, tag, workers, cells=None, scenarios=None, stand_policy=None, offset=0, long_hold_s=SC.LONG_HOLD_S):
    out = EXP / 'results' / tag
    if out.exists() and (out / 'rows.json').exists():
        raise SystemExit(f'{out} already has results (never overwritten)')
    out.mkdir(parents=True, exist_ok=True)
    tasks = SC.tasks_for(set_name, n, cells, scenarios, params=params, stand_policy=stand_policy, offset=offset, long_hold_s=long_hold_s)
    t0 = time.time()
    rows = SC.run_many(tasks, workers, label=tag)
    el = time.time() - t0
    errs = [r for r in rows if 'error' in r]
    if errs:
        (out / 'errors.json').write_text(json.dumps(errs, indent=1))
        raise SystemExit(f'{len(errs)} episodes raised errors, see {out / "errors.json"}: {errs[0]["tb"][-800:]}')
    sim_s = sum(r['episode_s'] for r in rows)
    all_rows = rows
    rows = [r for r in all_rows if r['standable']]          # population rule (V06 reviews' standable_only): the robot could not
    excluded = len(all_rows) - len(rows)                    # even stand in its home pose before walking -> not scored
    crit, ok = K.evaluate(rows)
    summ = {'tag': tag, 'seed_set': set_name, 'n_per_cell': n, 'offset': offset, 'cells': cells or SC.SIM.CELLS,
            'scenarios': scenarios or SC.SCENARIOS, 'params': params, 'stand_policy': stand_policy, 'episodes': len(rows), 'excluded_not_standable': excluded,
            'walker_failures_before_stop': sum(r['unsafe_before_stop'] for r in rows),
            'wall_s': el, 'sim_s': sim_s, 'sim_speedup': sim_s / el, 'criteria_pass': ok, 'criteria': crit, 'table': table(rows),
            'criteria_file_sha256': hashlib.sha256((EXP / 'results' / 'PASS_CRITERIA.json').read_bytes()).hexdigest()}
    (out / 'rows.json').write_text(json.dumps(all_rows, indent=0, default=float))
    (out / 'summary.json').write_text(json.dumps(summ, indent=1, default=float))
    print_summary(summ)
    return rows, summ


def print_summary(s):
    print(f"\n== {s['tag']} ({s['seed_set']}, {s['episodes']} episodes, {s['wall_s']:.0f} s wall, sim x{s['sim_speedup']:.1f}) "
          f"criteria {'PASS' if s['criteria_pass'] else 'FAIL'} | excluded (not standable) {s['excluded_not_standable']}, walker failures before "
          f"any stop request {s['walker_failures_before_stop']}")
    for k, v in s['criteria'].items():
        print(f"  [{'ok ' if v['pass'] else 'BAD'}] {k}: {v['value']:.4g} ({v['kind']} {v['limit']})")
    for sc, by in s['table'].items():
        a = by['ALL']
        g = lambda k, f='p95': a.get(k, {}).get(f, float('nan'))
        print(f"  {sc:15s} n {a['n']:4d} unsafe pre {a['unsafe_before_stop']:3d} post {a['unsafe_after_stop']:3d} {a['reasons']} | stand "
              f"{a['standing_reported']} | travel mean {1000 * g('travel_after_stop_m', 'mean'):5.1f} p95 {1000 * g('travel_after_stop_m'):5.1f} mm | "
              f"goal|err| p95 {1000 * g('goal_err_m'):5.1f} | settle p95 {g('settle_s'):.2f} max {g('settle_s', 'max'):.2f} | drift p95 "
              f"{1000 * g('drift_m'):5.1f} max {1000 * g('drift_m', 'max'):5.1f} mm | slide max {1000 * g('foot_slide_m', 'max'):4.1f} | "
              f"both {g('both_loaded_frac', 'min'):.3f} | tilt p {g('pitch_change_deg', 'mean'):+.2f} r {g('roll_change_deg', 'mean'):+.2f} | knee "
              f"{g('knee_asym_deg', 'max'):.2f}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('mode', choices=('run', 'final'))
    ap.add_argument('--set', default='SAS_DEV')
    ap.add_argument('--n', type=int, default=6)
    ap.add_argument('--params', default=None)
    ap.add_argument('--stand-policy', default=None)
    ap.add_argument('--tag', required=True)
    ap.add_argument('--workers', type=int, default=7)
    ap.add_argument('--cells', default=None)
    ap.add_argument('--scenarios', default=None)
    ap.add_argument('--offset', type=int, default=0)
    ap.add_argument('--long-hold', type=float, default=SC.LONG_HOLD_S)
    a = ap.parse_args()
    check_criteria_frozen()
    params = json.loads(Path(a.params).read_text())['params'] if a.params else None
    set_name = 'SAS_FINAL' if a.mode == 'final' else a.set
    run(set_name, a.n, params, a.tag, a.workers, a.cells.split(',') if a.cells else None,
        a.scenarios.split(',') if a.scenarios else None, a.stand_policy, a.offset, a.long_hold)


if __name__ == '__main__':
    main()
