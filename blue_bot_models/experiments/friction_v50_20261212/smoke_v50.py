#!/usr/bin/env python3
"""V50 smoke + gait reference (SIMULATION ONLY).
  smoke_v50.py ref    parent deterministic, level 0 (parquet), 20 walks of 30 s -> results/gait_ref.json (medians of the per-cycle gait)
  smoke_v50.py probe  parent deterministic on levels 4 / 6 / 8 / 10 (12 walks each) with the gait lock on -> tilt13 rate, gait cost, stops"""
import json
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))


def one(args):
    lvl, seed, gait_on = args
    import v50 as V
    import torch as th
    th.set_num_threads(1)
    import common132  # noqa: F401
    import common13 as C13
    from stable_baselines3 import PPO
    V.L.C3.install_1839()
    ref = V.gait_ref() if gait_on else None
    env = V._cls()(V.cfg_d(), lvl, ref, gait_on)
    env.rank = 0
    C13.push_state(env)
    m = PPO.load(str(V.PARENT) + '.zip', device='cpu')
    o, _ = env.reset(seed=seed)
    R = 0.0
    while True:
        a, _ = m.predict(o, deterministic=True)
        o, r, term, trunc, info = env.step(a)
        R += r
        if term or trunc:
            break
    ln = info['line']
    cy = env.G['cyc']
    return {'lvl': lvl, 'seed': seed, 'stop': ln.get('stop'), 't': ln.get('t'), 'dist_m': ln.get('dist_m'), 'R': R, **ln['v50'],
            'cyc': [c for c in cy if c['t'] >= V.GAIT['start_s']]}


def main():
    import multiprocessing as mp
    mode = sys.argv[1]
    import v50 as V
    if mode == 'ref':
        T = [(0, 50900000 + i, False) for i in range(20)]
    else:
        T = [(lv, 50910000 + i, True) for lv in (0, 4, 6, 8, 10) for i in range(12)]
    t0 = time.time()
    with mp.get_context('spawn').Pool(10) as p:
        R = p.map(one, T, chunksize=1)
    print(f'{len(R)} walks in {time.time() - t0:.0f} s')
    if mode == 'ref':
        C = [c for r in R for c in r['cyc']]
        ref = {'step_m': float(np.median([c['step_m'] for c in C])),
               'lift_m': [float(np.median([c['lift_m'][f] for c in C if c['lift_m'][f] is not None])) for f in (0, 1)],
               'z_m': float(np.median([c['z_m'] for c in C if c['z_m'] is not None])),
               'n_walks': len(R), 'n_cycles': len(C), 'stops': [r['stop'] for r in R if r['stop'] and r['stop'] != 'ended'],
               'tilt13_walks': sum(bool(r['tilt13']) for r in R), 'source': f'{V.PARENT_LABEL} deterministic, level 0 (parquet), seeds 50900000+',
               'spread': {'step_m_p10_p90': np.percentile([c['step_m'] for c in C], [10, 90]).tolist(),
                          'lift_L_p10_p90': np.percentile([c['lift_m'][0] for c in C if c['lift_m'][0] is not None], [10, 90]).tolist(),
                          'z_p10_p90': np.percentile([c['z_m'] for c in C if c['z_m'] is not None], [10, 90]).tolist()}}
        (V.RES / 'gait_ref.json').write_text(json.dumps(ref, indent=1))
        print(json.dumps(ref, indent=1))
    else:
        out = {}
        for lv in (0, 4, 6, 8, 10):
            X = [r for r in R if r['lvl'] == lv]
            out[lv] = {'stops': [r['stop'] for r in X if r['stop'] and r['stop'] != 'ended'], 'tilt13': sum(bool(r['tilt13']) for r in X),
                       'dist_m': float(np.mean([r['dist_m'] for r in X])), 'tilt_max_med': float(np.median([r['tilt_max'] for r in X])),
                       'cost_gait_per_walk': float(np.mean([r['cost_gait'] for r in X])), 'cost_barrier': float(np.mean([r['cost_barrier'] for r in X])),
                       'step_mm': 1000 * float(np.median([r['step_m'] for r in X if r['step_m'] is not None])),
                       'lift_mm': [1000 * float(np.median([r['lift_m'][f] for r in X if r['lift_m'][f] is not None])) for f in (0, 1)],
                       'z_mm': 1000 * float(np.median([r['z_m'] for r in X if r['z_m'] is not None])), 'R_mean': float(np.mean([r['R'] for r in X])),
                       'pitch_max': sorted(round(r['pitch_est_max'], 1) for r in X), 'roll_max': sorted(round(r['roll_max'], 1) for r in X),
                       'stop_t': sorted(round(r['t'], 1) for r in X if r['stop'] and r['stop'] != 'ended')}
            print(lv, json.dumps(out[lv]))
        (V.RES / 'probe_parent.json').write_text(json.dumps(out, indent=1))


if __name__ == '__main__':
    main()
