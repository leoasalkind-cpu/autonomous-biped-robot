#!/usr/bin/env python3
"""V60.7-9 measurements (SIMULATION ONLY): w6000k checkpoint_6000k deterministic in its V60 env (V50 env + its V19 straight terms),
13 deg stop OFF (full walks; measurement only):
  * gait reference: friction level 0 (parquet), 16 walks -> results/gait_ref_w6000k.json (median step, toe lift per foot, torso height)
  * reward scale: |return| per gait cycle on friction 8 (8 walks) vs the v50_8 env's 3.63 (pitch_v60_20261212/results/scale_v60.json)
    -> results/scale_v60w.json ratio_w_over_v50 (sizes the pitch / gait / barrier costs like V60)."""
import json
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
EXP = HERE.parent
sys.path.insert(0, str(HERE))


def one(args):
    kind, seed, lvl = args
    import torch as th
    th.set_num_threads(1)
    import v60 as V
    import common132  # noqa: F401
    import common13 as C13
    from stable_baselines3 import PPO
    V5 = V.V5
    V5.L.C3.install_1839()
    V5.TILT['limit_deg'] = 99.0
    env = V5._cls()(V.cfg_d('v60_7_pitch_6_13'), lvl, None, False)
    env.rank = 0
    C13.push_state(env)
    m = PPO.load(str(V.FAM['w6000k']['start']) + '.zip', device='cpu')
    o, _ = env.reset(seed=seed)
    R = 0.0
    while True:
        a, _ = m.predict(o, deterministic=True)
        o, r, term, trunc, info = env.step(a)
        R += float(r)
        if term or trunc:
            break
    ln = info['line']
    cy = [c for c in env.G['cyc'] if c['t'] >= V5.GAIT['start_s']]
    return {'kind': kind, 'seed': seed, 'stop': ln.get('stop'), 't': ln.get('t'), 'dist_m': ln.get('dist_m'), 'R': R, 'n_cyc': len(env.G['cyc']),
            'tilt_max': ln['v50']['tilt_max'], 'cyc': cy}


def main():
    import multiprocessing as mp
    T = [('ref', 62900000 + i, 0) for i in range(16)] + [('scale', 62910000 + i, 8) for i in range(8)]
    t0 = time.time()
    with mp.get_context('spawn').Pool(8) as p:
        R = p.map(one, T, chunksize=1)
    print(f'{len(R)} walks in {time.time() - t0:.0f} s')
    C = [c for r in R if r['kind'] == 'ref' for c in r['cyc']]
    ref = {'step_m': float(np.median([c['step_m'] for c in C])),
           'lift_m': [float(np.median([c['lift_m'][f] for c in C if c['lift_m'][f] is not None])) for f in (0, 1)],
           'z_m': float(np.median([c['z_m'] for c in C if c['z_m'] is not None])), 'n_cycles': len(C),
           'walks': [{k: r[k] for k in ('seed', 'stop', 't', 'dist_m', 'tilt_max')} for r in R if r['kind'] == 'ref']}
    (HERE / 'results' / 'gait_ref_w6000k.json').write_text(json.dumps(ref, indent=1))
    X = [r for r in R if r['kind'] == 'scale']
    Xc = [r for r in X if not r['stop'] or r['stop'] == 'ended'] or X
    v50 = json.loads((EXP / 'pitch_v60_20261212/results/scale_v60.json').read_text())['v50']['per_cycle_abs_median']
    w = float(np.median([abs(r['R']) / max(r['n_cyc'], 1) for r in Xc]))
    sc = {'w6000k': {'per_cycle_abs_median': w, 'n_completed': len(Xc), 'completed': float(np.mean([not r['stop'] or r['stop'] == 'ended' for r in X]))},
          'v50_per_cycle_abs_median': v50, 'ratio_w_over_v50': max(1.0, w / v50)}
    (HERE / 'results' / 'scale_v60w.json').write_text(json.dumps(sc, indent=1))
    print(json.dumps({'gait_ref_w6000k': {k: ref[k] for k in ('step_m', 'lift_m', 'z_m', 'n_cycles')}, 'scale': sc}, indent=1))


if __name__ == '__main__':
    main()
