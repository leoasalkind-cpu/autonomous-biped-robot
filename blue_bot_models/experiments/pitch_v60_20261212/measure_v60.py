#!/usr/bin/env python3
"""V60 measurements before training (SIMULATION ONLY), deterministic walks, 13 deg stop OFF (full walks; measurement only):
  * v41.2 gait reference: v41.2 ln_40800k in ITS OWN training env (line.cfg_d CL straight 30 s, VLine mode 'foot' with the v41.2 weights at
    its final wd 5.0 and pitch k 0.536, nominal robot), friction level 0 (parquet), 16 walks -> results/gait_ref_v41p2.json (median step
    length, toe lift per foot, torso height over the cycles after 2 s; same rule as friction_v50 smoke_v50.py ref)
  * reward scale per gait cycle (median |walk return| / cycles) of the two families in their own envs on friction 8, 8 walks each:
    v50_8 in the V50 env (gait bands k 3) and v41.2 in its line env (weak hip-roll robots as trained) -> results/scale_v60.json;
    the ratio sizes the v41.2 arms' pitch / gait / barrier costs so "heavy" means the same share of the reward in both families.
    measure_v60.py"""
import json
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
EXP = HERE.parent
sys.path.insert(0, str(HERE))
V41 = EXP / 'v13_line_20261209/runs/v41.2/checkpoints/ln_40800k'
RUNW = HERE / 'results' / 'measure_run'


def one(args):
    kind, seed, lvl = args
    import torch as th
    th.set_num_threads(1)
    sys.path.insert(0, str(EXP / 'lock_v52_20261212'))
    import v60 as V
    import v52 as V52
    import common132  # noqa: F401
    import common13 as C13
    from stable_baselines3 import PPO
    V5 = V.V5
    V5.L.C3.install_1839()
    V5.TILT['limit_deg'] = 99.0                                          # measurement only: no 13 deg stop (full walks)
    if kind == 'v50':
        V5.GAIT['k'] = 3.0
        env = V5._cls()(V5.cfg_d(), lvl, V5.gait_ref(), True)
        zipf = str(V.START) + '.zip'
    else:
        env = V5._cls()(V5.L.cfg_d(30.0), lvl, None, False)
        W = V52.line_W(RUNW)
        W['pitch_file'] = str(RUNW / 'pitch.json')
        env.mode, env.W, env.hw = 'foot', W, (V52.HW if kind == 'v41' else None)
        zipf = str(V41) + '.zip'
    env.rank = 0
    C13.push_state(env)
    m = PPO.load(zipf, device='cpu')
    o, _ = env.reset(seed=seed)
    R, n = 0.0, 0
    while True:
        a, _ = m.predict(o, deterministic=True)
        o, r, term, trunc, info = env.step(a)
        R += float(r)
        n += 1
        if term or trunc:
            break
    ln = info['line']
    cy = [c for c in env.G['cyc'] if c['t'] >= V5.GAIT['start_s']]
    return {'kind': kind, 'seed': seed, 'stop': ln.get('stop'), 't': ln.get('t'), 'dist_m': ln.get('dist_m'), 'R': R, 'n_cyc': len(env.G['cyc']),
            'tilt_max': ln['v50']['tilt_max'], 'cyc': cy}


def main():
    import multiprocessing as mp
    RUNW.mkdir(parents=True, exist_ok=True)
    (RUNW / 'dir_weight.json').write_text(json.dumps({'wd': 5.0}))
    (RUNW / 'pitch.json').write_text(json.dumps({'k': 0.536}))
    T = [('v41ref', 60900000 + i, 0) for i in range(16)] + [('v41', 60910000 + i, 8) for i in range(8)] + [('v50', 60920000 + i, 8) for i in range(8)]
    t0 = time.time()
    with mp.get_context('spawn').Pool(10) as p:
        R = p.map(one, T, chunksize=1)
    print(f'{len(R)} walks in {time.time() - t0:.0f} s')
    C = [c for r in R if r['kind'] == 'v41ref' for c in r['cyc']]
    ref = {'step_m': float(np.median([c['step_m'] for c in C])),
           'lift_m': [float(np.median([c['lift_m'][f] for c in C if c['lift_m'][f] is not None])) for f in (0, 1)],
           'z_m': float(np.median([c['z_m'] for c in C if c['z_m'] is not None])), 'n_cycles': len(C),
           'walks': [{k: r[k] for k in ('seed', 'stop', 't', 'dist_m', 'tilt_max')} for r in R if r['kind'] == 'v41ref'],
           'model': str(V41), 'env': 'line.cfg_d(30) CL straight, VLine foot v41.2 wd 5.0, pitch k 0.536, nominal robot, friction level 0'}
    (HERE / 'results' / 'gait_ref_v41p2.json').write_text(json.dumps(ref, indent=1))
    sc = {}
    for kind in ('v50', 'v41'):
        X = [r for r in R if r['kind'] == kind]
        Xc = [r for r in X if not r['stop'] or r['stop'] == 'ended'] or X
        sc[kind] = {'per_cycle_abs_median': float(np.median([abs(r['R']) / max(r['n_cyc'], 1) for r in Xc])), 'n_completed': len(Xc),
                    'return_median': float(np.median([r['R'] for r in X])), 'completed': float(np.mean([not r['stop'] or r['stop'] == 'ended' for r in X])),
                    'dist_m': float(np.mean([r['dist_m'] for r in X]))}
    sc['ratio_v41_over_v50'] = sc['v41']['per_cycle_abs_median'] / max(sc['v50']['per_cycle_abs_median'], 1e-6)
    (HERE / 'results' / 'scale_v60.json').write_text(json.dumps(sc, indent=1))
    print(json.dumps({'gait_ref_v41p2': {k: ref[k] for k in ('step_m', 'lift_m', 'z_m', 'n_cycles')}, 'scale': sc}, indent=1))


if __name__ == '__main__':
    main()
