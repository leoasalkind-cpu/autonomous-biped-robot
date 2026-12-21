#!/usr/bin/env python3
"""MAC ONLY: which start phase gives V122 the best standing start (the robot starts from the home crouch, as on the Pi)?
Simulator with randomization ON (realistic), gyro stop OFF (user 12-17), tilt 30 deg / break stops ON (a fall / hard impact ends a try).
-> results/v122_phase0_sweep.json (best_phase0 = most full 10 s runs, then distance).    sweep_phase0.py [--ckpt v122_52000k]"""
import json
import multiprocessing as mp
import os
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
V120 = HERE.parent
CK = sys.argv[sys.argv.index('--ckpt') + 1] if '--ckpt' in sys.argv else 'v122_52000k'
PHASES = [round(0.05 * i, 2) for i in range(20)]
SEEDS = [8_200_000 + 17 * k for k in range(int(os.environ.get("V122_SWEEP_N", "8")))]


def one(job):
    p, seed = job
    sys.path.insert(0, str(V120)); sys.path.insert(0, str(V120.parent))
    import imit120 as I
    import student_video_v120 as SV
    m, vn, st = SV.load_policy(str(V120 / 'runs' / 'v122' / 'checkpoints' / CK))
    mon = I.make_env(0, seed, rsi=False)()
    e = mon.env
    obs, _ = mon.reset(seed=seed)
    e.set_limits(1e9, float(st.get('v_tgt', 0.434)))
    e.command.phase = p
    obs = e.observe()
    done, info = False, {}
    while not done:
        a, _ = m.predict(vn.normalize_obs(obs[None])[0], deterministic=True)
        obs, r, te, tr, info = mon.step(a)
        done = te or tr
    im = info.get('imit', {})
    return {'phase0': p, 'seed': seed, 'len_s': im.get('len_s'), 'stop': im.get('stop'), 'dist_m': im.get('dist_m'), 'completed': bool(im.get('completed')),
            'v': im.get('v')}


if __name__ == '__main__':
    jobs = [(p, s) for p in PHASES for s in SEEDS]
    with mp.get_context('spawn').Pool(5) as pool:
        R = pool.map(one, jobs)
    by = {}
    for p in PHASES:
        rr = [r for r in R if r['phase0'] == p]
        by[p] = {'full': sum(r['completed'] for r in rr), 'n': len(rr), 'mean_len_s': float(np.mean([r['len_s'] for r in rr])),
                 'mean_dist_m': float(np.mean([r['dist_m'] for r in rr])),
                 'stops': {s: sum(1 for r in rr if r['stop'] == s) for s in set(r['stop'] for r in rr)}}
    best = max(PHASES, key=lambda p: (by[p]['full'], by[p]['mean_dist_m']))
    out = {'ckpt': CK, 'best_phase0': best, 'by_phase0': {str(k): v for k, v in by.items()}, 'runs': R,
           'setup': 'standing start, randomization on, gyro stop off, tilt 30 / break on, 10 s'}
    (V120 / 'results' / 'v122_phase0_sweep.json').write_text(json.dumps(out, indent=1, default=str))
    for p in PHASES:
        b = by[p]
        print(f"phase0 {p:.2f}: full {b['full']}/{b['n']}, mean {b['mean_len_s']:.1f} s, {100 * b['mean_dist_m']:.0f} cm, stops {b['stops']}")
    print('BEST', best)
