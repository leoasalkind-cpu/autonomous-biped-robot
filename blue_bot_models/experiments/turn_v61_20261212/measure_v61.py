#!/usr/bin/env python3
"""V61 probe + scale (SIMULATION ONLY): the parent V3 turn ckpt_15418k, deterministic, in the V61 training env (left turns, surfaces,
1.839 kg, 13 deg stop ON), 16 episodes (8 rug, 8 friction 8) -> results/probe_v61.json: stop reasons, strict turn success, tilt / pitch,
drag, yaw-rate peaks, robot mass, phases; reward per gait cycle vs the V50 env's 3.63 -> results/scale_v61.json (scale for the costs)."""
import json
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))


def one(args):
    seed, surf = args
    import v61 as V
    import common132  # noqa: F401
    from stable_baselines3 import PPO
    V.P_RUG = 1.0 if surf == 'rug' else 0.0
    V.LEVELS = (8,)
    env = V.make_env(V.cfg_d(), 'v61_2_pitch_8_13', 0, seed)()
    inner = env.env
    m = PPO.load(str(V.START) + '.zip', device='cpu')
    o, _ = env.reset(seed=seed)
    R, n, phases = 0.0, 0, []
    kg = float(inner.env.weight) / 9.81
    while True:
        a, _ = m.predict(o, deterministic=True)
        o, r, term, trunc, info = env.step(a)
        R += float(r)
        n += 1
        ph = inner._phase3()
        if not phases or phases[-1] != ph:
            phases.append(ph)
        if term or trunc:
            break
    ln = info['line']
    return {'seed': seed, 'surf': surf, 'kg': kg, 't': ln['t'], 'stop': ln['stop'], 'R': R, 'n_cyc': max(ln['v50']['n_cyc'], 1), 'phases': phases,
            'turn': ln['turn'], 'tilt_max': ln['v50']['tilt_max'], 'pitch_walk_mean': ln['v60']['pitch_walk_mean'], 'stab': ln['v60']['stab'],
            'cost_pitch': ln['v60']['cost_pitch'], 'mu': getattr(inner, '_mu', None)}


def main():
    import multiprocessing as mp
    T = [(61900000 + i, 'rug') for i in range(8)] + [(61910000 + i, 'fric8') for i in range(8)]
    t0 = time.time()
    with mp.get_context('spawn').Pool(8, maxtasksperchild=1) as p:
        R = p.map(one, T, chunksize=1)
    print(f'{len(R)} episodes in {time.time() - t0:.0f} s')
    for r in R:
        print(r['surf'], r['seed'], f"kg {r['kg']:.3f} mu {r['mu']:.2f} t {r['t']:.1f} stop {r['stop']!r} turn {r['turn']['strict_success']} err {r['turn']['final_err_deg']} "
              f"tilt {r['tilt_max']:.1f} pitch {r['pitch_walk_mean'] if r['pitch_walk_mean'] is None else round(r['pitch_walk_mean'], 1)} drag {r['turn']['drag_mm']:.0f} mm "
              f"yaw max {r['turn']['yaw_rate_max']:.0f} over {r['turn']['over_max_deg']:.1f} phases {r['phases']}")
    v50 = 3.6255280930692333
    per = float(np.median([abs(r['R']) / r['n_cyc'] for r in R]))
    sc = {'per_cycle_abs_median': per, 'v50_per_cycle_abs_median': v50, 'ratio': per / v50, 'scale': float(max(1.0, round(per / v50))),
          'note': 'scale = max(1, round(ratio)); costs x scale so heavy means the same share as in V60'}
    (HERE / 'results' / 'probe_v61.json').write_text(json.dumps(R, indent=1, default=float))
    (HERE / 'results' / 'scale_v61.json').write_text(json.dumps(sc, indent=1))
    print(json.dumps(sc))


if __name__ == '__main__':
    main()
