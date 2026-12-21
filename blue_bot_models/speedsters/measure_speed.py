#!/usr/bin/env python3
"""Measure V60.2 (deterministic) in the speedster envs: steady speed per surface class (V80 stage base v0, V100 V0) and the size of every
reward term per tick (sanity check of the V80 / V100 weights). -> results/baseline_speed.json
    measure_speed.py [--n 48] [--workers 6]"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))


def one(job):
    arm, seed, measure = job
    import speed as S
    import common132  # noqa: F401
    from stable_baselines3 import PPO
    cfg = S.read_cfg(arm)
    if arm == 'v80':
        cfg = dict(cfg, v0={'rug': 0.06, 'hard': 0.06}, stage=0)
    mon = S.make_env(S.cfg_d(), arm, 0, seed, S.gait_ref(), measure=measure, cfg_override=cfg)()
    m = PPO.load(str(S.START) + '.zip', device='cpu')
    o, _ = mon.reset(seed=seed)
    R = 0.0
    while True:
        a, _ = m.predict(o, deterministic=True)
        o, r, te, tr, info = mon.step(a)
        R += float(r)
        if te or tr:
            break
    ln = info.get('line') or {}
    return {'arm': arm, 'seed': seed, 'stop': ln.get('stop'), 't': ln.get('t'), 'dist_m': ln.get('dist_m'), 'R': R, **ln.get('speed', {})}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--n', type=int, default=48)
    ap.add_argument('--workers', type=int, default=6)
    a = ap.parse_args()
    import multiprocessing as mp
    jobs = [('v80', 81000000 + i, False) for i in range(a.n)] + [('v100', 81000000 + i, False) for i in range(a.n // 2)]
    t0 = time.time()
    with mp.get_context('spawn').Pool(a.workers) as p:
        R = list(p.imap_unordered(one, jobs, chunksize=1))
    out = {'source': 'V60.2 g1_2162k deterministic in the speedster envs, seeds 81000000+', 'secs': time.time() - t0}
    for arm in ('v80', 'v100'):
        X = [r for r in R if r['arm'] == arm]
        d = {}
        for cls_ in ('rug', 'hard', 'all'):
            Y = [r for r in X if cls_ == 'all' or r['surface'] == cls_]
            comp = [r for r in Y if not r['stop'] or r['stop'] == 'ended']
            ticks = sum(r['ticks'] for r in Y)
            costs = {}
            for r in Y:
                for k, v in (r.get('costs') or {}).items():
                    costs[k] = costs.get(k, 0.0) + v
            d[cls_] = {'n': len(Y), 'completed': len(comp) / max(len(Y), 1),
                       'v_ss_mean': float(np.mean([r['v_ss'] for r in comp if r.get('v_ss') is not None])) if comp else None,
                       'v_ss_median': float(np.median([r['v_ss'] for r in comp if r.get('v_ss') is not None])) if comp else None,
                       'dist_m': float(np.mean([r['dist_m'] or 0 for r in Y])) if Y else None,
                       'pitch_mean': float(np.mean([r['pitch_mean'] for r in Y if r.get('pitch_mean') is not None])) if Y else None,
                       'pitch_std_within': float(np.mean([r['pitch_std'] for r in Y if r.get('pitch_std') is not None])) if Y else None,
                       'in_band': float(np.mean([r['in_band'] for r in Y if r.get('in_band') is not None])) if Y else None,
                       'lift_L': float(np.mean([r['lift_mean'][0] for r in Y if r.get('lift_mean') and r['lift_mean'][0] is not None])) if Y else None,
                       'lift_R': float(np.mean([r['lift_mean'][1] for r in Y if r.get('lift_mean') and r['lift_mean'][1] is not None])) if Y else None,
                       'R_per_tick': float(sum(r['R'] for r in Y) / max(ticks, 1)),
                       'cost_per_tick': {k: v / max(ticks, 1) for k, v in costs.items()},
                       'stops': [r['stop'] for r in Y if r['stop'] and r['stop'] != 'ended']}
        out[arm] = d
    (HERE / 'results').mkdir(exist_ok=True)
    (HERE / 'results' / 'baseline_speed.json').write_text(json.dumps(out, indent=1, default=float))
    (HERE / 'results' / 'baseline_speed_walks.json').write_text(json.dumps(R, default=float))
    print(json.dumps(out, indent=1, default=float))


if __name__ == '__main__':
    main()
