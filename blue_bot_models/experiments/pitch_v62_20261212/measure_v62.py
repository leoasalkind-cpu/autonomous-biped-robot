#!/usr/bin/env python3
"""V62 reward-scale measurement (SIMULATION ONLY): V60.2 g1_2162k deterministic in the V62 env with the pitch penalty OFF (lambda 0),
16 walks (8 simulated rug, 8 friction 8). Per tick in steady walking (command ramp complete, t >= 3 s):
  * the POSITIVE walking reward of the V13 objective = the per-tick increase of its positive terms (progress, grip, straight, steps;
    'startup' excluded: it only pays during the launch)
  * the total per-tick reward the policy receives, the per-tick V13 penalties, the V50 / V60 extras
  * V60.2's own forward pitch x (sim + 3.2)
-> lambda_pitch = median positive walking reward per tick (2 deg off the target then costs ~ one tick's positive reward, 4 deg ~ ten)
-> results/lambda_v62.json + the reward breakdown at T = 13 / 14 with V60.2's current pitch (what training starts from), and the
   stop-incentive check: cost of falling now (terminal penalty + stop charge) vs walking the rest of the episode at the current rate."""
import json
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
POS = ('progress', 'grip', 'straight', 'steps')


def one(args):
    seed, surf = args
    import torch as th
    th.set_num_threads(1)
    import v62 as V
    import common132  # noqa: F401
    from stable_baselines3 import PPO
    V.V60.P_RUG = 1.0 if surf == 'rug' else 0.0
    V.V60.LEVELS = (8,)
    mon = V.make_env(V.cfg_d(), 'v62_1_pitch_13', 0, seed, V.gait_ref(), lam=0.0)()
    inner = mon.env
    m = PPO.load(str(V.START) + '.zip', device='cpu')
    o, _ = mon.reset(seed=seed)
    prev = dict(getattr(inner.r9, 'sum', {}) or {})
    prevp = dict(getattr(inner.r9, 'pen', {}) or {})
    rows, n = [], 0
    while True:
        a, _ = m.predict(o, deterministic=True)
        o, r, term, trunc, info = mon.step(a)
        n += 1
        cur = dict(getattr(inner.r9, 'sum', {}) or {})
        curp = dict(getattr(inner.r9, 'pen', {}) or {})
        pos = sum(float(cur.get(k, 0.0)) - float(prev.get(k, 0.0)) for k in POS)
        pen = sum(float(curp.get(k, 0.0)) - float(prevp.get(k, 0.0)) for k in curp)
        prev, prevp = cur, curp
        e = inner.env
        cmd = float(getattr(e.command, 'forward', 0.0) or 0.0)
        pe = V.V5.tilt_est(e)[1]
        if 0.02 * n >= 3.0 and cmd >= 0.0249:
            rows.append((pos, float(r), pen, pe))
        if term or trunc:
            break
    ln = info.get('line') or {}
    R = np.asarray(rows) if rows else np.zeros((1, 4))
    return {'seed': seed, 'surf': surf, 't': 0.02 * n, 'stop': ln.get('stop'), 'dist_m': ln.get('dist_m'),
            'pos_med': float(np.median(R[:, 0])), 'pos_mean': float(np.mean(R[:, 0])), 'r_med': float(np.median(R[:, 1])), 'r_mean': float(np.mean(R[:, 1])),
            'pen_mean': float(np.mean(R[:, 2])), 'pitch_mean': float(np.mean(R[:, 3])), 'pitch_std': float(np.std(R[:, 3])),
            'pitch': R[:, 3].tolist(), 'v62': ln.get('v62')}


def main():
    import multiprocessing as mp
    T = [(62900000 + i, 'rug') for i in range(8)] + [(62910000 + i, 'fric8') for i in range(8)]
    t0 = time.time()
    with mp.get_context('spawn').Pool(8, maxtasksperchild=1) as p:
        R = p.map(one, T, chunksize=1)
    print(f'{len(R)} walks in {time.time() - t0:.0f} s')
    sys.path.insert(0, str(HERE))
    import v62 as V
    lam = float(np.median([r['pos_mean'] for r in R]))
    X = np.concatenate([np.asarray(r['pitch']) for r in R if r['pitch']])
    out = {'lambda_pitch': lam, 'rule': 'median over walks of the mean positive V13 walking reward per steady tick (progress + grip + straight + steps)',
           'per_tick': {'positive_walking_reward_median_of_means': lam, 'positive_walking_reward_range': [min(r['pos_mean'] for r in R), max(r['pos_mean'] for r in R)],
                        'total_reward_mean': float(np.median([r['r_mean'] for r in R])), 'v13_penalties_mean': float(np.median([r['pen_mean'] for r in R]))},
           'v60_2_pitch': {'mean': float(np.mean(X)), 'std': float(np.std(X)), 'p5_p95': [float(np.percentile(X, 5)), float(np.percentile(X, 95))]},
           'walks': [{k: r[k] for k in ('seed', 'surf', 't', 'stop', 'dist_m', 'pos_mean', 'r_mean', 'pitch_mean', 'pitch_std')} for r in R]}
    for T_ in (13.0, 14.0):
        pp = np.array([V.pitch_penalty(x, T_, lam) for x in X])
        out[f'start_penalty_T{T_:g}'] = {'per_tick_mean': float(pp.mean()), 'per_tick_median': float(np.median(pp)),
                                         'x_positive_reward': float(pp.mean() / lam) if lam else None,
                                         'per_30s_walk': float(pp.mean() * 1500)}
    out['scale_check'] = {f'{d:g} deg off': V.pitch_penalty(V.ARMS['v62_1_pitch_13']['target'] + d, V.ARMS['v62_1_pitch_13']['target'], lam) for d in (0.5, 1, 2, 3, 4, 6)}
    (HERE / 'results' / 'lambda_v62.json').write_text(json.dumps(out, indent=1))
    print(json.dumps({k: v for k, v in out.items() if k != 'walks'}, indent=1))


if __name__ == '__main__':
    main()
