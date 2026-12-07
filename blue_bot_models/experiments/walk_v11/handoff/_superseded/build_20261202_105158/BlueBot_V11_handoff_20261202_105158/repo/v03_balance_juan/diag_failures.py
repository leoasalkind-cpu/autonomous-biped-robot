#!/usr/bin/env python3
"""V03 diagnosis (EVALUATION ONLY - no training): why do Juan-reference policies fail under stiff / slow servos?

For Goal V2 and Juan 500K, on identical seeds, cells: stiff_slow (kp x1.15 + 80 ms dead time), stiff only, slow only,
nominal-servo baseline (m_shell). Every 'broke' termination is split into its three causes (env_v2.step):
  impact   filtered foot impact > 3 body weights        overspeed  a LOADED joint faster than its servo limit
  collide  legs interpenetrating > 4 mm
and the episode records peak filtered impact [BW], joint-overspeed by joint, time of failure and phase of the gait.

    .venv/bin/python v03_balance_juan/diag_failures.py --n 20
"""
import argparse
import json
import multiprocessing as mp
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
for p in (str(ROOT), str(ROOT / 'juan_imitation'), str(ROOT / 'ss10m_exp')):
    if p not in sys.path:
        sys.path.insert(0, p)
OUT = HERE / 'results'
CELLS = {'m_shell': None, 'stiff_slow': {'kp': 1.15, 'dead_ms': 80.0}, 'stiff_only': {'kp': 1.15}, 'slow_only': {'dead_ms': 80.0}}


def run(task):
    import ss_eval as E
    from blue_bot_rl.v2 import gait_lab as G
    from blue_bot_rl.v2 import rewards_v2 as RW
    cap = {}
    orig = RW.compute

    def spy(env, s):                                   # capture the step state the 'broke' test uses (this process only)
        cap['s'] = s
        return orig(env, s)
    RW.compute = spy
    t = dict(task, case='randomized', mass=E.SHELL, task='goal', target=1.0, seconds=32.0)
    env, obs, cfg_d = E._make(t)
    model, vn = G.load_policy(t['policy'], cfg_d)
    names = env.spec_robot.physical
    peak, imp_hist, over = 0.0, [], np.zeros(8)
    w = env.cfg.rewards
    info = {}
    while True:
        a = model.predict(vn.normalize_obs(obs[None]), deterministic=True)[0][0]
        obs, _, term, trunc, info = env.step(a)
        s = cap.get('s')
        ib = float(env.v2.impact_bw)
        peak = max(peak, ib)
        imp_hist.append(ib)
        if s is not None:
            over += np.asarray(s.overspeed, float)
        if term or trunc:
            break
    mm = info.get('episode_metrics', {})
    cause = []
    if mm.get('broke'):
        if float(env.v2.impact_bw) > env.cfg2.break_impact_bw:
            cause.append('impact')
        if s is not None and s.loaded_overspeed:
            cause.append('overspeed')
        if s is not None and s.leg_depth > w.break_leg_penetration:
            cause.append('collide')
    stop = next((k for k in ('tilt', 'gyro', 'heading') if mm.get(f'stop_{k}')), '') or ('broke' if mm.get('broke') else 'fell' if mm.get('fell') else '')
    imp = np.array(imp_hist)
    return {'tag': task['tag'], 'cell': task['cell'], 'seed': task['seed'], 'stop': stop, 'cause': cause, 't': env.episode.t,
            'peak_impact_bw': peak, 'impact_p99_bw': float(np.percentile(imp, 99)), 'n_impact_over_2bw': int((imp > 2.0).sum()),
            'overspeed_by_joint': {names[i]: round(float(over[i]), 3) for i in range(8) if over[i] > 0}}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--n', type=int, default=20)
    ap.add_argument('--workers', type=int, default=8)
    a = ap.parse_args()
    import ss_eval as E
    seeds = list(range(1_950_000, 1_950_000 + a.n))           # diagnosis-only seeds (not VAL / FINAL)
    pols = {'goal_v2': E.BASELINES['goal_v2'], 'juan_500k': E.BASELINES['juan_500k']}
    tasks = [dict(tag=n, policy=p, ref=r, cell=c, stress=st, seed=s) for n, (p, r) in pols.items() for c, st in CELLS.items() for s in seeds]
    with mp.get_context('spawn').Pool(a.workers) as pool:
        rows = pool.map(run, tasks, chunksize=1)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / 'diag_failures.json').write_text(json.dumps(rows, indent=1, default=float))
    print(f"{'policy':10s} {'cell':11s} unsafe  broke(impact/overspeed/collide)  tilt gyro heading  peak impact BW (median, max)  #steps>2BW  t_fail")
    for n in pols:
        for c in CELLS:
            rs = [r for r in rows if r['tag'] == n and r['cell'] == c]
            f = [r for r in rs if r['stop']]
            br = [r for r in f if r['stop'] == 'broke']
            k = lambda x: sum(1 for r in br if x in r['cause'])
            st = lambda x: sum(1 for r in f if r['stop'] == x)
            pk = [r['peak_impact_bw'] for r in rs]
            print(f"{n:10s} {c:11s} {len(f):2d}/{len(rs)}   {len(br):2d} ({k('impact')}/{k('overspeed')}/{k('collide')})"
                  f"                    {st('tilt'):2d}   {st('gyro'):2d}   {st('heading'):2d}     {np.median(pk):4.2f}, {max(pk):4.2f}"
                  f"                {np.mean([r['n_impact_over_2bw'] for r in rs]):5.1f}   {sorted(round(r['t'], 1) for r in f)}")
    ov = {}
    for r in rows:
        if r['tag'] == 'juan_500k' and r['cell'] == 'stiff_slow' and 'overspeed' in r['cause']:
            for j, v in r['overspeed_by_joint'].items():
                ov[j] = ov.get(j, 0) + v
    print('Juan 500K stiff_slow overspeed failures, overspeed by joint:', {k: round(v, 2) for k, v in sorted(ov.items(), key=lambda x: -x[1])})


if __name__ == '__main__':
    main()
