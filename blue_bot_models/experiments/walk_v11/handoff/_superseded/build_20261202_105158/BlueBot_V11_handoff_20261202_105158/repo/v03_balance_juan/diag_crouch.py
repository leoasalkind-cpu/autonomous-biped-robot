#!/usr/bin/env python3
"""V03 diagnosis part 3 (EVALUATION ONLY - no training): is the Juan reference's shallow crouch the cause of the hard
touchdowns? Goal V2 weights and Juan 500K weights, Juan reference with crouch 9 (as trained) / 11 / 12.8 mm (Goal V2's),
cells m_shell (nominal servos) and stiff_slow; same seeds. Reports unsafe (split broke-impact / other), median peak
impact, speed and time to 1 m. Zero-shot only: the policies were never trained at 11 / 12.8 mm.

    .venv/bin/python v03_balance_juan/diag_crouch.py --n 20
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


def run(task):
    import ss_eval as E
    from blue_bot_rl.v2 import gait_lab as G
    t = dict(task, case='randomized', mass=E.SHELL, task='goal', target=1.0, seconds=32.0)
    env, obs, cfg_d = E._make(t)
    env.reference.p.crouch_m = task['crouch']
    model, vn = G.load_policy(t['policy'], cfg_d)
    peak, info = 0.0, {}
    while True:
        a = model.predict(vn.normalize_obs(obs[None]), deterministic=True)[0][0]
        obs, _, term, trunc, info = env.step(a)
        peak = max(peak, float(env.v2.impact_bw))
        if term or trunc:
            break
    mm = info.get('episode_metrics', {})
    stop = next((k for k in ('tilt', 'gyro', 'heading') if mm.get(f'stop_{k}')), '') or ('broke' if mm.get('broke') else 'fell' if mm.get('fell') else '')
    return {**{k: task[k] for k in ('tag', 'cell', 'seed', 'crouch')}, 'stop': stop, 't': env.episode.t, 'peak_bw': peak,
            'reached': float(mm.get('reached', 0.0)), 'ttt': float(mm.get('time_to_target_s', float('nan')))}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--n', type=int, default=20)
    a = ap.parse_args()
    import ss_eval as E
    pols = {'v2_weights': (E.BASELINES['goal_v2'][0], 'juan'), 'juan_500k': E.BASELINES['juan_500k']}
    cells = {'m_shell': None, 'stiff_slow': {'kp': 1.15, 'dead_ms': 80.0}}
    seeds = list(range(1_970_000, 1_970_000 + a.n))
    tasks = [dict(tag=n, policy=p, ref=r, cell=c, stress=st, seed=s, crouch=cr) for n, (p, r) in pols.items()
             for cr in (0.009, 0.011, 0.0128) for c, st in cells.items() for s in seeds]
    with mp.get_context('spawn').Pool(8) as pool:
        rows = pool.map(run, tasks, chunksize=1)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / 'diag_crouch.json').write_text(json.dumps(rows, indent=1, default=float))
    print(f"{'weights':11s} {'crouch':>6s} {'cell':11s} unsafe  broke  other  peak impact (median BW)  1 m reached  time to 1 m")
    for n in pols:
        for cr in (0.009, 0.011, 0.0128):
            for c in cells:
                rs = [r for r in rows if r['tag'] == n and r['crouch'] == cr and r['cell'] == c]
                f = [r for r in rs if r['stop']]
                br = sum(1 for r in f if r['stop'] == 'broke')
                tt = [r['ttt'] for r in rs if r['reached']]
                print(f"{n:11s} {1000 * cr:5.1f}  {c:11s} {len(f):2d}/{len(rs)}   {br:2d}     {len(f) - br:2d}     {np.median([r['peak_bw'] for r in rs]):.2f}"
                      f"                    {np.mean([r['reached'] for r in rs]):.2f}        {np.mean(tt) if tt else float('nan'):.1f} s")


if __name__ == '__main__':
    main()
