#!/usr/bin/env python3
"""Parent audit in the training env (no line terms): reward per gait cycle, per-cycle line distance d, completion -> results/audit.json and
results/weights.json (rule in line.py docstring). Deterministic parent actions; seeds line.SEEDS['AUDIT']..; surfaces as in training."""
import json
import multiprocessing as mp
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import line as L  # noqa: E402

N_WORKERS, EPS = 10, 5


def work(i):
    import torch as th
    th.set_num_threads(1)
    from stable_baselines3 import PPO
    cd = L.cfg_d()
    env = L.make_env(cd, 'none', {}, i, L.SEEDS['AUDIT'] + 100 * i)()
    inner = env.unwrapped
    P = PPO.load(str(L.PARENT) + '.zip', device='cpu')
    rows = []
    o, _ = env.reset(seed=L.SEEDS['AUDIT'] + 100 * i)
    while len(rows) < EPS:
        a = P.predict(o[None], deterministic=True)[0][0]
        o, r, term, trunc, info = env.step(a)
        if term or trunc:
            rows.append(info['line'])
            o, _ = env.reset()
    return rows


if __name__ == '__main__':
    t0 = time.time()
    with mp.get_context('spawn').Pool(N_WORKERS) as p:
        rows = [r for R in p.map(work, range(N_WORKERS)) for r in R]
    import numpy as np
    per_cyc = [r['R'] / r['n_cyc'] for r in rows if r['n_cyc'] > 3]
    D = [r['cyc_cm_mean'] for r in rows if r['cyc_cm_mean'] is not None]
    out = {'n': len(rows), 'completed': sum(1 for r in rows if not r['stop']), 'stops': [r['stop'] for r in rows if r['stop']],
           'by_surface': {s: sum(1 for r in rows if r['surface'] == s) for s in ('parquet', 'medium', 'rug')},
           'reward_per_cycle_mean': float(np.mean(per_cyc)), 'reward_per_cycle_median': float(np.median(per_cyc)),
           'cyc_cm_mean_mean': float(np.mean(D)), 'cyc_cm_mean_median': float(np.median(D)), 'dist_m_mean': float(np.mean([r['dist_m'] for r in rows])),
           'lat_end_abs_cm_mean': 100 * float(np.mean([abs(r['lat_m']) for r in rows])), 'n_cyc_mean': float(np.mean([r['n_cyc'] for r in rows])),
           'cmds': sorted(set(round(r['cmd'], 3) for r in rows)), 'seconds': time.time() - t0, 'rows': rows}
    Rc = out['reward_per_cycle_mean']
    prog = float(np.mean([r['r9_sum'].get('progress', 0.0) / r['n_cyc'] for r in rows]))
    w = 0.4 * prog / 25.0
    W = {'pow2': {'w': w}, 'accum': {'e': 5 * w, 'a': 10 * w, 'b': 5 * w}, 'rule': 'w = 0.4 x parent progress pay per gait cycle / 25 (steady 5 cm = 40 % of progress pay); e = 5w; a = 2e; b = e',
         'reward_per_cycle': Rc, 'progress_per_cycle': prog}
    L.RES.mkdir(exist_ok=True)
    (L.RES / 'audit.json').write_text(L.dumps(out))
    (L.RES / 'weights.json').write_text(L.dumps(W))
    print(json.dumps({k: v for k, v in out.items() if k != 'rows'}, default=float, indent=1))
    import collections
    agg = collections.defaultdict(float)
    for r in rows:
        for grp in ('r9_sum', 'r9_pen', 'r9_pen14'):
            for k, v in r[grp].items():
                agg[grp + '.' + k] += v / r['n_cyc'] / len(rows)
    print('per-cycle components (mean over episodes):', json.dumps({k: round(v, 3) for k, v in agg.items()}))
    print('completed-only reward/cycle:', float(np.mean([r['R'] / r['n_cyc'] for r in rows if not r['stop']])))
    print(json.dumps(W, default=float))
