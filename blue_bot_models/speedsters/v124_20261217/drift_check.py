#!/usr/bin/env python3
"""SIMULATION ONLY: V124 checkpoint drift from the green line - standing (ramp) starts, the policy's own heading target = the start
heading (as on the Pi). Per walk: sideways offset at 1 / 2 / 3 m and at the end, heading (nose) error, path angle, crab (path - nose).
    drift_check.py <checkpoint stem> [--n 12]"""
import json
import math
import multiprocessing as mp
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
STEM = sys.argv[1]
N = int(sys.argv[sys.argv.index('--n') + 1]) if '--n' in sys.argv else 12


def one(seed):
    sys.path.insert(0, str(HERE))
    import imit124 as J
    import speed  # noqa: F401  (repo paths for the policy class)
    import common132  # noqa: F401
    import common13  # noqa: F401
    from stable_baselines3 import PPO
    from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize
    m = PPO.load(STEM + '.zip', device='cpu', custom_objects={'learning_rate': 1e-4, 'lr_schedule': lambda _: 1e-4, 'clip_range': lambda _: 0.2})
    vn = VecNormalize.load(STEM + '_vecnormalize.pkl', DummyVecEnv([J.make_env(0, 1)]))
    vn.training = False
    st = json.loads(Path(STEM + '_state.json').read_text())
    mon = J.make_env(0, seed, v_top=float(st.get('v_top', 0.45)))()
    e = mon.env
    e.c['p_ramp'] = 1.0
    obs, _ = mon.reset(seed=seed)
    h = e.command.heading_target
    fwd, lat = np.array([math.cos(h), math.sin(h)]), np.array([-math.sin(h), math.cos(h)])
    x0 = e.data.qpos[0:2].copy()
    P, H = [], []
    done = False
    while not done:
        a, _ = m.predict(vn.normalize_obs(obs[None])[0], deterministic=True)
        obs, r, te, tr, info = mon.step(a)
        done = te or tr
        d = e.data.qpos[0:2] - x0
        P.append((float(d @ fwd), float(d @ lat)))
        H.append(math.degrees(float(e.heading_error())))
    P, H = np.array(P), np.array(H)
    out = {'seed': seed, 'len_s': len(P) * 0.02, 'stop': info['imit']['stop'], 'x_end': float(P[-1, 0]), 'y_end_cm': 100 * float(P[-1, 1])}
    for xm in (1.0, 2.0, 3.0):
        k = np.argmax(P[:, 0] >= xm) if np.any(P[:, 0] >= xm) else None
        out[f'y_at_{int(xm)}m_cm'] = 100 * float(P[k, 1]) if k else None
    out['drift_cm_per_m'] = 100 * float(P[-1, 1]) / max(float(P[-1, 0]), 0.3)
    out['nose_end_deg'] = float(np.mean(H[-25:]))
    k1 = max(0, len(P) - 50)
    dx, dy = P[-1] - P[k1]
    out['path_end_deg'] = math.degrees(math.atan2(dy, dx)) if dx > 0.02 else None
    return out


if __name__ == '__main__':
    with mp.get_context('spawn').Pool(4) as p:
        R = p.map(one, [7_700_000 + 31 * k for k in range(N)])
    for r in R:
        print({k: (round(v, 2) if isinstance(v, float) else v) for k, v in r.items()})
    full = [r for r in R if r['stop'] is None]
    f = lambda k, rr: float(np.median([abs(r[k]) for r in rr if r.get(k) is not None])) if any(r.get(k) is not None for r in rr) else None   # noqa: E731
    print(f"SUMMARY {Path(STEM).name}: {len(full)}/{len(R)} full | |drift| median {f('drift_cm_per_m', R):.1f} cm/m | |y| at 1 m {f('y_at_1m_cm', R)} cm, "
          f"2 m {f('y_at_2m_cm', R)} cm | |nose| end {f('nose_end_deg', R):.1f} deg | sides: "
          f"{sum(1 for r in R if r['y_end_cm'] < 0)} right / {sum(1 for r in R if r['y_end_cm'] > 0)} left")
