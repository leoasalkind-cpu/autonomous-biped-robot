#!/usr/bin/env python3
"""SIMULATION ONLY: how well does speed_gov.LegSpeed (Pi-available inputs only) track the true forward speed? Ramp starts with the
given checkpoint, the env's existing timed ramp; truth = the simulator's v_ema (0.25 s EMA of the torso speed along the start heading).
    speed_est_check.py <checkpoint stem> [--n 12] [--tau 0.3]"""
import json
import multiprocessing as mp
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
STEM = sys.argv[1]
N = int(sys.argv[sys.argv.index('--n') + 1]) if '--n' in sys.argv else 12
TAU = float(sys.argv[sys.argv.index('--tau') + 1]) if '--tau' in sys.argv else 0.3
MID = [float(x) for x in sys.argv[sys.argv.index('--mid') + 1].split(',')] if '--mid' in sys.argv else None   # e.g. 0.08,0.42


def one(seed):
    sys.path.insert(0, str(HERE))
    import imit124 as J
    import imit120 as I
    import speed_gov as G
    import speed  # noqa: F401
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
    est = G.LegSpeed(e.home_joint, tau_s=TAU)
    rows = []
    done = False
    while not done:
        a, _ = m.predict(vn.normalize_obs(obs[None])[0], deterministic=True)
        obs, r, te, tr, info = mon.step(a)
        done = te or tr
        stn = G.stance_mid(e.phase(), e.X['duty'], *MID) if MID else I.nearest(e.X['stance'], e.phase())
        v_est = est.update(obs, stn, e.dt)
        rows.append((e.t_now(), float(e.stats['v_ema']), v_est, e.v_tgt))
    return {'seed': seed, 'stop': info['imit']['stop'], 'rows': rows}


if __name__ == '__main__':
    with mp.get_context('spawn').Pool(4) as p:
        R = p.map(one, [9_100_000 + 41 * k for k in range(N)])
    A = np.array([row for r in R for row in r['rows'] if row[0] >= 1.0])
    err = A[:, 2] - A[:, 1]
    print(f'{Path(STEM).name} tau {TAU} mid {MID}: {len(A)} ticks after 1 s | bias {err.mean():+.3f} m/s | rms {np.sqrt((err ** 2).mean()):.3f} | '
          f'corr {np.corrcoef(A[:, 1], A[:, 2])[0, 1]:.3f}')
    for lo, hi in ((0.0, 0.15), (0.15, 0.25), (0.25, 0.35), (0.35, 0.45), (0.45, 0.8)):
        k = (A[:, 1] >= lo) & (A[:, 1] < hi)
        if k.sum() > 20:
            print(f'  true {lo:.2f}-{hi:.2f}: n {k.sum():5d} | est mean {A[k, 2].mean():.3f} vs true {A[k, 1].mean():.3f} | rms {np.sqrt((err[k] ** 2).mean()):.3f}')
    # least-squares gain (est = g x true)
    g = float((A[:, 1] @ A[:, 2]) / (A[:, 1] @ A[:, 1]))
    print(f'  gain est/true {g:.3f}')
    (HERE / 'results' / f'speed_est_{Path(STEM).name}_tau{TAU}_mid{MID}.json').write_text(json.dumps({'tau': TAU, 'mid': MID, 'bias': float(err.mean()),
                                                                                      'rms': float(np.sqrt((err ** 2).mean())), 'gain': g}))
