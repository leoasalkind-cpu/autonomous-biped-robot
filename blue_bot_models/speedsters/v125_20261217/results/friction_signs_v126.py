#!/usr/bin/env python3
"""MAC ONLY, simulation (12-18 17:30): what a friction mismatch looks like, for the floor test's bracketing rule.
For a walker on a floor LESS grippy than it trained on, and on one MORE grippy: how the failed runs end (stop reason, time,
torso pitch / roll at the stop: + pitch = nose down, + roll = right side down) and how much the loaded feet slide (cm of horizontal
foot travel while the foot carries > 20 % of body weight, per second of walking). Trained governor lead, self pace, healthy servos.
    friction_signs_v126.py [--n 24]   -> results/friction_signs_v126.md + .json"""
import json
import math
import multiprocessing as mp
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent.parent
SP = HERE.parent
for p in (HERE, SP / 'v124_20261217', SP / 'v120_20261217', SP):
    sys.path.insert(0, str(p))
C = {'fric1': 'runs/v126_fric1/checkpoints', 'fric2': 'runs/v126_fric2/checkpoints', 'fric2p5': 'runs/v126_fric2p5/checkpoints'}
CASES = [('v126_fric1_8000k', C['fric1'], 1.0), ('v126_fric1_8000k', C['fric1'], 2.5),
         ('v126_fric2_8000k', C['fric2'], 1.0), ('v126_fric2_8000k', C['fric2'], 2.0), ('v126_fric2_8000k', C['fric2'], 2.5),
         ('v126_fric2p5_10000k', C['fric2p5'], 1.0), ('v126_fric2p5_10000k', C['fric2p5'], 2.5)]


def run(task):
    name, cdir, mu, seed = task
    import imit125 as J
    import eval_v125 as EV
    import speed  # noqa: F401
    import common132  # noqa: F401
    import common13  # noqa: F401
    from stable_baselines3 import PPO
    from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize
    stem = str(HERE / cdir / name)
    m = PPO.load(stem + '.zip', device='cpu', custom_objects={'learning_rate': 1e-4, 'lr_schedule': lambda _: 1e-4, 'clip_range': lambda _: 0.2})
    vn = VecNormalize.load(stem + '_vecnormalize.pkl', DummyVecEnv([J.make_env(0, 1)]))
    vn.training = False
    st = json.loads(Path(stem + '_state.json').read_text())
    gov = EV.trained_gov(stem)
    mon = J.make_env(0, seed, v_top=float(st['v_top']))()
    e = mon.env
    e.set_cfg({'p_ramp': 1.0, 'p_weak_r': 0.0, 'pace': 'self', 'p_pace_time': 0.0, 'accel': [0.06, 0.15], 'fric_mu': mu,
               **{k: gov[k] for k in EV.GOV_KEYS}})
    obs, _ = mon.reset(seed=seed)
    mg = float(e.model.body_subtreemass[1]) * 9.81
    prev = e.data.xpos[e.foot_bodies, :2].copy()
    slide, t, done = 0.0, 0.0, False
    while not done:
        a, _ = m.predict(vn.normalize_obs(obs[None])[0], deterministic=True)
        obs, r, te, tr, info = mon.step(a)
        done = te or tr
        cur = e.data.xpos[e.foot_bodies, :2].copy()
        f = np.abs(e.foot_forces())
        slide += float(np.sum(np.linalg.norm(cur - prev, axis=1) * (f > 0.2 * mg)))
        prev = cur
        t += e.dt
    R = e.root_rot()
    pitch = math.degrees(math.asin(max(-1.0, min(1.0, -R[2, 0]))))      # + = nose down (body x forward)
    roll = math.degrees(math.atan2(R[2, 1], R[2, 2]))                   # + = left side up (body y left)
    return {'walker': name, 'mu': mu, 'seed': seed, 'stop': info['imit']['stop'], 't': round(t, 2), 'pitch_end': round(pitch, 1),
            'roll_end': round(roll, 1), 'slide_cm_per_s': round(100 * slide / max(t, 1e-6), 2)}


def main():
    n = int(sys.argv[sys.argv.index('--n') + 1]) if '--n' in sys.argv else 24
    tasks = [(w, c, mu, 7100 + i) for w, c, mu in CASES for i in range(n)]
    with mp.get_context('spawn').Pool(9) as p:
        R = p.map(run, tasks, chunksize=2)
    md = ['# What a friction mismatch looks like (simulation, healthy servos, self pace, trained lead)', '',
          f'{n} standing starts per row. Pitch + = nose down, roll + = left side up, at the moment the run stopped. '
          'Foot slide = horizontal travel of a foot while it carries > 20 % of body weight, per second.', '',
          '| Walker | Floor mu | Full | Stops: broke / tilt | Median stop time | Pitch at stop (median) | Roll at stop (median abs) | Foot slide, all runs |',
          '|---|---|---|---|---|---|---|---|']
    for w, _, mu in CASES:
        rr = [r for r in R if r['walker'] == w and r['mu'] == mu]
        fails = [r for r in rr if r['stop']]
        b = sum(r['stop'] == 'broke' for r in fails)
        tl = sum(r['stop'] == 'pi_tilt' for r in fails)
        med = (lambda k, f=abs: float(np.median([f(r[k]) for r in fails])) if fails else float('nan'))  # noqa: E731
        md.append(f"| `{w}` | {mu} | {len(rr) - len(fails)}/{len(rr)} | {b} / {tl} | {med('t', float):.1f} s | {med('pitch_end', float):+.1f}° | "
                  f"{med('roll_end'):.1f}° | {np.median([r['slide_cm_per_s'] for r in rr]):.2f} cm/s |")
    md.append('')
    (HERE / 'results' / 'friction_signs_v126.md').write_text('\n'.join(md))
    (HERE / 'results' / 'friction_signs_v126.json').write_text(json.dumps(R, indent=0))
    print('\n'.join(md))


if __name__ == '__main__':
    main()
