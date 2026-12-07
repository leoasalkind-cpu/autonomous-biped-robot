#!/usr/bin/env python3
"""Which randomized physical parameters drive Goal V2's startup pitch in SIMULATION? (SIMULATION ONLY)

Goal V2's own evaluation environment, 'randomized' cell, matched startup (0.025 m/s, 0.01 m/s^2 ramp from t = 0),
N seeds x 2.5 s. Per episode: the parameters the environment sampled (bus dead time, torso CoM offset fore-aft, total
mass, friction scale, servo stiffness scale) and the startup pitch (forward peak, backward peak, time of the forward
peak). Prints Spearman rank correlations. Single process, nice'd; writes results/sensitivity_<tag>.json.

    .venv/bin/python startup_stability_exp/sensitivity_scan.py --n 40
"""
import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
OUT = Path(__file__).resolve().parent / 'results'


def episode(policy, seed, seconds=2.5, speed=0.025, case='randomized'):
    from blue_bot_rl import robot as R
    from blue_bot_rl.v2 import gait_lab as G
    from blue_bot_rl.v2.command_seq import CommandSequence
    from blue_bot_rl.v2.env_goal3 import _SeqCtrl
    cfg_d = G.variant_config({})
    cfg_d['base']['episode_seconds'] = seconds + 1.0
    env, obs = G.make_env(cfg_d, case, 'goal', target=5.0, seed=seed)
    seq = CommandSequence(env.np_random, env.cfg.episode_seconds, accel=(0.01, 0.01))
    seq.segments, seq.pattern = [(speed, 1e9)], 'constant'
    env.ctrl, env.mode = _SeqCtrl(seq), 'velocity'
    env.target = env.start_xy + 1e3 * env.ahead
    model, vn = G.load_policy(policy, cfg_d)
    m = env.model
    fwd_body = R.BODY_FROM_ROBOT[:, 0]
    par = {'dead_ms': 1000 * env.bus['dead'], 'mass_kg': float(m.body_subtreemass[env.root]),
           'com_fwd_mm': 1000 * float((m.body_ipos[env.root] - env.nominal['ipos'][env.root]) @ fwd_body),
           'friction': float(env.domain.friction_scale), 'kp_scale': float(np.mean(env.servo.kp) / env.cfg.robot.kp)}
    p = []
    for _ in range(int(round(seconds / env.dt))):
        a = model.predict(vn.normalize_obs(obs[None]), deterministic=True)[0][0]
        obs, _, term, trunc, _ = env.step(a)
        g = env.gravity_robot()
        p.append(math.degrees(math.atan2(g[0], -g[2])))
        if term or trunc:
            break
    p = np.array(p) - p[0]
    return {'seed': seed, **par, 'fwd_peak_deg': float(p.max()), 'back_peak_deg': float(p.min()),
            't_fwd_peak': float(env.dt * (1 + int(np.argmax(p)))), 'range_deg': float(p.max() - p.min()), 'n': len(p)}


def spearman(x, y):
    rx, ry = np.argsort(np.argsort(x)), np.argsort(np.argsort(y))
    return float(np.corrcoef(rx, ry)[0, 1])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--policy', default=str(ROOT / 'runs_v2' / 'walk_v2_goal2_5m' / 'best_goal_policy'))
    ap.add_argument('--tag', default='goal_v2')
    ap.add_argument('--n', type=int, default=40)
    a = ap.parse_args()
    rows = [episode(a.policy, 1160000 + i) for i in range(a.n)]
    keys = ['dead_ms', 'mass_kg', 'com_fwd_mm', 'friction', 'kp_scale']
    print(f"{'parameter':12s} {'range':>18s}   rho(fwd peak)  rho(back peak)  rho(range)  rho(t fwd peak)")
    corr = {}
    for k in keys:
        x = np.array([r[k] for r in rows])
        c = {o: spearman(x, np.array([r[o] for r in rows])) for o in ('fwd_peak_deg', 'back_peak_deg', 'range_deg', 't_fwd_peak')}
        corr[k] = c
        print(f"{k:12s} {x.min():8.3f}..{x.max():8.3f}   {c['fwd_peak_deg']:+.2f}          {c['back_peak_deg']:+.2f}           "
              f"{c['range_deg']:+.2f}        {c['t_fwd_peak']:+.2f}")
    fp = np.array([r['fwd_peak_deg'] for r in rows]); rg = np.array([r['range_deg'] for r in rows])
    print(f"forward peak deg: median {np.median(fp):.1f}  p90 {np.percentile(fp, 90):.1f}  max {fp.max():.1f}; "
          f"range median {np.median(rg):.1f} max {rg.max():.1f}  (REAL robot: +13.0 forward, range 18.6)")
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f'sensitivity_{a.tag}.json').write_text(json.dumps({'rows': rows, 'spearman': corr}, indent=1))


if __name__ == '__main__':
    main()
