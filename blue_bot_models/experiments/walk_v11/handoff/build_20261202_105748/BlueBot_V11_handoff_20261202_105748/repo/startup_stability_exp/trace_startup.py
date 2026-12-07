#!/usr/bin/env python3
"""Startup trace in SIMULATION, matched to the physical floor trial ppo_floor_20261121_221432 (SIMULATION ONLY).

Isolated experiment (startup_stability_exp/): imports the existing code read-only, writes only into this folder.

Matched to the robot run: Goal V2's own evaluation environment (gait_lab.make_env: Goal V2 config, reference, hardware
model incl. the 30-70 ms bus dead time), start from the calibrated crouch, forward command 0.025 m/s reached with the
robot's 0.01 m/s^2 ramp from t = 0, 2.5 s. Records per 20 ms tick, all TRUE simulated state:
  pitch / roll from gravity_robot (same formula as the floor-log analysis: + pitch = nose down), gyro y,
  sole tilt of each foot about the robot's y axis (+ = toe down) - a foot rolling onto its toe/heel edge,
  fore-aft extent of each foot's ground contacts relative to its sole centre (toe edge only / heel edge only / flat),
  foot loads [body weight], CoM fore-aft position relative to the centre of the loaded sole(s) [mm].

    .venv/bin/python startup_stability_exp/trace_startup.py --seeds 6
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


def sole_info(env):
    """sole geoms, the index of each sole box's LENGTH axis (the local axis most aligned with robot forward at home)
    and its half length."""
    m, d = env.model, env.data
    soles = [next(g for g in gs if 'sole' in m.geom(g).name) for gs in env.foot_geoms]
    fwd = env.root_rot()[:, 0]
    axes = [int(np.argmax(np.abs(d.geom_xmat[g].reshape(3, 3).T @ fwd))) for g in soles]
    return soles, axes, [float(m.geom_size[g][a]) for g, a in zip(soles, axes)]


def trace(policy, case, seed, seconds=2.5, speed=0.025, zero_action=False):
    from blue_bot_rl.v2 import gait_lab as G
    from blue_bot_rl.v2.command_seq import CommandSequence
    from blue_bot_rl.v2.env_goal3 import _SeqCtrl
    cfg_d = G.variant_config({})
    cfg_d['base']['episode_seconds'] = seconds + 1.0
    env, obs = G.make_env(cfg_d, case, 'goal', target=5.0, seed=seed)
    seq = CommandSequence(env.np_random, env.cfg.episode_seconds, accel=(0.01, 0.01))
    seq.segments, seq.pattern = [(speed, 1e9)], 'constant'            # ramp from 0 at t = 0, as on the robot
    env.ctrl, env.mode = _SeqCtrl(seq), 'velocity'
    env.target = env.start_xy + 1e3 * env.ahead
    model, vn = G.load_policy(policy, cfg_d)
    m, d, tr = env.model, env.data, env.tracker
    soles, axes, half = sole_info(env)
    rows, n = [], int(round(seconds / env.dt))
    for k in range(n):
        a = (np.zeros(env.action_space.shape) if zero_action else
             model.predict(vn.normalize_obs(obs[None]), deterministic=True)[0][0])
        obs, _, term, trunc, info = env.step(a)
        Rr = env.root_rot()
        fwd = Rr[:, 0].copy(); fwd[2] = 0; fwd /= np.linalg.norm(fwd)
        side = np.array([-fwd[1], fwd[0], 0.0])
        g, gy = env.gravity_robot(), env.gyro_robot()
        com = d.subtree_com[env.root].copy()
        tilt, cext, centers = [], [], []
        for leg, sg in enumerate(soles):
            xm = d.geom_xmat[sg].reshape(3, 3)
            ax = xm[:, axes[leg]]                                   # sole LENGTH axis in the world
            tilt.append(math.degrees(math.asin(float(np.clip(-ax[2], -1, 1)))) * (1 if ax @ fwd > 0 else -1))
            c = d.geom_xpos[sg].copy()
            centers.append(c)
            pts = [float((d.contact[i].pos - c) @ fwd) for i in range(d.ncon)
                   if env.geom_foot[d.contact[i].geom1] == leg or env.geom_foot[d.contact[i].geom2] == leg]
            cext.append([1000 * min(pts), 1000 * max(pts)] if pts else None)
        loads = (np.asarray(tr.loads, float) / env.weight).tolist()
        loaded = [i for i in (0, 1) if loads[i] > 0.15]
        sup = np.mean([centers[i] for i in loaded], axis=0) if loaded else None
        rows.append({'t': round(env.episode.t, 3), 'cmd': float(env.command.vec[0]),
                     'pitch': math.degrees(math.atan2(g[0], -g[2])), 'roll': math.degrees(math.atan2(g[1], -g[2])),
                     'gyro_y': float(gy[1]), 'sole_tilt_deg': tilt, 'contact_fwd_mm': cext, 'half_len_mm': [1000 * h for h in half],
                     'loads_bw': loads, 'com_fwd_of_support_mm': None if sup is None else 1000 * float((com - sup) @ fwd)})
        if term or trunc:
            break
    return rows


def summarize(rows):
    p = np.array([r['pitch'] for r in rows]); t = np.array([r['t'] for r in rows])
    p0 = p[0]
    tilt = np.array([r['sole_tilt_deg'] for r in rows])
    edge = 0
    for r in rows:                                              # a loaded foot touching only within 25 % of an end
        for leg in (0, 1):
            c, h = r['contact_fwd_mm'][leg], r['half_len_mm'][leg]
            if c and r['loads_bw'][leg] > 0.15 and (c[0] > 0.5 * h or c[1] < -0.5 * h):
                edge += 1
                break
    cf = np.array([r['com_fwd_of_support_mm'] if r['com_fwd_of_support_mm'] is not None else np.nan for r in rows])
    i = int(np.argmax(np.abs(p - p0)))
    return {'n': len(rows), 'pitch_dev_max_deg': float(abs(p[i] - p0)), 'pitch_dev_signed_deg': float(p[i] - p0), 't_at_max': float(t[i]),
            'pitch_range_deg': float(p.max() - p.min()), 'pitch_rate_max_dps': float(np.degrees(np.max(np.abs([r['gyro_y'] for r in rows])))),
            'sole_tilt_max_deg': float(np.nanmax(np.abs(tilt))), 'edge_contact_ticks': edge,
            'com_fwd_range_mm': [float(np.nanmin(cf)), float(np.nanmax(cf))]}


def real_summary(path):
    d = json.loads(Path(path).read_text())
    T = d['ticks']
    g = np.array([x['grav'] for x in T]); t = np.array([x['t'] for x in T]); w = np.array([x['gyro'] for x in T])
    p = np.degrees(np.arctan2(g[:, 0], -g[:, 2]))
    i = int(np.argmax(np.abs(p - p[0])))
    return {'t': t.tolist(), 'pitch': p.tolist(), 'pitch_dev_max_deg': float(abs(p[i] - p[0])), 'pitch_dev_signed_deg': float(p[i] - p[0]),
            't_at_max': float(t[i]), 'pitch_range_deg': float(p.max() - p.min()), 'pitch_rate_max_dps': float(np.degrees(np.abs(w[:, 1]).max()))}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--policy', default=str(ROOT / 'runs_v2' / 'walk_v2_goal2_5m' / 'best_goal_policy'))
    ap.add_argument('--tag', default='goal_v2')
    ap.add_argument('--seeds', type=int, default=6)
    ap.add_argument('--zero-action', action='store_true', help='reference only: zero policy residual (policy not used)')
    ap.add_argument('--real', default=str(ROOT / 'pi_floor_logs' / 'ppo_floor_20261121_221432.json'))
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    res = {'policy': a.policy, 'real': real_summary(a.real), 'cells': {}}
    for case, seeds in (('nominal', [0]), ('randomized', list(range(1150000, 1150000 + a.seeds))), ('backfall', [1152000, 1152001])):
        for s in seeds:
            rows = trace(a.policy, case, s, zero_action=a.zero_action)
            sm = summarize(rows)
            res['cells'][f'{case}_{s}'] = {'summary': sm, 'rows': rows}
            print(f"{case:10s} {s:8d}  pitch dev {sm['pitch_dev_signed_deg']:+6.1f} deg at {sm['t_at_max']:.2f} s  range {sm['pitch_range_deg']:5.1f}"
                  f"  rate max {sm['pitch_rate_max_dps']:5.0f} dps  sole tilt max {sm['sole_tilt_max_deg']:4.1f}  edge ticks {sm['edge_contact_ticks']:3d}"
                  f"  CoM fwd of support {sm['com_fwd_range_mm'][0]:+5.0f}..{sm['com_fwd_range_mm'][1]:+5.0f} mm", flush=True)
    r = res['real']
    print(f"REAL robot           pitch dev {r['pitch_dev_signed_deg']:+6.1f} deg at {r['t_at_max']:.2f} s  range {r['pitch_range_deg']:5.1f}  rate max {r['pitch_rate_max_dps']:5.0f} dps")
    (OUT / f'trace_{a.tag}.json').write_text(json.dumps(res, default=float))
    print('->', OUT / f'trace_{a.tag}.json')


if __name__ == '__main__':
    main()
