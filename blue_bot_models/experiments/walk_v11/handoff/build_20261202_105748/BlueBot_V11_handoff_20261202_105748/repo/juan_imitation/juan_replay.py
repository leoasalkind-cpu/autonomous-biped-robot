#!/usr/bin/env python3
"""Replay Juan's trained policy (checkpoints/juan_v7_12b_pushes_best) on JUAN'S OWN model and record demonstrations.
No training; Juan's repository is only imported (read-only). Outputs: juan_imitation/out/demos/*.npz + demos_summary.json

    .venv/bin/python juan_imitation/juan_replay.py            # 5 short episodes, < 1 min

Recorded per 20 ms step: joint angles (Juan order/sign), torso roll/pitch/yaw, base and CoM position, each foot's body
position and sole (lowest point), vertical foot force, commanded and actual forward speed.
Stepping vs sliding: a STEP = foot unloaded (< 5 % BW) for >= 60 ms with >= 5 mm sole clearance, then reloaded;
stance slip = horizontal travel of a foot while it carries >= 20 % BW.
"""
import json
import math
import sys
from pathlib import Path

import numpy as np

JUAN = Path.home() / 'Downloads/juan_learns_to_walk-main'
sys.path.insert(0, str(JUAN))
HERE = Path(__file__).resolve().parent
OUT = HERE / 'out' / 'demos'
CKPT = JUAN / 'checkpoints' / 'juan_v7_12b_pushes_best'
EPISODES = [(0.1, 0, False), (0.2, 0, False), (0.3, 0, False), (0.2, 1, True), (0.2, 2, True)]
SECONDS = 8.0


def run(model, norm, cfg0, speed, seed, randomized):
    from biped_rl.tasks.locomotion import BipedEnv, EnvConfig
    import os
    c = EnvConfig.from_dict(cfg0.to_dict())
    c.randomization.enabled = randomized
    env = BipedEnv(c.to_dict())
    cwd = os.getcwd()
    obs, _ = env.reset(seed=seed, options={'speed': speed})
    m, d, rb = env.model, env.data, env.robot
    jn = ['left_hip_roll', 'left_hip_pitch', 'left_knee', 'left_ankle', 'right_hip_roll', 'right_hip_pitch', 'right_knee', 'right_ankle']
    qadr = [m.jnt_qposadr[m.joint(n).id] for n in jn]
    weight = float(m.body_subtreemass[rb.root] * 9.81)
    R = {k: [] for k in ('t', 'q', 'rpy', 'base', 'com', 'foot', 'sole', 'force', 'vx')}
    y0, p0 = env.yaw(), d.qpos[:2].copy()
    fell = False
    for k in range(int(SECONDS / env.dt)):
        obs, _, term, _, info = env.step(model.predict(norm.normalize_obs(obs), deterministic=True)[0])
        Rm = env.root_rot()
        g = Rm.T @ np.array([0, 0, -1.0])
        soles, _ = env.soles()
        R['t'].append((k + 1) * env.dt)
        R['q'].append([d.qpos[a] for a in qadr])
        R['rpy'].append([math.atan2(-g[1], -g[2]), math.atan2(g[0], -g[2]), env.yaw()])   # roll + = left side up? (see doc)
        R['base'].append(d.qpos[0:3].copy())
        R['com'].append(d.subtree_com[rb.root].copy())
        R['foot'].append(d.xpos[rb.foot_bodies].copy())
        R['sole'].append(soles.copy())
        R['force'].append(env.foot_forces().copy())
        R['vx'].append(info.get('forward_velocity', np.nan))
        if term:
            fell = True
            break
    A = {k: np.asarray(v, float) for k, v in R.items()}
    A['weight_N'] = np.array(weight)
    return A, fell, (y0, p0)


def analyse(A, fell, start, speed, dt=0.02):
    y0, p0 = start
    c, s = math.cos(y0), math.sin(y0)
    fwd = lambda xy: c * (xy[..., 0] - p0[0]) + s * (xy[..., 1] - p0[1])
    lat = lambda xy: -s * (xy[..., 0] - p0[0]) + c * (xy[..., 1] - p0[1])
    W = float(A['weight_N'])
    F = A['force']
    loaded = F > 0.2 * W
    unloaded = F < 0.05 * W
    floor = np.min(A['sole'][:20, :, 2])
    clear = A['sole'][:, :, 2] - floor
    steps, liftoffs, lifts = [], [], [None, None]
    for k in range(len(F)):
        for leg in (0, 1):
            if lifts[leg] is None and unloaded[k, leg]:
                lifts[leg] = (k, 0.0)
            elif lifts[leg] is not None:
                k0, peak = lifts[leg]
                peak = max(peak, clear[k, leg])
                lifts[leg] = (k0, peak)
                if F[k, leg] > 0.1 * W:
                    air = (k - k0) * dt
                    if air >= 0.06 and peak >= 0.005:
                        other = 1 - leg
                        steps.append({'leg': leg, 't_lift': k0 * dt, 't_td': k * dt, 'air_s': air, 'clear_mm': 1000 * peak,
                                      'ahead_mm': 1000 * float(fwd(A['foot'][k, leg]) - fwd(A['foot'][k, other])),
                                      'step_mm': 1000 * float(fwd(A['foot'][k, leg]) - fwd(A['foot'][k0, leg]))})
                    lifts[leg] = None
    slip = 0.0
    for leg in (0, 1):
        dxy = np.linalg.norm(np.diff(A['foot'][:, leg, :2], axis=0), axis=1)
        slip += float(np.sum(dxy[loaded[1:, leg] & loaded[:-1, leg]]))
    T = len(F) * dt
    fwd_m = float(fwd(A['base'][-1, :2]))
    alt = sum(1 for a, b in zip(steps, steps[1:]) if a['leg'] != b['leg'])
    st = [x for x in steps if x['t_td'] > 1.5]                     # steady state
    width = 1000 * np.abs(lat(A['foot'][:, 0, :2]) - lat(A['foot'][:, 1, :2]))
    roll, pitch = np.degrees(A['rpy'][:, 0]), np.degrees(A['rpy'][:, 1])
    comlat = 1000 * lat(A['com'][:, :2])
    ss = A['t'] > 1.5
    if not ss.any():
        ss = A['t'] > 0
    single = float(np.mean((loaded[:, 0] ^ loaded[:, 1])[ss])) if ss.any() else float('nan')
    q = np.degrees(A['q'])
    return {'speed_cmd': speed, 'fell': fell, 'seconds': T, 'forward_m': fwd_m, 'speed_mps': fwd_m / T,
            'lateral_m': float(lat(A['base'][-1, :2])), 'steps': len(steps), 'alternating_steps': alt,
            'stance_slip_m': slip, 'slip_per_forward': slip / max(abs(fwd_m), 1e-3),
            'first_lift_s': steps[0]['t_lift'] if steps else None, 'first_step_leg': ['left', 'right'][steps[0]['leg']] if steps else None,
            'first_steps': steps[:3],
            'steady': {'cadence_steps_per_s': len(st) / max(T - 1.5, 1e-3), 'step_len_mm': float(np.mean([x['step_mm'] for x in st])) if st else None,
                       'ahead_mm': float(np.mean([x['ahead_mm'] for x in st])) if st else None,
                       'clear_mm': float(np.mean([x['clear_mm'] for x in st])) if st else None,
                       'air_s': float(np.mean([x['air_s'] for x in st])) if st else None, 'single_support_share': single,
                       'stance_width_mm': float(np.median(width[ss])) if ss.any() else None,
                       'roll_rms_deg': float(np.sqrt(np.mean(roll[ss] ** 2))), 'pitch_mean_deg': float(np.mean(pitch[ss])),
                       'pitch_rms_dev_deg': float(np.std(pitch[ss])), 'com_lat_amp_mm': float(np.ptp(comlat[ss]) / 2)},
            'startup_2s': {'roll_max_deg': float(np.max(np.abs(roll[A['t'] <= 2]))), 'pitch_change_max_deg': float(np.max(np.abs(pitch[A['t'] <= 2] - pitch[0]))),
                           'com_lat_max_mm': float(np.max(np.abs(comlat[A['t'] <= 2] - comlat[0]))),
                           'forward_mm': float(1000 * fwd(A['base'][min(99, len(F) - 1), :2]))},
            'joint_range_deg': {n: [float(q[:, i].min()), float(q[:, i].max())] for i, n in
                                enumerate(['L_hip_roll', 'L_hip_pitch', 'L_knee', 'L_ankle', 'R_hip_roll', 'R_hip_pitch', 'R_knee', 'R_ankle'])}}


def main():
    from biped_rl.runs import load_policy
    from biped_rl.tasks.locomotion import EnvConfig
    cfg = EnvConfig.load(CKPT)
    # the policy's OWN training servo model; with EnvConfig.use_measured_servos() it falls within 1.5 s at 0.2-0.3 m/s
    cfg.randomization.push_velocity = 0.0
    cfg.randomization.physics_curriculum = False
    model, norm = load_policy(CKPT, cfg)
    OUT.mkdir(parents=True, exist_ok=True)
    summ = []
    for speed, seed, rnd in EPISODES:
        A, fell, start = run(model, norm, cfg, speed, seed, rnd)
        name = f'juan_v{int(1000 * speed):03d}_s{seed}_{"rand" if rnd else "nom"}'
        np.savez_compressed(OUT / f'{name}.npz', **A)
        r = analyse(A, fell, start, speed)
        r['name'] = name
        summ.append(r)
        st = r['steady']
        print(f"{name}: fell {fell}, fwd {r['forward_m']:.2f} m ({r['speed_mps']:.3f} m/s), steps {r['steps']} (alt {r['alternating_steps']}), "
              f"slip/forward {r['slip_per_forward']:.2f}, cadence {st['cadence_steps_per_s']:.2f}/s, step {st['step_len_mm'] or 0:.0f} mm, "
              f"clear {st['clear_mm'] or 0:.1f} mm, width {st['stance_width_mm'] or 0:.0f} mm, roll RMS {st['roll_rms_deg']:.1f}, "
              f"pitch {st['pitch_mean_deg']:+.1f}, CoM lat amp {st['com_lat_amp_mm']:.0f} mm, first lift {r['first_lift_s']} s ({r['first_step_leg']})", flush=True)
    (OUT.parent / 'demos_summary.json').write_text(json.dumps(summ, indent=1, default=float))
    print(f'saved {OUT}')


if __name__ == '__main__':
    main()
