#!/usr/bin/env python3
"""Why does Blue Bot step in place? One physical mismatch at a time (training-randomization extremes), the overhead
support (weight unloading + pendulum pull-back), at the MEASURED timing (17 Hz feedback, ~95 ms effective delay).
5 s at 0.025 m/s, checkpoint only read.

    .venv/bin/python deploy/walk_v2_pi/tests/sim_forward_diagnosis.py [name ...]
"""
import json
import math
import multiprocessing as mp
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np  # noqa: E402

import sim_single_bus_50hz as S  # noqa: E402

SECONDS, SPEED, SEEDS = 5.0, 0.025, range(920000, 920004)
MEASURED = {**S.B(2.75, 'extrap', 60), 'compute_ms': 3.0}


def rot_x(deg):
    a = math.radians(deg)
    return np.array([[1, 0, 0], [0, math.cos(a), -math.sin(a)], [0, math.sin(a), math.cos(a)]])


def perturb(env, kind, val):
    m, sv, di, root = env.model, env.servo, env.dof_idx, env.root
    if kind == 'friction':
        m.geom_friction[:, 0] = env.nominal['friction'][:, 0] * val / env.nominal['friction'][:, 0].max()
    elif kind == 'kp':
        sv.kp = sv.kp * val
    elif kind == 'backlash':
        sv.backlash = np.full(env.nu, val)
    elif kind == 'frictionloss':
        m.dof_frictionloss[di] *= val
    elif kind == 'armature':
        m.dof_armature[di] *= val
    elif kind == 'mass':
        m.body_mass[:] *= val
        m.body_mass[root] *= 1.25 if val > 1 else 1.0
    elif kind == 'strength':
        sv.stall, sv.speed = sv.stall * val, sv.speed * val
    elif kind == 'com_y':                      # + = toward +Y = BACKWARD (forward is -Y)
        m.body_ipos[root, 1] += val
    elif kind == 'slope':                      # + = uphill when walking forward (-Y)
        g = np.linalg.norm(m.opt.gravity)
        a = math.radians(val)
        m.opt.gravity[:] = [0.0, -g * math.sin(a), -g * math.cos(a)]
    elif kind == 'imu_pitch':                  # IMU mounting/calibration error about the lateral axis
        env.domain.imu_tilt = rot_x(val)
    elif kind == 'pitch_zero':                 # hip-pitch zero error, both legs, rad
        sv.joint_offset = np.zeros(env.nu)
        sv.joint_offset[[1, 5]] = val


def run(task):
    name, kind, val, seed = task
    from stable_baselines3 import PPO
    from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize
    from blue_bot_rl.v2.env_v2 import BlueBotV2Env
    if 'model' not in S._CACHE:
        S._CACHE['model'] = PPO.load(str(S.RUN / 'final_model.zip'), device='cpu')
    env, cfg = S.make_env(MEASURED, SECONDS)
    if 'vn' not in S._CACHE:
        vn = VecNormalize.load(str(S.RUN / 'vecnormalize.pkl'), DummyVecEnv([lambda: BlueBotV2Env(cfg.to_dict())]))
        vn.training = False
        S._CACHE['vn'] = vn
    model, vn = S._CACHE['model'], S._CACHE['vn']
    obs, _ = env.reset(seed=seed, options={'speed': SPEED})
    if kind.startswith('support'):
        unload, length = val
        W = float(sum(env.model.body_mass)) * 9.81
        anchor = env.data.qpos[0:2].copy()
        orig = env.servo_torque

        def with_support(target, slack, inv_speed):
            d = env.data.qpos[0:2] - anchor          # line from an anchor above the start point
            f = np.zeros(6)
            f[2] = unload * W
            f[0:2] = -unload * W * d / length       # pendulum: horizontal pull back toward the anchor
            env.data.xfrc_applied[env.root] = f
            return orig(target, slack, inv_speed)
        env.servo_torque = with_support
    elif kind != 'none':
        perturb(env, kind, val)
    x0 = env.data.qpos[0:2].copy()
    knee_err, pitch, hp_err = [], [], []
    while True:
        a, _ = model.predict(vn.normalize_obs(obs[None]), deterministic=True)
        obs, _, term, trunc, info = env.step(a[0])
        if env.episode.t > 1.0:                      # after the 1 s ramp
            e = np.degrees(env.episode.target_buf[-1] - env.data.qpos[env.qpos_idx])
            knee_err.append(np.abs(e[[2, 6]]).mean())   # commanded minus actual knee bend (load sag)
            hp_err.append(np.abs(e[[1, 5]]).mean())
            g = env.gravity_robot()
            pitch.append(math.degrees(math.atan2(g[0], -g[2])))
        if term or trunc:
            m = info['episode_metrics']
            d = env.data.qpos[0:2] - x0
            return name, {'fwd_cm': float(-d[1] * 100), 'fell': m['fell'], 'broke': m['broke'],
                          'alt': m['alt_steps_per_s'], 'clear_mm': m.get('mean_step_clearance_mm', float('nan')),
                          'tilt': m['max_tilt_deg'], 'knee_err': float(np.mean(knee_err)) if knee_err else float('nan'),
                          'hp_err': float(np.mean(hp_err)) if hp_err else float('nan'),
                          'pitch': float(np.mean(pitch)) if pitch else float('nan')}


CASES = [
    ('nominal', 'none', None),
    ('friction 0.5', 'friction', 0.5), ('kp x0.7', 'kp', 0.7), ('kp x1.3', 'kp', 1.3),
    ('backlash 1 deg', 'backlash', 0.017), ('joint friction x2', 'frictionloss', 2.0), ('armature x1.5', 'armature', 1.5),
    ('mass x1.15 (torso x1.44)', 'mass', 1.15), ('servo strength x0.85', 'strength', 0.85),
    ('COM 15 mm back', 'com_y', 0.015), ('COM 15 mm forward', 'com_y', -0.015),
    ('slope 3 deg uphill', 'slope', 3.0),
    ('IMU pitch +2.5 deg', 'imu_pitch', 2.5), ('IMU pitch -2.5 deg', 'imu_pitch', -2.5),
    ('hip-pitch zero +0.03 rad', 'pitch_zero', 0.03), ('hip-pitch zero -0.03 rad', 'pitch_zero', -0.03),
    ('support: 20% unload, 0.5 m line', 'support', (0.2, 0.5)),
    ('support: 40% unload, 0.5 m line', 'support', (0.4, 0.5)),
    ('support: 40% unload, 0.2 m line', 'support', (0.4, 0.2)),
    ('support: 10% unload, 1.0 m line', 'support', (0.1, 1.0)),
    ('support: 25% unload, 0.3 m line', 'support', (0.25, 0.3)),
]


def main():
    only = sys.argv[1:]
    cases = [c for c in CASES if not only or c[0] in only]
    tasks = [(n, k, v, s) for n, k, v in cases for s in SEEDS]
    with mp.get_context('spawn').Pool(10) as pool:
        res = pool.map(run, tasks, chunksize=2)
    print(f'measured timing (17 Hz feedback, ~95 ms effective), {SECONDS:.0f} s at {SPEED} m/s, {len(SEEDS)} trials each')
    print(f'{"case":34s} {"fwd cm":>6s} {"min":>5s} {"alt/s":>5s} {"clr mm":>6s} {"tilt":>5s} {"falls":>5s} {"stops":>5s} {"kneeErr":>7s} {"hipErr":>6s} {"pitch":>6s}')
    out = []
    for n, _, _ in cases:
        ms = [m for k, m in res if k == n]
        f = lambda k: float(np.mean([m[k] for m in ms]))
        row = {'case': n, 'fwd_cm': f('fwd_cm'), 'fwd_min': min(m['fwd_cm'] for m in ms), 'alt': f('alt'),
               'clear_mm': f('clear_mm'), 'tilt': max(m['tilt'] for m in ms), 'falls': int(sum(m['fell'] for m in ms)),
               'stops': int(sum(m['broke'] for m in ms)), 'knee_err': f('knee_err'), 'hp_err': f('hp_err'), 'pitch': f('pitch')}
        out.append(row)
        print(f'{n:34s} {row["fwd_cm"]:6.1f} {row["fwd_min"]:5.1f} {row["alt"]:5.2f} {row["clear_mm"]:6.1f} {row["tilt"]:5.1f} '
              f'{row["falls"]:5d} {row["stops"]:5d} {row["knee_err"]:7.2f} {row["hp_err"]:6.2f} {row["pitch"]:6.2f}')
    (S.HERE / 'logs' / 'sim_forward_diagnosis.json').write_text(json.dumps(out, indent=1) + '\n')


def reference_main():
    cases = [('nominal floor', 'none', None), ('support 40% / 0.2 m (stepping in place)', 'support', (0.4, 0.2))]
    with mp.get_context('spawn').Pool(2) as pool:
        res = dict(pool.map(reference_log, cases))
    for n, r in res.items():
        print(n, json.dumps({k: r[k] for k in ('feet', 'joint_amp_ratio', 'hip_roll_sway_deg', 'delay_ms', 'imu',
                                               'sim_forward_cm (ground truth, sim only)') if k in r}, indent=1))
    keep = {n: {k: r[k] for k in ('feet', 'hip_roll_sway_deg', 'delay_ms', 'imu', 'sim_forward_cm (ground truth, sim only)')
                if k in r} for n, r in res.items()}
    (S.HERE / 'tests' / 'sim_floor_reference.json').write_text(json.dumps(keep, indent=1) + '\n')



def reference_log(task):
    """One simulated floor trial logged like the robot does -> analyze_floor_log.analyze()."""
    name, kind, val = task
    sys.path.insert(0, str(S.HERE))
    from stable_baselines3 import PPO
    from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize
    from blue_bot_rl.v2.env_v2 import BlueBotV2Env
    from analyze_floor_log import analyze
    env, cfg = S.make_env(MEASURED, SECONDS)
    model = PPO.load(str(S.RUN / 'final_model.zip'), device='cpu')
    vn = VecNormalize.load(str(S.RUN / 'vecnormalize.pkl'), DummyVecEnv([lambda: BlueBotV2Env(cfg.to_dict())]))
    vn.training = False
    obs, _ = env.reset(seed=920000, options={'speed': SPEED})
    if kind == 'support':
        unload, length = val
        W = float(sum(env.model.body_mass)) * 9.81
        anchor = env.data.qpos[0:2].copy()
        orig = env.servo_torque

        def with_support(target, slack, inv_speed):
            f = np.zeros(6)
            f[2] = unload * W
            f[0:2] = -unload * W * (env.data.qpos[0:2] - anchor) / length
            env.data.xfrc_applied[env.root] = f
            return orig(target, slack, inv_speed)
        env.servo_torque = with_support
    ticks, x0 = [], env.data.qpos[0:2].copy()
    for k in range(int(SECONDS / 0.02)):
        t_cmd = env.data.time
        a, _ = model.predict(vn.normalize_obs(obs[None]), deterministic=True)
        obs, _, term, trunc, _ = env.step(a[0])
        ticks.append({'t': k * 0.02, 'cmd_stamp': t_cmd, 'q_cmd': env.episode.target_buf[-1].tolist(),
                      'meas_stamp': env.fb_t.tolist(), 'q_meas': env.fb_q.tolist(),
                      'grav': env.gravity_robot().tolist(), 'gyro': env.gyro_robot().tolist()})
        if term or trunc:
            break
    dcfg = json.loads((S.HERE / 'artifacts' / 'deploy_config.json').read_text())
    log = {'mode': 'sim', 'args': {'command': SPEED}, 'ticks': ticks, 'events': [{'reason': 'test complete'}]}
    r = analyze(log, dcfg['reference_params']['period'], dcfg['joint_order_physical'], verbose=False)
    r['sim_forward_cm (ground truth, sim only)'] = float(-(env.data.qpos[1] - x0[1]) * 100)
    return name, r


if __name__ == '__main__':
    reference_main() if '--reference' in sys.argv else main()
