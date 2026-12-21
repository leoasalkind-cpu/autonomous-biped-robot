#!/usr/bin/env python3
"""MuJoCo validation of the FIRST FLOOR TRIAL: walk_v2_speed_control, 5 s at 0.025 m/s, single-bus timing (Mac only).

Bus model = tests/sim_single_bus_50hz.py with the continuous bus thread (writes wait up to one transaction:
compute_ms 3 = 1 ms inference + ~2 ms mean wait), 2.75-3 position reads per tick, extrapolated joint angles.
Also: the static weight-bearing check (hold home 2 s on the floor) and how often each floor stop rule would fire
on a NORMAL trial (false stops), so the thresholds are not set blindly.

    .venv/bin/python deploy/walk_v2_pi/tests/sim_floor_trial.py           # ~1 min
"""
import json
import math
import multiprocessing as mp
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np  # noqa: E402

import sim_single_bus_50hz as S  # noqa: E402

FLOOR = json.loads((S.HERE / 'floor_limits.json').read_text())
sys.path.insert(0, str(S.HERE))
from bluebot_deploy.tilt_rule import TiltRule  # noqa: E402  (2026-12-08: the launcher's shared floor tilt rule)
TILT = TiltRule.from_limits(FLOOR)
SECONDS = 5.0
SPEED = float(next((a.split('=')[1] for a in sys.argv[1:] if a.startswith('--speed=')), 0.025))


def run(task):
    name, bus, rand, seed = task
    from stable_baselines3 import PPO
    from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize
    from blue_bot_rl.v2.env_v2 import BlueBotV2Env
    if 'model' not in S._CACHE:
        S._CACHE['model'] = PPO.load(str(S.RUN / 'final_model.zip'), device='cpu')
    env, cfg = S.make_env(bus, SECONDS)
    if rand:
        cfg.base.randomization.enabled = True
        env.cfg.randomization.enabled = True
    if 'vn' not in S._CACHE:
        vn = VecNormalize.load(str(S.RUN / 'vecnormalize.pkl'), DummyVecEnv([lambda: BlueBotV2Env(cfg.to_dict())]))
        vn.training = False
        S._CACHE['vn'] = vn
    model, vn = S._CACHE['model'], S._CACHE['vn']
    obs, _ = env.reset(seed=seed, options={'speed': SPEED})
    x0 = env.data.qpos[0:2].copy()
    tilt_max = gyro_max = yaw_max = 0.0
    tilt_fired = False
    lag_since, stall = np.full(8, np.nan), False
    t_stop = None
    while True:
        a, _ = model.predict(vn.normalize_obs(obs[None]), deterministic=True)
        obs, _, term, trunc, info = env.step(a[0])
        g = env.gravity_robot()
        tilt_max = max(tilt_max, math.degrees(math.acos(float(np.clip(-g[2] / np.linalg.norm(g), -1, 1)))))
        gyro_max = max(gyro_max, float(np.linalg.norm(env.gyro_robot())))
        yaw_max = max(yaw_max, abs(math.degrees(env.heading_error())))
        tilt_fired |= TILT.check(g)[1] is not None
        if t_stop is None and (tilt_fired or np.linalg.norm(env.gyro_robot()) > FLOOR['max_gyro_rad_s']):
            t_stop = env.data.time
        cmd = env.applied if hasattr(env, 'applied') else env.episode.target
        err = np.degrees(np.abs(env.data.qpos[env.qpos_idx] - cmd))
        t = env.data.time
        for i in range(8):
            if err[i] > FLOOR['stall_lag_deg']:
                lag_since[i] = t if np.isnan(lag_since[i]) else lag_since[i]
                stall |= t - lag_since[i] >= FLOOR['stall_time_s']
            else:
                lag_since[i] = np.nan
        if term or trunc:
            m = info['episode_metrics']
            d = env.data.qpos[0:2] - x0
            return name, {'fell': m['fell'], 'broke': m['broke'], 'fwd_m': float(-d[1]), 'alt': m['alt_steps_per_s'],
                          'impact': m['max_impact_bw'], 'tilt': tilt_max, 'gyro': gyro_max, 'yaw': yaw_max, 'stall': stall,
                          'stop_tilt': tilt_fired, 'stop_gyro': gyro_max > FLOOR['max_gyro_rad_s'],
                          'stop_yaw': yaw_max > FLOOR['max_heading_error_deg'], 't_stop': t_stop,
                          't_end': float(env.episode.t), 'failed': bool(m['fell'] or m['broke'])}


def static_check(bus):
    """Hold the home crouch for 2 s with feet on the floor: joint sag and tilt."""
    env, _ = S.make_env(None, 3.0)
    env.reset(seed=1, options={'speed': 0.0})
    import mujoco
    home = env.home_joint
    sv = env.servo
    sag = 0.0
    for _ in range(int(2.0 / env.model.opt.timestep)):
        _, _, tau_c = env.servo_torque(home, None, 1.0 / sv.speed)
        env.data.ctrl[env.act_ids] = tau_c
        mujoco.mj_step(env.model, env.data)
        sag = max(sag, float(np.degrees(np.abs(env.data.qpos[env.qpos_idx] - home)).max()))
    g = env.gravity_robot()
    return {'max_joint_error_deg': sag, 'tilt_deg': math.degrees(math.acos(float(-g[2] / np.linalg.norm(g))))}


def M(lat):
    return {**S.B(2.75, 'extrap', lat), 'compute_ms': 3.0}


# servo dead time calibrated against the REAL measured 75-105 ms effective delay (tests/sim_delay_calibration.py:
# effective = dead time + ~30-35 ms) -> 45-70 ms. (name, bus, randomized physics, trials)
CONFIGS = [
    ('A trained timing, nominal physics', None, False, 16),
    ('M45 measured: 17 Hz fb, eff. ~75 ms', M(45), False, 16),
    ('M60 measured: 17 Hz fb, eff. ~95 ms', M(60), False, 16),
    ('M70 measured: 17 Hz fb, eff. ~105 ms', M(70), False, 16),
    ('R45 = M45 + randomized physics', M(45), True, 8),
    ('R60 = M60 + randomized physics', M(60), True, 8),
]


def main():
    tasks = [(n, b, r, s) for n, b, r, k in CONFIGS for s in range(910000, 910000 + k)]
    with mp.get_context('spawn').Pool(10) as pool:
        res = pool.map(run, tasks, chunksize=2)
    st = static_check(None)
    print(f'static check (home, 2 s on the floor): max joint error {st["max_joint_error_deg"]:.2f} deg, tilt {st["tilt_deg"]:.1f} deg')
    print(f'trials x {SECONDS:.0f} s at {SPEED} m/s; floor stop rules {FLOOR}')
    print(f'{"config":40s} {"fall":>4s} {"hwStop":>6s} {"fwd cm":>6s} {"alt/s":>5s} {"tiltMx":>6s} {"gyroMx":>6s} {"yawMx":>5s} '
          f'{"imp":>4s} | false stops: tilt gyro yaw stall')
    out = {'static': st, 'rows': []}
    for n, _, _, _ in CONFIGS:
        ms = [m for k, m in res if k == n]
        f = lambda k: float(np.mean([m[k] for m in ms]))
        mx = lambda k: float(max(m[k] for m in ms))
        cnt = lambda k: int(sum(bool(m[k]) for m in ms))
        row = {'config': n, 'falls': cnt('fell'), 'hw_stops': cnt('broke'), 'fwd_cm': 100 * f('fwd_m'), 'fwd_cm_min': 100 * min(m['fwd_m'] for m in ms),
               'alt': f('alt'), 'tilt_max': mx('tilt'), 'gyro_max': mx('gyro'), 'yaw_max': mx('yaw'), 'impact_max': mx('impact'),
               'false_stops': {k: cnt(k) for k in ('stop_tilt', 'stop_gyro', 'stop_yaw', 'stall')}}
        lead = [m['t_end'] - m['t_stop'] for m in ms if m['failed'] and m['t_stop'] is not None]
        row['failed_trials'] = cnt('failed')
        row['failures_caught_by_floor_rule'] = len(lead)
        row['stop_lead_before_failure_s'] = [round(x, 2) for x in lead]
        row['false_stops_on_successful_trials'] = sum(1 for m in ms if not m['failed'] and m['t_stop'] is not None)
        row['first_failure_s'] = sorted(round(m['t_end'], 2) for m in ms if m['failed'])
        out['rows'].append(row)
        fs = row['false_stops']
        print(f'{n:40s} {row["falls"]:4d} {row["hw_stops"]:6d} {row["fwd_cm"]:6.1f} {row["alt"]:5.2f} {row["tilt_max"]:6.1f} '
              f'{row["gyro_max"]:6.2f} {row["yaw_max"]:5.1f} {row["impact_max"]:4.1f} | {fs["stop_tilt"]:4d} {fs["stop_gyro"]:4d} '
              f'{fs["stop_yaw"]:3d} {fs["stall"]:5d}')
        if row['failed_trials'] or row['false_stops_on_successful_trials']:
            print(f'    failed {row["failed_trials"]} (at t = {row["first_failure_s"]} s), caught by tilt/gyro rule '
                  f'{row["failures_caught_by_floor_rule"]} with lead {row["stop_lead_before_failure_s"]} s; false stops on '
                  f'successful trials {row["false_stops_on_successful_trials"]}')
    p = S.HERE / 'logs' / f'sim_floor_trial_{SPEED}.json'
    p.write_text(json.dumps(out, indent=2) + '\n')
    print(f'saved {p}')


if __name__ == '__main__':
    main()
