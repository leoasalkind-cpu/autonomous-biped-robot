#!/usr/bin/env python3
"""Forward locomotion at 0.025 vs 0.05 m/s with the MEASURED timing (17 Hz joint feedback, ~95 ms effective
command->motion delay = 60 ms simulated dead time, see sim_delay_calibration.py), ankles >= -19.8 deg (ID 1).
Floors / backlash / randomized physics vs randomized sensors. 5 s trials, checkpoint only read.

    .venv/bin/python deploy/walk_v2_pi/tests/sim_speed_compare.py [--ref name=value ...]
"""
import json
import math
import multiprocessing as mp
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np  # noqa: E402

import sim_single_bus_50hz as S  # noqa: E402
from sim_forward_diagnosis import MEASURED  # noqa: E402

SECONDS, SEEDS = 5.0, range(930000, 930016)
SPEEDS = (0.025, 0.05)
REF_OVERRIDE = {}          # reference-gait parameter overrides (name -> value), e.g. lift_m


def set_physics_nominal(rc, nom_mu):
    rc.friction, rc.mass_scale, rc.total_mass_scale, rc.torso_mass_scale = (nom_mu, nom_mu), (1, 1), (1, 1), (1, 1)
    rc.com_offset, rc.servo_strength, rc.kp_scale, rc.kd_scale = 0.0, (1, 1), (1, 1), (1, 1)
    rc.armature_scale, rc.frictionloss_scale, rc.backlash, rc.floor_tilt_deg, rc.joint_offset = (1, 1), (1, 1), (0, 0), 0.0, 0.0


def set_sensors_clean(rc):
    rc.noise_gravity = rc.noise_gyro = rc.noise_yaw = rc.imu_tilt_bias_deg = rc.gyro_bias = 0.0
    rc.gyro_vibration, rc.obs_delay_steps = (0.0, 0.0), (0, 0)


def run(task):
    case, speed, seed, ref = task
    from stable_baselines3 import PPO
    from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize
    from blue_bot_rl.v2.env_v2 import BlueBotV2Env
    if 'model' not in S._CACHE:
        S._CACHE['model'] = PPO.load(str(S.RUN / 'final_model.zip'), device='cpu')
    env, cfg = S.make_env(MEASURED, SECONDS)
    gain = ref.get('residual_gain', 1.0)         # deploy-side scaling of the policy's correction (diagnostic)
    for k, v in ref.items():                     # reference-gait modification (policy unchanged)
        if k != 'residual_gain':
            setattr(env.reference.p, k, v)
    if 'vn' not in S._CACHE:
        vn = VecNormalize.load(str(S.RUN / 'vecnormalize.pkl'), DummyVecEnv([lambda: BlueBotV2Env(cfg.to_dict())]))
        vn.training = False
        S._CACHE['vn'] = vn
    model, vn = S._CACHE['model'], S._CACHE['vn']
    rc = env.cfg.randomization
    nom_mu = float(env.nominal['friction'][:, 0].max())
    if case.startswith('rand'):
        rc.enabled = True
        if case == 'rand physics only':
            set_sensors_clean(rc)
        elif case == 'rand sensors only':
            set_physics_nominal(rc, nom_mu)
        elif case.startswith('rand only '):          # one sensor effect alone
            set_physics_nominal(rc, nom_mu)
            keep = {k: getattr(rc, k) for k in ('imu_tilt_bias_deg', 'gyro_vibration', 'obs_delay_steps', 'gyro_bias',
                                                 'noise_gravity', 'noise_gyro')}
            set_sensors_clean(rc)
            for k in {'imu bias': ['imu_tilt_bias_deg'], 'gyro vibration': ['gyro_vibration'],
                      'obs delay': ['obs_delay_steps'], 'imu noise': ['noise_gravity', 'noise_gyro', 'gyro_bias'],
                      'per-servo 5% spread': []}[case[10:]]:
                setattr(rc, k, keep[k])
    obs, _ = env.reset(seed=seed, options={'speed': speed})
    if case.startswith('floor'):
        mu = 0.6 if 'normal' in case else 1.2
        env.model.geom_friction[:, 0] = env.nominal['friction'][:, 0] * mu / nom_mu
        env.servo.backlash = np.full(env.nu, 0.017)
    x0 = env.data.qpos[0:2].copy()
    track, clipped = [], 0
    while True:
        a, _ = model.predict(vn.normalize_obs(obs[None]), deterministic=True)
        obs, _, term, trunc, info = env.step(a[0] * gain)
        if env.episode.t > 1.0:
            track.append(float(np.degrees(np.abs(env.data.qpos[env.qpos_idx] - env.episode.target_buf[-1])).mean()))
        if term or trunc:
            m = info['episode_metrics']
            d = env.data.qpos[0:2] - x0
            return (case, speed), {'fwd_cm': float(-d[1] * 100), 'fell': m['fell'], 'broke': m['broke'],
                                   'real_steps': m['real_steps'], 'alt_steps': m['alternating_steps'], 'liftoffs': m['liftoffs'],
                                   'clear_mm': m['mean_step_clearance_mm'], 'slip_mm': 1000 * m['stance_slip_m'],
                                   'tilt': m['max_tilt_deg'], 'impact': m['max_impact_bw'], 'track': float(np.mean(track)),
                                   'ref_clipped': float(env.v2.ref_clipped)}


CASES = ['nominal', 'floor normal mu0.6 + backlash 1deg', 'floor sticky mu1.2 + backlash 1deg',
         'rand full', 'rand physics only', 'rand sensors only',
         'rand only imu bias', 'rand only gyro vibration', 'rand only obs delay', 'rand only imu noise',
         'rand only per-servo 5% spread']


def main():
    ref = {}
    for a in sys.argv[1:]:
        if a.startswith('--ref='):
            k, v = a[6:].split('=')
            ref[k] = float(v)
    only = [a for a in sys.argv[1:] if not a.startswith('--')]
    cases = [c for c in CASES if not only or c in only]
    tasks = [(c, sp, s, ref) for c in cases for sp in SPEEDS for s in SEEDS]
    with mp.get_context('spawn').Pool(10) as pool:
        res = pool.map(run, tasks, chunksize=2)
    print(f'measured timing, {SECONDS:.0f} s, {len(SEEDS)} trials per row, reference overrides {ref or "none"}')
    print(f'{"case":36s} {"v":>5s} {"fwd cm":>6s} {"min":>5s} {"steps":>5s} {"alt":>4s} {"lift":>4s} {"clr":>4s} {"slip":>5s} '
          f'{"tilt":>5s} {"imp":>4s} {"trk":>4s} {"falls":>5s} {"stops":>5s} {">=3cm":>6s}')
    out = []
    for c in cases:
        for sp in SPEEDS:
            ms = [m for k, m in res if k == (c, sp)]
            f = lambda k: float(np.mean([m[k] for m in ms]))
            row = {'case': c, 'speed': sp, **{k: f(k) for k in ms[0]}, 'fwd_min': min(m['fwd_cm'] for m in ms),
                   'tilt_max': max(m['tilt'] for m in ms), 'impact_max': max(m['impact'] for m in ms),
                   'falls': int(sum(m['fell'] for m in ms)), 'stops': int(sum(m['broke'] for m in ms)), 'ref': ref,
                   'n_fwd3': int(sum(m['fwd_cm'] >= 3.0 for m in ms)), 'n': len(ms)}
            out.append(row)
            print(f'{c:36s} {sp:5.3f} {row["fwd_cm"]:6.1f} {row["fwd_min"]:5.1f} {row["real_steps"]:5.1f} {row["alt_steps"]:4.1f} '
                  f'{row["liftoffs"]:4.1f} {row["clear_mm"]:4.1f} {row["slip_mm"]:5.1f} {row["tilt_max"]:5.1f} '
                  f'{row["impact_max"]:4.1f} {row["track"]:4.1f} {row["falls"]:5d} {row["stops"]:5d} {row["n_fwd3"]:3d}/{row["n"]}')
    tag = '_'.join(f'{k}{v}' for k, v in ref.items()) or 'base'
    (S.HERE / 'logs' / f'sim_speed_compare_{tag}.json').write_text(json.dumps(out, indent=1) + '\n')


if __name__ == '__main__':
    main()
