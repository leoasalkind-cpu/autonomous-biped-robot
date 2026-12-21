#!/usr/bin/env python3
"""Fit the simulated servo (stiffness, joint friction, dead time) to the REAL floor log: measured/commanded joint
range ratios and the command->measured delay, computed by the SAME analysis (analyze_floor_log.analyze) on a
simulated floor trial logged like the robot. Checkpoint only read.

    .venv/bin/python deploy/walk_v2_pi/tests/sim_fit_servo.py ../../pi_floor_logs/ppo_floor_20261120_151348.json
"""
import itertools
import json
import multiprocessing as mp
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np  # noqa: E402

import sim_single_bus_50hz as S  # noqa: E402

KEYS = ['left_hip_pitch', 'left_knee', 'right_hip_pitch', 'right_knee', 'left_ankle', 'right_ankle']


def sim_trial(task):
    kp, floss, dead, speed, ticks_n, slack = task
    sys.path.insert(0, str(S.HERE))
    from stable_baselines3 import PPO
    from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize
    from blue_bot_rl.v2.env_v2 import BlueBotV2Env
    from analyze_floor_log import analyze
    env, cfg = S.make_env({**S.B(2.75, 'extrap', dead), 'compute_ms': 3.0}, ticks_n * 0.02 + 0.5)
    model = PPO.load(str(S.RUN / 'final_model.zip'), device='cpu')
    vn = VecNormalize.load(str(S.RUN / 'vecnormalize.pkl'), DummyVecEnv([lambda: BlueBotV2Env(cfg.to_dict())]))
    vn.training = False
    obs, _ = env.reset(seed=7, options={'speed': speed})
    env.servo.kp = env.servo.kp * kp
    env.model.dof_frictionloss[env.dof_idx] = floss          # absolute joint friction [Nm]
    env.servo.backlash = np.full(env.nu, slack)             # deadband [rad]
    ticks = []
    for k in range(ticks_n):
        t_cmd = env.data.time
        a, _ = model.predict(vn.normalize_obs(obs[None]), deterministic=True)
        obs, _, term, trunc, _ = env.step(a[0])
        ticks.append({'t': k * 0.02, 'cmd_stamp': t_cmd, 'q_cmd': env.episode.target_buf[-1].tolist(),
                      'meas_stamp': env.fb_t.tolist(), 'q_meas': env.fb_q.tolist()})
        if term or trunc:
            break
    d = json.loads((S.HERE / 'artifacts' / 'deploy_config.json').read_text())
    r = analyze({'ticks': ticks, 'args': {}, 'events': []}, d['reference_params']['period'], d['joint_order_physical'], verbose=False)
    return (kp, floss, dead, slack), r


def main():
    real_log = json.loads(Path(sys.argv[1]).read_text())
    sys.path.insert(0, str(S.HERE))
    from analyze_floor_log import analyze
    d = json.loads((S.HERE / 'artifacts' / 'deploy_config.json').read_text())
    real = analyze(real_log, d['reference_params']['period'], d['joint_order_physical'], verbose=False)
    n = len(real_log['ticks'])
    grid = list(itertools.product((1.0, 0.7, 0.5), (0.0, 0.03), (45,), (0.0, 0.017, 0.035)))
    with mp.get_context('spawn').Pool(10) as pool:
        res = pool.map(sim_trial, [(kp, fl, dd, real_log['args']['command'], n, sl) for kp, fl, dd, sl in grid])
    rv = np.array([real['joint_amp_ratio'][k] for k in KEYS])
    print('real: ' + ' '.join(f'{k} {v:.2f}' for k, v in zip(KEYS, rv)) + f"  delay median {real['delay_ms']['median']:.0f} ms")
    rows = []
    for (kp, fl, dd, sl), r in res:
        sv = np.array([r['joint_amp_ratio'][k] for k in KEYS])
        err = float(np.sqrt(np.mean((sv - rv) ** 2)))
        de = r.get('delay_ms', {}).get('median', np.nan)
        rows.append((err + abs(de - real['delay_ms']['median']) / 200, kp, fl, dd, sv, de, sl))
    rows.sort(key=lambda x: x[0])
    for sc, kp, fl, dd, sv, de, sl in rows:
        print(f'kp x{kp:4.2f} friction {fl:4.2f} Nm backlash {sl:.3f} dead {dd} ms: ' + ' '.join(f'{v:.2f}' for v in sv) + f'  delay {de:.0f} ms  score {sc:.3f}')
    best = rows[0]
    (S.HERE / 'tests' / 'servo_fit.json').write_text(json.dumps({'kp_scale': best[1], 'frictionloss_nm': best[2], 'backlash_rad': best[6],
                                                                 'dead_time_ms': best[3], 'real': real['joint_amp_ratio'],
                                                                 'real_delay_ms': real['delay_ms']}, indent=1) + '\n')


if __name__ == '__main__':
    main()
