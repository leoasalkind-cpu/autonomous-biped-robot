#!/usr/bin/env python3
"""Which simulated servo dead time reproduces the REAL measured command->motion delay (75-105 ms)?

The robot's report (ppo_suspended_test.latency_estimate) is the TOTAL effective delay: bus wait + wire + servo dead
time + move-time interpolation + the servo's tracking lag + read timestamping. The sim parameter servo_latency_ms
is only the dead time; the simulated servo dynamics add lag on top. So: run the SUSPENDED test in MuJoCo (base held
in the air, as on the real stand), with the single-bus model, and apply the SAME estimator to the simulated
commands and timestamped reads, for several dead times.

    .venv/bin/python deploy/walk_v2_pi/tests/sim_delay_calibration.py
"""
import json
import multiprocessing as mp
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np  # noqa: E402

import sim_single_bus_50hz as S  # noqa: E402

LATENCIES = (10, 20, 40, 60, 80)


def suspended(lat):
    from stable_baselines3 import PPO
    from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize
    from blue_bot_rl.v2.env_v2 import BlueBotV2Env
    from ppo_suspended_test import latency_estimate
    from bluebot_deploy.servo_map import ServoMap
    bus = {**S.B(2.75, 'extrap', lat), 'compute_ms': 3.0}
    env, cfg = S.make_env(bus, 6.0)
    model = PPO.load(str(S.RUN / 'final_model.zip'), device='cpu')
    vn = VecNormalize.load(str(S.RUN / 'vecnormalize.pkl'), DummyVecEnv([lambda: BlueBotV2Env(cfg.to_dict())]))
    vn.training = False
    obs, _ = env.reset(seed=5, options={'speed': 0.025})
    base = env.data.qpos[0:7].copy()
    base[2] += 0.08                                   # hanging: feet ~8 cm above the floor
    orig = env.servo_torque

    def held(target, slack, inv_speed):               # fixed base, as on the stand
        env.data.qpos[0:7] = base
        env.data.qvel[0:6] = 0.0
        return orig(target, slack, inv_speed)
    env.servo_torque = held
    ticks = []
    for _ in range(250):
        t_cmd = env.data.time
        a, _ = model.predict(vn.normalize_obs(obs[None]), deterministic=True)
        obs, _, term, trunc, _ = env.step(a[0])
        ticks.append({'cmd_stamp': t_cmd, 'q_cmd': env.episode.target_buf[-1].tolist(),
                      'meas_stamp': env.fb_t.tolist(), 'q_meas': env.fb_q.tolist()})
        if term or trunc:
            break
    cfgd = json.loads((S.HERE / 'artifacts' / 'deploy_config.json').read_text())
    est = latency_estimate(ticks, ServoMap(cfgd))
    d = [v['delay_ms'] for v in est.values()] if est else []
    return lat, {'per_joint': est, 'min': min(d), 'max': max(d), 'median': float(np.median(d))}


def main():
    with mp.get_context('spawn').Pool(len(LATENCIES)) as pool:
        res = pool.map(suspended, LATENCIES)
    print('suspended, in the air, 0.025 m/s, single bus 2.75 reads/tick; estimator = the robot\'s latency_estimate')
    for lat, r in res:
        print(f'servo dead time {lat:3d} ms -> measured-style effective delay median {r["median"]:.0f} ms '
              f'(joints {r["min"]}-{r["max"]} ms)')
    (S.HERE / 'logs' / 'sim_delay_calibration.json').write_text(json.dumps({str(k): v for k, v in res}, indent=1) + '\n')


if __name__ == '__main__':
    main()
