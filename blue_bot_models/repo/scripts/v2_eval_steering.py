#!/usr/bin/env python3
"""Pre-deployment steering / symmetry check in the robust hardware model (blue_bot_rl/v2/env_robust.py), identical
held-out randomized episodes for every policy. Checkpoints are only read.

Reports lateral displacement, physical yaw drift, speed tracking, and the LEFT-RIGHT commanded hip-pitch difference
early vs late (the progressive steering seen on the real robot: -1.6 deg -> -7.2 deg in 3.8 s). Also feeds a
corrupted HEADING observation (the real BNO055 runs NDOF fusion = magnetometer next to powered servos):
  drift : heading reading drifts 3 deg/s   step : heading reading jumps 10 deg at t = 2 s
Only the observation is corrupted; physics and rewards use the true yaw.

    .venv/bin/python scripts/v2_eval_steering.py runs_v2/walk_v2_speed_control runs_v2/walk_v2_robust_5m
"""
import json
import math
import multiprocessing as mp
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import numpy as np  # noqa: E402

SECONDS, TRIALS, SPEED = 8.0, 16, 0.025
_C = {}


def episode(task):
    run, eval_cfg, seed, heading = task
    from stable_baselines3 import PPO
    from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize
    from blue_bot_rl.v2.env_robust import BlueBotRobustEnv

    class Env(BlueBotRobustEnv):
        def actor_observation(self):
            t = self.episode.t if self.episode else 0.0
            bias = math.radians(3.0) * t if heading == 'drift' else (math.radians(10.0) if heading == 'step' and t >= 2.0 else 0.0)
            self.command.heading_target -= bias          # heading_error = yaw - target: the policy sees yaw + bias
            try:
                return super().actor_observation()
            finally:
                self.command.heading_target += bias

    if run not in _C:
        vn = VecNormalize.load(str(Path(run) / 'vecnormalize.pkl'), DummyVecEnv([lambda: BlueBotRobustEnv(eval_cfg)]))
        vn.training = False
        _C[run] = (PPO.load(str(Path(run) / 'final_model.zip'), device='cpu'), vn)
    model, vn = _C[run]
    env = Env(eval_cfg)
    env.ref_amp = 0.7325
    obs, _ = env.reset(seed=seed, options={'speed': SPEED})
    lr, ts, v = [], [], []
    while True:
        a, _ = model.predict(vn.normalize_obs(obs[None]), deterministic=True)
        obs, _, term, trunc, info = env.step(a[0])
        tq = np.degrees(env.episode.target_buf[-1])
        lr.append(tq[1] - tq[5])
        ts.append(env.episode.t)
        v.append(info['forward_velocity'])
        if term or trunc:
            m = info['episode_metrics']
            ts, lr = np.array(ts), np.array(lr)
            early, late = lr[(ts >= 1) & (ts < 2)].mean(), lr[ts >= max(ts.max() - 1, 1)].mean()
            return (run, heading), {'fwd_cm': 100 * m['forward_m'], 'lat_cm': 100 * m['lateral_m'], 'yaw_deg': m['yaw_drift_deg'],
                                    'speed': m['forward_speed_mps'], 'lr_early': early, 'lr_late': late,
                                    'fail': m['fell'] + m['broke'], 'seconds': m['seconds']}


def main():
    runs = sys.argv[1:]
    from blue_bot_rl.v2.config_v2 import V2Config
    from blue_bot_rl.v2.env_robust import make_robust
    cfg = V2Config.load(runs[-1])
    make_robust(cfg)
    cfg.base.episode_seconds = SECONDS
    ec = cfg.to_dict()
    tasks = [(r, ec, 990000 + i, h) for r in runs for h in ('true', 'drift', 'step') for i in range(TRIALS)]
    with mp.get_context('spawn').Pool(10) as pool:
        res = pool.map(episode, tasks, chunksize=2)
    print(f'robust randomized hardware model, {SECONDS:.0f} s at {SPEED} m/s, {TRIALS} held-out trials; heading observation: '
          'true / drifting 3 deg/s / 10 deg jump at 2 s')
    print(f'{"policy":24s} {"heading":7s} {"fwd cm":>6s} {"|lat| cm":>8s} {"lat max":>7s} {"|yaw|":>6s} {"yaw max":>7s} '
          f'{"spd err":>7s} {"L-R hipP 1-2s":>13s} {"last 1s":>8s} {"fails":>5s}')
    out = []
    for r in runs:
        for h in ('true', 'drift', 'step'):
            ms = [m for k, m in res if k == (r, h)]
            f = lambda k: float(np.mean([m[k] for m in ms]))
            row = {'policy': r, 'heading': h, 'fwd_cm': f('fwd_cm'), 'abs_lat_cm': float(np.mean([abs(m['lat_cm']) for m in ms])),
                   'lat_max_cm': float(max(abs(m['lat_cm']) for m in ms)), 'abs_yaw_deg': float(np.mean([abs(m['yaw_deg']) for m in ms])),
                   'yaw_max_deg': float(max(abs(m['yaw_deg']) for m in ms)),
                   'speed_err': float(np.mean([abs(m['speed'] - SPEED) for m in ms])),
                   'lr_early_abs': float(np.mean([abs(m['lr_early']) for m in ms])), 'lr_late_abs': float(np.mean([abs(m['lr_late']) for m in ms])),
                   'fails': int(sum(m['fail'] for m in ms))}
            out.append(row)
            print(f'{Path(r).name[:24]:24s} {h:7s} {row["fwd_cm"]:6.1f} {row["abs_lat_cm"]:8.1f} {row["lat_max_cm"]:7.1f} '
                  f'{row["abs_yaw_deg"]:6.1f} {row["yaw_max_deg"]:7.1f} {row["speed_err"]:7.3f} {row["lr_early_abs"]:13.1f} '
                  f'{row["lr_late_abs"]:8.1f} {row["fails"]:5d}')
    p = ROOT / 'results' / 'v2' / 'steering_eval.json'
    p.write_text(json.dumps(out, indent=1) + '\n')
    print(f'saved {p}')


if __name__ == '__main__':
    main()
