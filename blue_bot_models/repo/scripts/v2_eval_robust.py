#!/usr/bin/env python3
"""Compare policies on IDENTICAL held-out randomizations in the robust hardware model (blue_bot_rl/v2/env_robust.py:
single-bus 50 Hz commands, ~15-19 Hz timestamped joint feedback, 65-110 ms effective servo delay, per-servo
variation, friction, backlash, IMU bias/noise/timing). Every policy sees the same episodes (same seeds -> same
physics, bus and command draws). Checkpoints are only read.

    .venv/bin/python scripts/v2_eval_robust.py runs_v2/walk_v2_speed_control runs_v2/<new_run> [--trials 24 --seconds 8]
"""
import argparse
import json
import math
import multiprocessing as mp
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402

SPEEDS = (0.0, 0.025, 0.05)
_C = {}


def episode(task):
    run, eval_cfg, speed, seed, randomized = task
    from stable_baselines3 import PPO
    from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize
    from blue_bot_rl.v2.env_robust import BlueBotRobustEnv
    if run not in _C:
        env0 = BlueBotRobustEnv(eval_cfg)
        vn = VecNormalize.load(str(Path(run) / 'vecnormalize.pkl'), DummyVecEnv([lambda: BlueBotRobustEnv(eval_cfg)]))
        vn.training = False
        _C[run] = (PPO.load(str(Path(run) / 'final_model.zip'), device='cpu'), vn, json.loads((Path(run) / 'curriculum.json').read_text()))
        del env0
    model, vn, cur = _C[run]
    env = BlueBotRobustEnv(eval_cfg)
    env.cfg.randomization.enabled = randomized
    env.ref_amp, env.imitation_weight = cur['ref_amp'], cur.get('imitation_weight', env.imitation_weight)
    obs, _ = env.reset(seed=seed, options={'speed': speed})
    lim_viol, t = 0, 0
    while True:
        a, _ = model.predict(vn.normalize_obs(obs[None]), deterministic=True)
        obs, _, term, trunc, info = env.step(a[0])
        q = env.data.qpos[env.qpos_idx]
        lim_viol += int(np.any(q < env.joint_lo - math.radians(1)) or np.any(q > env.joint_hi + math.radians(1)))
        t += 1
        if term or trunc:
            m = info['episode_metrics']
            secs = max(m['seconds'], 1e-9)
            return (run, randomized, speed), {
                'fwd_cm': 100 * m['forward_m'], 'speed_mps': m['forward_speed_mps'], 'fell': m['fell'], 'broke': m['broke'],
                'alt_per_s': m['alternating_steps'] / secs, 'real_steps': m['real_steps'], 'liftoffs': m['liftoffs'],
                'clear_mm': m['mean_step_clearance_mm'], 'slip_mm_per_s': 1000 * m['stance_slip_m'] / secs,
                'impact_bw': m['max_impact_bw'], 'tilt': m['max_tilt_deg'], 'lim_viol_ticks': lim_viol,
                'yaw_drift_deg': abs(m['yaw_drift_deg']), 'seconds': secs}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('runs', nargs='+')
    ap.add_argument('--trials', type=int, default=24)
    ap.add_argument('--seconds', type=float, default=8.0)
    ap.add_argument('--seed0', type=int, default=990000, help='held-out seeds (training uses small seeds)')
    ap.add_argument('--out', default=str(ROOT / 'results' / 'v2' / 'robust_eval.json'))
    args = ap.parse_args()
    from blue_bot_rl.v2.config_v2 import V2Config
    from blue_bot_rl.v2.env_robust import make_robust
    cfg = V2Config.load(args.runs[0])
    make_robust(cfg, {k: v for k, v in V2Config.load(args.runs[-1]).robust.items()})    # identical model for all
    cfg.base.episode_seconds = args.seconds
    eval_cfg = cfg.to_dict()
    tasks = [(r, eval_cfg, sp, args.seed0 + i, rnd) for r in args.runs for rnd in (False, True) for sp in SPEEDS
             for i in range(args.trials if rnd else max(4, args.trials // 4))]
    with mp.get_context('spawn').Pool(10) as pool:
        res = pool.map(episode, tasks, chunksize=2)
    out = []
    print(f'robust hardware model, {args.seconds:.0f} s episodes, held-out seeds from {args.seed0}')
    print(f'{"policy":28s} {"physics":10s} {"cmd":>5s} {"fwd cm":>6s} {"m/s":>6s} {">=3cm":>6s} {"alt/s":>5s} {"clr":>5s} '
          f'{"slip":>5s} {"imp":>4s} {"tilt":>5s} {"limV":>4s} {"falls":>5s} {"stops":>5s}')
    for r in args.runs:
        for rnd in (False, True):
            for sp in SPEEDS:
                ms = [m for k, m in res if k == (r, rnd, sp)]
                f = lambda k: float(np.mean([m[k] for m in ms]))
                ok = sum(m['fwd_cm'] >= 3.0 for m in ms) if sp > 0 else sum(abs(m['fwd_cm']) < 3.0 for m in ms)
                row = {'policy': r, 'randomized': rnd, 'cmd': sp, 'n': len(ms), 'fwd_cm': f('fwd_cm'), 'speed_mps': f('speed_mps'),
                       'share_ok': ok / len(ms), 'alt_per_s': f('alt_per_s'), 'clear_mm': f('clear_mm'),
                       'slip_mm_per_s': f('slip_mm_per_s'), 'impact_max_bw': max(m['impact_bw'] for m in ms),
                       'tilt_max': max(m['tilt'] for m in ms), 'lim_viol_ticks': int(sum(m['lim_viol_ticks'] for m in ms)),
                       'falls': int(sum(m['fell'] for m in ms)), 'stops': int(sum(m['broke'] for m in ms))}
                out.append(row)
                print(f'{Path(r).name[:28]:28s} {"randomized" if rnd else "nominal":10s} {sp:5.3f} {row["fwd_cm"]:6.1f} '
                      f'{row["speed_mps"]:6.3f} {ok:3d}/{len(ms):<2d} {row["alt_per_s"]:5.2f} {row["clear_mm"]:5.1f} '
                      f'{row["slip_mm_per_s"]:5.1f} {row["impact_max_bw"]:4.1f} {row["tilt_max"]:5.1f} {row["lim_viol_ticks"]:4d} '
                      f'{row["falls"]:5d} {row["stops"]:5d}')
    print('>=3cm: share of trials moving >= 3 cm forward (cmd > 0) or staying within 3 cm (cmd 0)')
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(out, indent=1) + '\n')
    print(f'saved {args.out}')


if __name__ == '__main__':
    main()
