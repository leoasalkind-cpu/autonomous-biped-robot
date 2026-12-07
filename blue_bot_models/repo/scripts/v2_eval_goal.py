#!/usr/bin/env python3
"""Target-reaching evaluation (blue_bot_rl/v2/env_goal.py): every policy walks to a target D m straight ahead,
driven by the same open-loop goal controller, on IDENTICAL held-out randomized episodes (robust hardware model +
widened joint-zero / CoM / IMU-bias randomization + the real floor stop rules). Checkpoints are only read.

    .venv/bin/python scripts/v2_eval_goal.py runs_v2/walk_v2_robust_5m runs_v2/<goal_run> [--target 1.0 --trials 24]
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

_C = {}


def episode(task):
    run, cfg_d, target, seed, randomized = task
    from stable_baselines3 import PPO
    from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize
    from blue_bot_rl.v2.env_goal import BlueBotGoalEnv
    if run not in _C:
        vn = VecNormalize.load(str(Path(run) / 'vecnormalize.pkl'), DummyVecEnv([lambda: BlueBotGoalEnv(cfg_d)]))
        vn.training = False
        _C[run] = (PPO.load(str(Path(run) / 'final_model.zip'), device='cpu'), vn)
    model, vn = _C[run]
    env = BlueBotGoalEnv(cfg_d)
    env.ref_amp = 0.7325
    env.cfg.randomization.enabled = randomized
    env.eval_distance = target
    obs, _ = env.reset(seed=seed, options={'target_m': target})
    lim = 0
    while True:
        a, _ = model.predict(vn.normalize_obs(obs[None]), deterministic=True)
        obs, _, term, trunc, info = env.step(a[0])
        q = env.data.qpos[env.qpos_idx]
        lim += int(np.any(q < env.joint_lo - math.radians(1)) or np.any(q > env.joint_hi + math.radians(1)))
        if term or trunc:
            m = info['episode_metrics']
            secs = max(m['seconds'], 1e-9)
            return (run, randomized), {k: m[k] for k in ('reached', 'time_to_target_s', 'final_distance_m', 'forward_disp_m',
                                                         'lateral_disp_m', 'max_heading_dev_deg', 'mean_step_clearance_mm',
                                                         'max_impact_bw', 'fell', 'broke')} | {
                'stop_rule': next((k for k in ('tilt', 'gyro', 'heading') if m[f'stop_{k}']), ''),
                'slip_mm_s': 1000 * m['stance_slip_m'] / secs, 'alt_per_s': m['alternating_steps'] / secs, 'lim_ticks': lim}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('runs', nargs='+')
    ap.add_argument('--target', type=float, default=1.0)
    ap.add_argument('--trials', type=int, default=24)
    ap.add_argument('--seed0', type=int, default=995000)
    ap.add_argument('--out', default=str(ROOT / 'results' / 'v2' / 'goal_eval.json'))
    args = ap.parse_args()
    from blue_bot_rl.v2.config_v2 import V2Config
    from blue_bot_rl.v2.env_goal import make_goal
    cfg = V2Config.load(args.runs[-1])
    make_goal(cfg)
    cfg_d = cfg.to_dict()
    tasks = [(r, cfg_d, args.target, args.seed0 + i, rnd) for r in args.runs for rnd in (False, True)
             for i in range(args.trials if rnd else max(4, args.trials // 6))]
    with mp.get_context('spawn').Pool(10) as pool:
        res = pool.map(episode, tasks, chunksize=1)
    print(f'target {args.target} m ahead, goal controller (0.05 m/s max), 40 s episodes, held-out seeds from {args.seed0}')
    hdr = (f'{"policy":24s} {"physics":10s} {"reached":>8s} {"t reach":>7s} {"final d":>7s} {"fwd m":>6s} {"|lat| m":>7s} '
           f'{"head max":>8s} {"alt/s":>5s} {"clr":>5s} {"slip":>5s} {"imp":>4s} {"limV":>5s} {"falls":>5s} {"stops":>5s}  stop rules')
    print(hdr)
    out = []
    for r in args.runs:
        for rnd in (False, True):
            ms = [m for k, m in res if k == (r, rnd)]
            f = lambda k: float(np.nanmean([m[k] for m in ms])) if any(np.isfinite(m[k]) for m in ms) else float('nan')
            rules = {}
            for m in ms:
                if m['stop_rule']:
                    rules[m['stop_rule']] = rules.get(m['stop_rule'], 0) + 1
            row = {'policy': r, 'randomized': rnd, 'n': len(ms), 'reached_share': f('reached'), 'time_to_target_s': f('time_to_target_s'),
                   'final_distance_m': f('final_distance_m'), 'forward_m': f('forward_disp_m'),
                   'abs_lateral_m': float(np.mean([abs(m['lateral_disp_m']) for m in ms])), 'max_heading_dev_deg': f('max_heading_dev_deg'),
                   'alt_per_s': f('alt_per_s'), 'clear_mm': f('mean_step_clearance_mm'), 'slip_mm_s': f('slip_mm_s'),
                   'impact_max_bw': float(max(m['max_impact_bw'] for m in ms)), 'lim_ticks': int(sum(m['lim_ticks'] for m in ms)),
                   'falls': int(sum(m['fell'] for m in ms)), 'hw_stops': int(sum(m['broke'] for m in ms)), 'stop_rules': rules}
            out.append(row)
            print(f'{Path(r).name[:24]:24s} {"randomized" if rnd else "nominal":10s} {int(round(row["reached_share"] * len(ms))):3d}/{len(ms):<4d} '
                  f'{row["time_to_target_s"]:7.1f} {row["final_distance_m"]:7.3f} {row["forward_m"]:6.3f} {row["abs_lateral_m"]:7.3f} '
                  f'{row["max_heading_dev_deg"]:8.1f} {row["alt_per_s"]:5.2f} {row["clear_mm"]:5.1f} {row["slip_mm_s"]:5.1f} '
                  f'{row["impact_max_bw"]:4.1f} {row["lim_ticks"]:5d} {row["falls"]:5d} {row["hw_stops"]:5d}  {rules or ""}')
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(out, indent=1) + '\n')
    print(f'saved {args.out}')


if __name__ == '__main__':
    main()
