#!/usr/bin/env python3
"""Goal V2 failure diagnosis (NON-TRAINING: the policy is only evaluated). Replays a policy on the independent 1 m
test episodes and records per-tick trajectories, then classifies every episode from the data.

    .venv/bin/python scripts/v3_diagnose_goal2.py [--policy runs_v2/walk_v2_goal2_5m/best_goal_policy] [--trials 24]

Per tick: forward / lateral position relative to the start (start-heading frame), commanded speed, actual forward
velocity (cycle-averaged), heading error, yaw rate, distance to the target, in-region flag, commanded-stop phase.
Classification (in this order):
  safety_stop      ended by a floor stop rule / fall
  success          reached (<= 10 cm for >= 1 s while upright) - re-verified independently from the trajectory
  overshoot        entered the region, left it AHEAD of the target (forward > D + r)
  drift_after_stop entered the region, left it while stopped / sideways
  lateral          never entered; forward came within the radius of D but |lateral| kept it out
  short            never entered; forward never reached D - r (insufficient progress / slow)
  long             never entered; passed D with |lateral| too large, ended beyond D + r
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

R_OK = 0.10


def episode(task):
    policy, cfg_d, seed, target = task
    from stable_baselines3 import PPO
    from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize
    from blue_bot_rl.v2.env_goal import BlueBotGoalEnv
    vn = VecNormalize.load(str(Path(policy) / 'vecnormalize.pkl'), DummyVecEnv([lambda: BlueBotGoalEnv(cfg_d)]))
    vn.training = False
    m = PPO.load(str(Path(policy) / 'final_model.zip'), device='cpu')
    e = BlueBotGoalEnv(cfg_d)
    e.ref_amp, e.eval_distance, e.eval_case = 0.7325, target, 'randomized'
    obs, _ = e.reset(seed=seed, options={'target_m': target})
    side = np.array([-e.ahead[1], e.ahead[0]])
    rows, vavg = [], 0.0
    k = e.dt / e.cfg2.reference.period
    prev = e.data.qpos[0:2].copy()
    while True:
        a, _ = m.predict(vn.normalize_obs(obs[None]), deterministic=True)
        obs, _, te, tr, info = e.step(a[0])
        xy = e.data.qpos[0:2]
        rel = xy - e.start_xy
        v = float(e.ahead @ (xy - prev)) / e.dt
        prev = xy.copy()
        vavg += k * (v - vavg)
        rows.append([e.episode.t, float(e.ahead @ rel), float(side @ rel), float(e.command.vec[0]), vavg,
                     math.degrees(e.heading_error()), math.degrees(float(e.gyro_robot()[2])), e.target_distance(),
                     float(e.ctrl.v == 0.0 and e.ctrl.est > 0.5 * target)])
        if te or tr:
            mm = info['episode_metrics']
            stop = next((s for s in ('tilt', 'gyro', 'heading') if mm.get(f'stop_{s}')), 'fall' if mm['fell'] else '')
            return seed, np.array(rows), stop, mm['reached']


def classify(A, stop, reached, D):
    t, fwd, lat, cmd, v, head, yawr, dist, stopped = A.T
    inside = dist <= R_OK
    # independent re-check of the success definition: >= 1 s continuously inside (upright is checked by the env)
    run, best = 0, 0
    for f in inside:
        run = run + 1 if f else 0
        best = max(best, run)
    held = best * 0.02 >= 1.0 - 1e-9
    if stop:
        cls = 'safety_stop'
    elif reached:
        cls = 'success'
    elif inside.any():
        i0 = int(np.argmax(inside))
        after = ~inside[i0:]
        j = i0 + int(np.argmax(after)) if after.any() else len(inside) - 1
        cls = 'overshoot' if fwd[j] > D + R_OK * 0.5 else 'drift_after_stop'
    elif fwd.max() < D - R_OK:
        cls = 'short'
    elif fwd[-1] > D + R_OK:
        cls = 'long'
    else:
        cls = 'lateral'
    i_stop = int(np.argmax(stopped > 0)) if (stopped > 0).any() else None
    m = {'class': cls, 'reached_env': bool(reached), 'held_1s_recheck': bool(held), 'final_fwd': float(fwd[-1]),
         'final_lat': float(lat[-1]), 'max_fwd': float(fwd.max()), 'first_entry_s': float(t[int(np.argmax(inside))]) if inside.any() else None,
         'time_inside_s': float(inside.sum() * 0.02), 'final_dist': float(dist[-1]), 'stop': stop, 'seconds': float(t[-1]),
         'cmd_dist': float(np.sum(cmd) * 0.02)}
    moving = (cmd > 0.02) & (t > 3.0)
    if moving.any():
        m['speed_ratio_moving'] = float(np.mean(v[moving]) / np.mean(cmd[moving]))
        m['speed_err_moving'] = float(np.mean(v[moving] - cmd[moving]))
    if i_stop is not None:
        m['cmd_stop_s'] = float(t[i_stop])
        m['fwd_at_cmd_stop'] = float(fwd[i_stop])
        m['travel_after_cmd_stop'] = float(fwd[-1] - fwd[i_stop])
        m['lat_drift_after_cmd_stop'] = float(lat[-1] - lat[i_stop])
    m['lat_at_0.5m'] = float(lat[int(np.argmax(fwd >= 0.5))]) if (fwd >= 0.5).any() else None
    m['mean_yaw_rate'] = float(np.mean(yawr[t > 2.0])) if (t > 2.0).any() else 0.0
    m['heading_end'] = float(head[-1])
    m['lat_rate_mm_s'] = float(np.polyfit(t[t > 2], lat[t > 2], 1)[0] * 1000) if (t > 3).sum() > 10 else 0.0
    return m


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--policy', default=str(ROOT / 'runs_v2' / 'walk_v2_goal2_5m' / 'best_goal_policy'))
    ap.add_argument('--trials', type=int, default=24)
    ap.add_argument('--target', type=float, default=1.0)
    ap.add_argument('--seed0', type=int, default=997000)
    ap.add_argument('--out', default=str(ROOT / 'results' / 'v3' / 'goal2_diagnosis.json'))
    a = ap.parse_args()
    from blue_bot_rl.v2.config_v2 import V2Config
    cfg_d = V2Config.load(a.policy).to_dict()
    with mp.get_context('spawn').Pool(10) as pool:
        res = pool.map(episode, [(a.policy, cfg_d, a.seed0 + i, a.target) for i in range(a.trials)])
    eps = []
    for seed, A, stop, reached in res:
        m = classify(A, stop, reached, a.target)
        m['seed'] = seed
        m['traj'] = A[::5].round(4).tolist()          # every 0.1 s: t, fwd, lat, cmd, v_avg, heading, yaw rate, dist, stopped
        eps.append(m)
    cls = {}
    for m in eps:
        cls[m['class']] = cls.get(m['class'], 0) + 1
    f = lambda k, ms=eps: [m[k] for m in ms if m.get(k) is not None]
    print(f'{a.trials} randomized {a.target} m episodes ({a.policy}): classes {cls}')
    print(f'success re-check: env "reached" == trajectory ">= 1 s inside 10 cm" in '
          f'{sum(m["reached_env"] == m["held_1s_recheck"] for m in eps if not m["stop"])}/{sum(not m["stop"] for m in eps)} non-stopped episodes')
    print(f'commanded distance (integral of command) mean {np.mean(f("cmd_dist")):.3f} m; final forward mean {np.mean(f("final_fwd")):.3f} m '
          f'(min {min(f("final_fwd")):.2f}, max {max(f("final_fwd")):.2f}); |final lateral| mean {np.mean(np.abs(f("final_lat"))):.3f} m')
    print(f'speed while moving: actual/commanded {np.mean(f("speed_ratio_moving")):.2f} (per episode {np.round(f("speed_ratio_moving"), 2)})')
    print(f'at the commanded stop ({np.mean(f("cmd_stop_s")):.1f} s): forward {np.mean(f("fwd_at_cmd_stop")):.3f} m; afterwards it travels '
          f'{np.mean(f("travel_after_cmd_stop")) * 100:+.1f} cm forward (max {max(f("travel_after_cmd_stop")) * 100:+.1f}) and '
          f'{np.mean(np.abs(f("lat_drift_after_cmd_stop"))) * 100:.1f} cm sideways')
    print(f'lateral drift rate {np.mean(np.abs(f("lat_rate_mm_s"))):.1f} mm/s (signed mean {np.mean(f("lat_rate_mm_s")):+.1f}); '
          f'|lateral| at 0.5 m forward {np.mean(np.abs(f("lat_at_0.5m"))):.3f} m; mean yaw rate {np.mean(f("mean_yaw_rate")):+.2f} deg/s; '
          f'|heading| at end {np.mean(np.abs(f("heading_end"))):.1f} deg')
    print(f'{"seed":>7s} {"class":16s} {"fin fwd":>7s} {"fin lat":>7s} {"max fwd":>7s} {"entry s":>7s} {"inside s":>8s} {"v/cmd":>5s} '
          f'{"after stop":>10s} {"yaw rate":>8s} {"lat mm/s":>8s} stop')
    for m in eps:
        print(f'{m["seed"]:7d} {m["class"]:16s} {m["final_fwd"]:7.3f} {m["final_lat"]:+7.3f} {m["max_fwd"]:7.3f} '
              f'{(m["first_entry_s"] or float("nan")):7.1f} {m["time_inside_s"]:8.1f} {m.get("speed_ratio_moving", float("nan")):5.2f} '
              f'{m.get("travel_after_cmd_stop", float("nan")) * 100:+9.1f}cm {m["mean_yaw_rate"]:+8.2f} {m["lat_rate_mm_s"]:+8.1f} {m["stop"]}')
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps({'policy': a.policy, 'classes': cls, 'episodes': eps}, indent=1) + '\n')
    print(f'saved {a.out}')


if __name__ == '__main__':
    main()
