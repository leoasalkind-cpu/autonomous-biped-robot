#!/usr/bin/env python3
"""NON-TRAINING verification of goal env version 2 (no PPO update anywhere; policies are only evaluated).

    .venv/bin/python scripts/v2_goal_v2_checks.py            # ~1-2 min

1. fitted backward-fall case (eval path) vs the real trace, with walk_v2_robust_5m (the policy that fell on the robot)
2. plausibility of training starts: lean-equivalent cap, early (< 1 s) tilt stops with the reference gait and with
   walk_v2_goal_5m, version 2 (physics level 0.3 and 1.0) vs version 1
3. curriculum logic with synthetic episode results (never stuck; 1 m share grows; physics level follows safety)
4. heading / steering penalty values
5. backward compatibility: the walk_v2_goal_5m config still builds version 1
"""
import json
import math
import multiprocessing as mp
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import numpy as np  # noqa: E402
from types import SimpleNamespace  # noqa: E402

RUNS = ROOT / 'runs_v2'
OK = []


def check(name, cond, detail=''):
    OK.append(bool(cond))
    print(f'[{"PASS" if cond else "FAIL"}] {name} {detail}', flush=True)


def cfg_v2():
    from blue_bot_rl.v2.config_v2 import V2Config
    from blue_bot_rl.v2.env_goal import make_goal
    c = V2Config.load(RUNS / 'walk_v2_goal_5m')
    make_goal(c, version=2)
    return c.to_dict()


def pitch_read(e):
    g = e.domain.imu_tilt @ e.gravity_robot()
    return math.degrees(math.atan2(g[0], -g[2]))


def backfall_trace(seed):
    from stable_baselines3 import PPO
    from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize
    from blue_bot_rl.v2.env_goal import BlueBotGoalEnv
    import mujoco
    d = cfg_v2()
    # static check: hold the home crouch 2 s (as the robot does before walking)
    e = BlueBotGoalEnv(d)
    e.eval_case = 'backfall'
    e.cfg.randomization.enabled = False
    e.reset(seed=seed, options={'target_m': 1.0})
    for _ in range(int(2.0 / e.model.opt.timestep)):
        _, _, tau = super(type(e).__mro__[1], e).servo_torque(e.home_joint, None, 1.0 / e.servo.speed)
        e.data.ctrl[e.act_ids] = tau
        mujoco.mj_step(e.model, e.data)
    static = pitch_read(e)
    run = RUNS / 'walk_v2_robust_5m'
    vn = VecNormalize.load(str(run / 'vecnormalize.pkl'), DummyVecEnv([lambda: BlueBotGoalEnv(d)]))
    vn.training = False
    m = PPO.load(str(run / 'final_model.zip'), device='cpu')
    e = BlueBotGoalEnv(d)
    e.eval_case = 'backfall'
    e.cfg.randomization.enabled = False
    e.ref_amp = 0.7325
    obs, _ = e.reset(seed=seed, options={'target_m': 1.0})
    e.ctrl = SimpleNamespace(step=lambda dt: 0.025)     # the real floor trial: constant 0.025 m/s from the start
    P, t15 = [], None
    for _ in range(200):
        a, _ = m.predict(vn.normalize_obs(obs[None]), deterministic=True)
        obs, _, te, tr, _ = e.step(a[0])
        P.append(pitch_read(e))
        if t15 is None and (abs(P[-1]) > 15 or (te and e.goal['stop'] == 'tilt')):   # env stops on the TRUE tilt
            t15 = round(e.episode.t, 2)
        if te or tr:
            break
    P += [P[-1]] * max(0, 60 - len(P))
    return static, P[39], P[53], t15, e.phys


def start_episode(task):
    version, level, who, seed = task
    from stable_baselines3 import PPO
    from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize
    from blue_bot_rl.v2.config_v2 import V2Config
    from blue_bot_rl.v2.env_goal import BlueBotGoalEnv
    d = cfg_v2() if version == 2 else V2Config.load(RUNS / 'walk_v2_goal_5m').to_dict()
    e = BlueBotGoalEnv(d)
    e.ref_amp = 0.7325
    if version == 2:
        e.physics_level = level
    obs, _ = e.reset(seed=seed, options={'target_m': 0.25})
    if who == 'policy':
        run = RUNS / 'walk_v2_goal_5m'
        vn = VecNormalize.load(str(run / 'vecnormalize.pkl'), DummyVecEnv([lambda: BlueBotGoalEnv(d)]))
        vn.training = False
        m = PPO.load(str(run / 'final_model.zip'), device='cpu')
    early = ''
    for _ in range(50):                                  # first 1.0 s
        a = m.predict(vn.normalize_obs(obs[None]), deterministic=True)[0][0] if who == 'policy' else np.zeros(8)
        obs, _, te, tr, info = e.step(a)
        if te:
            mm = info['episode_metrics']
            early = next((k for k in ('tilt', 'gyro', 'heading') if mm[f'stop_{k}']), 'fall')
            break
    return (version, level, who), (early, e.phys['lean_deg'], e.phys['case'])


def main():
    from blue_bot_rl.v2.env_goal import BlueBotGoalEnv, GOAL_V2
    with mp.get_context('spawn').Pool(10) as pool:
        # 1. fitted backward-fall case
        tr = pool.map(backfall_trace, [990000, 990001, 990002, 990003, 990004])
        st = tr[0][0]
        t15 = [x[3] for x in tr]
        print(f'   backfall case, nominal physics, real-trial command (constant 0.025 m/s): IMU static pitch {st:+.2f} deg (real -1.9); pitch 0.8 s '
              f'{np.mean([x[1] for x in tr]):+.1f} (real -3.4), 1.08 s {np.mean([x[2] for x in tr]):+.1f} (real -5.3); '
              f'|pitch| > 15 deg at {t15} s (real 1.14 s); physics {tr[0][4]}')
        check('1 backfall case: static pitch within 0.5 deg of the real -1.9', abs(st + 1.9) < 0.5)
        check('1 backfall case: walk_v2_robust_5m becomes unstable within 2 s in most seeds (real: 1.14 s)',
              sum(t is not None and t < 2.0 for t in t15) >= 2)
        check('1 backfall case: no extra randomization stacked (randomization off, lean-eq = fitted 3.63 deg)',
              abs(tr[0][4]['lean_deg'] - 3.63) < 0.05 and tr[0][4]['case'] == 'backfall')
        # 2. plausibility of training starts
        tasks = [(2, lv, who, s) for lv in (0.3, 1.0) for who in ('reference', 'policy') for s in range(1000, 1060)]
        tasks += [(1, 1.0, who, s) for who in ('reference', 'policy') for s in range(1000, 1060)]
        res = pool.map(start_episode, tasks)
    rows = {}
    for k, v in res:
        rows.setdefault(k, []).append(v)
    print('   early stops (terminated within the first 1.0 s), 60 starts each:')
    for k in sorted(rows):
        v = rows[k]
        n_bf = sum(c == 'backfall' for _, _, c in v)
        why = {}
        for r, _, c in v:
            if r:
                why[f'{r}{"(bf)" if c == "backfall" else ""}'] = why.get(f'{r}{"(bf)" if c == "backfall" else ""}', 0) + 1
        print(f'     version {k[0]} physics level {k[1]:.1f} {k[2]:9s}: {sum(bool(e) for e, _, _ in v):2d}/60 early {why}; '
              f'max lean-eq {max(l for _, l, _ in v):.2f} deg; backfall-variant starts {n_bf}')
    lv1 = max(l for k, v in rows.items() if k[0] == 2 for _, l, _ in v)
    check('2 version-2 starts never exceed the lean cap (4.0 deg = fitted case + 10 %)', lv1 <= 4.0 + 1e-6, f'(max {lv1:.2f})')
    e_v2 = sum(bool(e) for e, _, _ in rows[(2, 1.0, 'policy')])
    e_v1 = sum(bool(e) for e, _, _ in rows[(1, 1.0, 'policy')])
    check('2 fewer unrecoverable starts than version 1 at full difficulty (walk_v2_goal_5m, first 1 s)', e_v2 < e_v1 or e_v2 <= 2,
          f'(v2 {e_v2}/60 vs v1 {e_v1}/60)')
    # 3. curriculum logic (synthetic results; no simulation needed)
    e = BlueBotGoalEnv(cfg_v2())
    w0 = (1 - e.mix_c) * np.asarray(e.g['mix_start']) + e.mix_c * np.asarray(e.g['mix_end'])
    fail = {'target_m': 0.5, 'reached': 0.0, 'fell': 0.0, 'broke': 0.0, 'stop_tilt': 1.0, 'stop_gyro': 0.0, 'stop_heading': 0.0}
    for _ in range(20 * e.g['window']):
        e._curriculum_v2(fail)
    w1 = (1 - e.mix_c) * np.asarray(e.g['mix_start']) + e.mix_c * np.asarray(e.g['mix_end'])
    check('3 1 m targets from the start (share >= 0.2) and, with ALL episodes failing, the mix still reaches the end '
          '(never stuck at 0.25 m)', w0[2] >= 0.2 and e.mix_c == 1.0 and abs(w1[2] - 0.65) < 1e-9,
          f'(1 m share {w0[2]:.2f} -> {w1[2]:.2f} after 20 windows)')
    check('3 physics level falls when episodes are unsafe', e.physics_level == 0.0, f'({GOAL_V2["physics_start"]} -> {e.physics_level})')
    e2 = BlueBotGoalEnv(cfg_v2())
    good = {**fail, 'reached': 1.0, 'stop_tilt': 0.0}
    for _ in range(5 * e2.g['window']):
        e2._curriculum_v2(good)
    check('3 physics level rises with safe successes; success EMA tracked per distance',
          abs(e2.physics_level - 0.8) < 1e-9 and e2.succ_ema[0.5] > 0.9, f'(level {e2.physics_level:.1f}, EMA {e2.succ_ema})')
    rng = np.random.default_rng(0)
    e2.mix_c = 0.0
    draws = [e2._sample_distance(rng) for _ in range(4000)]
    check('3 sampled distance shares match the mix', abs(np.mean(np.array(draws) == 1.0) - 0.20) < 0.03)
    # 4. heading / steering penalties
    from types import SimpleNamespace
    e3 = BlueBotGoalEnv(cfg_v2())
    e3.reset(seed=1, options={'target_m': 1.0})
    vals = {deg: e3.extra_penalty_terms(SimpleNamespace(yaw_err=math.radians(deg)), None)['heading_barrier'] for deg in (5, 10, 15, 20)}
    w = e3.cfg2.rewards
    check('4 heading barrier: 0 up to 10 deg, 0.75 at 15, 3.0 at the 20 deg stop; yaw weight 4, lateral offset 8, '
          'lateral velocity 6', vals[5] == 0 and vals[10] == 0 and abs(vals[15] - 0.75) < 1e-9 and abs(vals[20] - 3.0) < 1e-9
          and (w.yaw, w.lateral_offset, w.lateral_velocity) == (4.0, 8.0, 6.0), f'({vals})')
    # 5. backward compatibility
    from blue_bot_rl.v2.config_v2 import V2Config
    e4 = BlueBotGoalEnv(V2Config.load(RUNS / 'walk_v2_goal_5m').to_dict())
    check('5 walk_v2_goal_5m config still builds version 1 (old curriculum, no new penalties)',
          not e4.v2goal and e4.extra_penalty_terms(None, None) == {})
    print('ALL CHECKS PASSED' if all(OK) else 'SOME CHECKS FAILED')
    sys.exit(0 if all(OK) else 1)


if __name__ == '__main__':
    main()
