#!/usr/bin/env python3
"""Goal V3.1 environment checks (SIMULATION ONLY - no training). Replays the UNCHANGED Goal V2 policy in the Goal V3.1
environment at several introduction levels and compares the reward it receives with Goal V2's own environment and with
Goal V3's (results/v31/goal3_diagnosis.json). Goal V3.1 must not punish Goal V2's competent walking:
  * level 0 = Goal V2's reward (return / wiped share / progress sign as in the Goal V2 environment);
  * at every level the new penalties stay inside their budget (reward scale >= exp(-0.4) from new terms);
  * progress while the command is 0 is not a systematic penalty; the ankle barrier is ~0 for Goal V2;
  * episode mix / gate share follow the level; physics level stays frozen; interface unchanged.

    .venv/bin/python scripts/v31_checks.py          # ~2 min, 10 processes
Output: results/v31/goal31_checks.json
"""
import json
import math
import multiprocessing as mp
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
V2 = ROOT / 'runs_v2' / 'walk_v2_goal2_5m' / 'best_goal_policy'
OUT = ROOT / 'results' / 'v31' / 'goal31_checks.json'
_CACHE = {}
OK = []


def check(name, cond, detail=''):
    OK.append(bool(cond))
    print(f'[{"PASS" if cond else "FAIL"}] {name} {detail}', flush=True)


def cfg31(level=0.0):
    from blue_bot_rl.v2.config_v2 import V2Config
    from blue_bot_rl.v2.env_goal31 import make_goal31
    cfg = V2Config.load(V2)
    make_goal31(cfg, overrides={'level': level})
    return cfg.to_dict()


def episode(task):
    level, mode, gated, seed = task
    from stable_baselines3 import PPO
    from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize
    from blue_bot_rl.v2.env_goal31 import NEW_PENALTIES, BlueBotGoal31Env
    cd = cfg31(level)
    if 'm' not in _CACHE:
        vn = VecNormalize.load(str(V2 / 'vecnormalize.pkl'), DummyVecEnv([lambda: BlueBotGoal31Env(cd)]))
        vn.training = False
        _CACHE['m'] = (PPO.load(str(V2 / 'final_model.zip'), device='cpu'), vn)
    model, vn = _CACHE['m']
    env = BlueBotGoal31Env(cd)
    env.set_curriculum_state(json.loads((V2 / 'curriculum.json').read_text()))
    env.set_v31_level(level)
    env.g31['p_gate_max'] = 1e9 if gated else 0.0                 # force the gate decision for the audit
    obs, _ = env.reset(seed=seed, options={'mode': mode})
    S = defaultdict(float)
    n = nz = wiped = 0
    ret = prog_z = new_max = 0.0
    while True:
        a, _ = model.predict(vn.normalize_obs(obs[None]), deterministic=True)
        obs, r, term, trunc, info = env.step(a[0])
        for k, v in info.items():
            if k.startswith(('rew/', 'pen/')):
                S[k] += float(v)
        new_max = max(new_max, sum(float(info.get(f'pen/{k}', 0.0)) for k in NEW_PENALTIES))
        z = float(info['command']) <= 1e-3
        n += 1
        nz += z
        wiped += float(info['penalty_scale']) < 0.05
        prog_z += float(info.get('rew/progress', 0.0)) * z
        ret += r
        if term or trunc:
            m = info['episode_metrics']
            return {'level': level, 'mode': mode, 'gated': gated, 'steps': n, 'return': ret, 'terminated': bool(term),
                    'wiped_share': wiped / n, 'zero_share': nz / n, 'progress_stopped': prog_z / max(nz, 1), 'new_pen_max': new_max,
                    'ankle_margin_mean': S['pen/ankle_margin'] / n, 'terms': {k: v / n for k, v in S.items()},
                    'forward_m': m['forward_disp_m'], 'alt_per_s': m['alternating_steps'] / max(m['seconds'], 1e-9),
                    'physics_level': env.physics_level, 'gate_mean': m.get('gate_mean', float('nan'))}


def mix_check():
    from blue_bot_rl.v2.env_goal31 import BlueBotGoal31Env
    out = {}
    for level in (0.0, 0.3, 1.0):
        env = BlueBotGoal31Env(cfg31(level))
        vel = gate = 0
        for s in range(300):
            env.reset(seed=50000 + s)
            vel += env.mode == 'velocity'
            gate += env.gated
        out[level] = {'velocity_share': vel / 300, 'gated_share': gate / 300}
    env = BlueBotGoal31Env(cfg31(0.3))
    for _ in range(30):                       # failing windows would drop the Goal V2 physics level
        env.mode = 'goal'
        env._curriculum_v2({'target_m': 1.0, 'reached': 0.0, 'fell': 1.0, 'broke': 0.0, 'stop_tilt': 0.0, 'stop_gyro': 0.0, 'stop_heading': 0.0})
    out['physics_after_30_failures'] = env.physics_level
    return out


def main():
    from blue_bot_rl.v2.env_goal31 import GOAL31, BlueBotGoal31Env, bounded
    from blue_bot_rl.v2.config_v2 import V2Config
    from blue_bot_rl.v2.env_goal import BlueBotGoalEnv
    res = {}
    e31, e2 = BlueBotGoal31Env(cfg31(0.0)), BlueBotGoalEnv(V2Config.load(V2).to_dict())
    check('observation / action interface identical to Goal V2', e31.observation_space.shape == e2.observation_space.shape
          and e31.action_space.shape == e2.action_space.shape, f'{e31.observation_space.shape} {e31.action_space.shape}')
    budget = GOAL31['lat_vel_cap'] + GOAL31['stop_vel_cap'] + GOAL31['stop_dist_cap']
    check('new penalties are bounded (cap * tanh): huge raw values stay inside the cap', abs(bounded(1e6, 0.15) - 0.15) < 1e-12
          and bounded(0.01, 0.15) < 0.0101, f'(total new-penalty budget {budget:.2f} -> reward scale >= {math.exp(-budget):.2f})')
    mix = mix_check()
    res['mix'] = mix
    check('level 0 = only Goal V2 goal tasks, no gate; level 0.3 -> ~12 % velocity / ~15 % gated; level 1 -> ~40 % / ~50 %',
          mix[0.0]['velocity_share'] == 0 and mix[0.0]['gated_share'] == 0 and 0.05 < mix[0.3]['velocity_share'] < 0.2
          and 0.08 < mix[0.3]['gated_share'] < 0.23 and 0.3 < mix[1.0]['velocity_share'] < 0.5, json.dumps(mix))
    check('physics level stays frozen at 1.0 after 30 failing goal episodes (Goal V3 dropped it to 0)', mix['physics_after_30_failures'] == 1.0)
    tasks = [(0.0, 'goal', False, s) for s in range(880000, 880008)]
    tasks += [(0.3, 'goal', True, s) for s in range(880000, 880008)] + [(0.3, 'velocity', True, s) for s in range(880000, 880008)]
    tasks += [(1.0, 'goal', True, s) for s in range(880000, 880008)] + [(1.0, 'velocity', True, s) for s in range(880000, 880008)]
    with mp.get_context('spawn').Pool(10) as pool:
        rows = pool.map(episode, tasks, chunksize=1)
    agg = {}
    for key in sorted({(r['level'], r['mode'], r['gated']) for r in rows}):
        rs = [r for r in rows if (r['level'], r['mode'], r['gated']) == key]
        mean = lambda k: float(np.mean([r[k] for r in rs]))
        agg[f'level{key[0]}/{key[1]}/{"gated" if key[2] else "ungated"}'] = {
            **{k: mean(k) for k in ('steps', 'return', 'wiped_share', 'zero_share', 'progress_stopped', 'ankle_margin_mean', 'forward_m', 'alt_per_s')},
            'terminated_share': float(np.mean([r['terminated'] for r in rs])), 'new_pen_max': float(max(r['new_pen_max'] for r in rs)),
            'physics_level': rs[0]['physics_level']}
    res['audit'] = agg
    diag = json.loads((ROOT / 'results' / 'v31' / 'goal3_diagnosis.json').read_text())['reward_audit'] if (ROOT / 'results' / 'v31' / 'goal3_diagnosis.json').exists() else {}
    ref = {k: diag.get(k, {}) for k in ('goal_v2/v2/goal_v2_env', 'goal_v2/v3/goal', 'goal_v2/v3/velocity')}
    res['reference'] = {k: {q: v.get(q) for q in ('return', 'wiped_share', 'progress_per_step_stopped', 'terminated_share')} for k, v in ref.items()}
    print(f'\n  {"Goal V2 policy in":34s} {"return":>7s} {"wiped%":>7s} {"prog@0":>7s} {"newpen max":>10s} {"ankle":>6s} {"term%":>6s} {"fwd":>5s} {"alt/s":>5s}')
    for k, v in ref.items():
        if v:
            print(f'  {k:34s} {v["return"]:7.0f} {100 * v["wiped_share"]:7.1f} {v["progress_per_step_stopped"]:7.2f} {"":>10s} {"":>6s} '
                  f'{100 * v["terminated_share"]:6.0f} {v["forward_m"]:5.2f} {v["alt_per_s"]:5.2f}')
    for k, v in agg.items():
        print(f'  {"v31 " + k:34s} {v["return"]:7.0f} {100 * v["wiped_share"]:7.1f} {v["progress_stopped"]:7.2f} {v["new_pen_max"]:10.3f} '
              f'{v["ankle_margin_mean"]:6.3f} {100 * v["terminated_share"]:6.0f} {v["forward_m"]:5.2f} {v["alt_per_s"]:5.2f}')
    v0, r2 = agg['level0.0/goal/ungated'], ref['goal_v2/v2/goal_v2_env']
    if r2:
        check('level 0: Goal V2 is not punished (return >= 85 % of its Goal V2-env return, wiped steps < 2 %, progress at command 0 >= 0)',
              v0['return'] >= 0.85 * r2['return'] and v0['wiped_share'] < 0.02 and v0['progress_stopped'] >= 0,
              f'(V3.1 {v0["return"]:.0f} vs V2 env {r2["return"]:.0f}; wiped {100 * v0["wiped_share"]:.1f} %)')
    worst = max(v['wiped_share'] for v in agg.values())
    v3w = min(ref['goal_v2/v3/goal'].get('wiped_share', 1), ref['goal_v2/v3/velocity'].get('wiped_share', 1)) if ref['goal_v2/v3/goal'] else 0.57
    check('every level / mode: wiped-reward steps far below Goal V3 (57-74 %)', worst < 0.10, f'(worst {100 * worst:.1f} %, Goal V3 best {100 * v3w:.0f} %)')
    check('new penalties never exceed their budget', max(v['new_pen_max'] for v in agg.values()) <= budget + 1e-9,
          f'(max {max(v["new_pen_max"] for v in agg.values()):.3f} <= {budget:.2f})')
    check('progress while the command is 0 is not a systematic penalty (Goal V3: -1.11 / step)',
          min(v['progress_stopped'] for k, v in agg.items() if '/goal/' in k) > -0.3,
          f'(min {min(v["progress_stopped"] for k, v in agg.items() if "/goal/" in k):.2f} / step)')
    check('ankle floor barrier ~0 for Goal V2 (it does not reshape the existing gait)', max(v['ankle_margin_mean'] for v in agg.values()) < 0.01,
          f'(max mean {max(v["ankle_margin_mean"] for v in agg.values()):.4f} / step)')
    check('physics level frozen at 1.0 in all audit episodes', all(v['physics_level'] == 1.0 for v in agg.values()))
    OUT.parent.mkdir(parents=True, exist_ok=True)
    res['passed'] = all(OK)
    OUT.write_text(json.dumps(res, indent=1, default=float) + '\n')
    print('ALL GOAL V3.1 CHECKS PASSED' if all(OK) else 'SOME GOAL V3.1 CHECKS FAILED')
    print(f'wrote {OUT}')
    sys.exit(0 if all(OK) else 1)


if __name__ == '__main__':
    main()
