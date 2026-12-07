#!/usr/bin/env python3
"""Goal V4 reward replay (SIMULATION ONLY - no training). Replays the UNCHANGED Goal V2 policy in the Goal V4 training
distribution (randomized physics level 1, goal tasks 0.25 / 0.5 / 1.0 m, stride 1.15) at introduction levels 0 / 0.5 / 1
and prints every term's magnitude and distribution plus returns. Also scores counterfactual behaviours under the SAME
reward: standing still (reference amplitude 0), shuffling in place (stepping with zero stride), and early termination
(Goal V2's first N steps then a fall). A configuration is REJECTED if it suppresses Goal V2's reward or makes standing,
shuffling or falling early competitive with walking.

    .venv/bin/python scripts/v4_reward_replay.py                         # default Goal V4 config, ~2 min
    .venv/bin/python scripts/v4_reward_replay.py --set pitch_target_deg=0 roll_dead_deg=2.0
Exit code 0 = ACCEPTED. Output: results/v4/reward_replay.json
"""
import argparse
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
OUT = ROOT / 'results' / 'v4'
GAMMA = 0.99
_CACHE = {}


def cfg4(over):
    from blue_bot_rl.v2.config_v2 import V2Config
    from blue_bot_rl.v2.env_goal4 import make_goal4
    cfg = V2Config.load(V2)
    make_goal4(cfg, over)
    return cfg.to_dict()


def episode(task):
    level, behaviour, seed, over = task
    from stable_baselines3 import PPO
    from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize
    from blue_bot_rl.v2.env_goal4 import PEN, POS, BlueBotGoal4Env
    cd = cfg4({**over, 'rehearsal': 0.0})
    env = BlueBotGoal4Env(cd)
    env.set_curriculum_state(json.loads((V2 / 'curriculum.json').read_text()))
    env.set_v4_level(level)
    if behaviour == 'shuffle':
        env.reference.p.speed_gain = 0.0
    obs, _ = env.reset(seed=seed)
    if behaviour == 'stand':
        env.ref_amp = 0.0
    if behaviour == 'walk':
        if 'm' not in _CACHE:
            vn = VecNormalize.load(str(V2 / 'vecnormalize.pkl'), DummyVecEnv([lambda: BlueBotGoal4Env(cd)]))
            vn.training = False
            _CACHE['m'] = (PPO.load(str(V2 / 'final_model.zip'), device='cpu'), vn)
        model, vn = _CACHE['m']
        act = lambda o: model.predict(vn.normalize_obs(o[None]), deterministic=True)[0][0]
    else:
        act = lambda o: np.zeros(env.nu)
    terms = defaultdict(list)
    rewards, scales = [], []
    success_at = None
    while True:
        obs, r, term, trunc, info = env.step(act(obs))
        if success_at is None and info.get('rew/success', 0.0) > 0:
            success_at = len(rewards)
        for k, v in info.items():
            if k.startswith(('rew/', 'pen/')):
                terms[k].append(float(v))
        rewards.append(float(r))
        scales.append(float(info['penalty_scale']))
        if term or trunc:
            m = info['episode_metrics']
            new_pen = np.sum([terms[f'pen/{k}'] for k in PEN], axis=0)
            new_pos = np.sum([terms[f'rew/{k}'] for k in POS], axis=0)
            return {'level': level, 'behaviour': behaviour, 'seed': seed, 'rewards': rewards, 'terminated': bool(term), 'success_at': success_at,
                    'steps': len(rewards), 'scale_p5': float(np.percentile(scales, 5)), 'wiped': float(np.mean(np.array(scales) < 0.05)),
                    'terms': {k: [float(np.mean(v)), float(np.percentile(v, 50)), float(np.percentile(v, 95)), float(np.max(v))] for k, v in terms.items()},
                    'new_pen_max': float(new_pen.max()), 'new_pos_max': float(new_pos.max()),
                    'forward_m': m['forward_disp_m'], 'reached': m['reached']}


def disc(rs):
    return float(sum(r * GAMMA ** i for i, r in enumerate(rs)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--set', nargs='*', default=[], metavar='KEY=VALUE', help='Goal V4 overrides (env_goal4.GOAL4 keys)')
    ap.add_argument('--episodes', type=int, default=12)
    ap.add_argument('--ref-crouch-mm', type=float, help='reference crouch proposal (current 12.8 mm; recommended 9)')
    a = ap.parse_args()
    over = {k: float(v) for k, v in (x.split('=') for x in a.set)}
    if a.ref_crouch_mm is not None:
        over['ref'] = {'crouch_m': a.ref_crouch_mm / 1000.0}
    from blue_bot_rl.v2.env_goal4 import GOAL4
    seeds = range(870000, 870000 + a.episodes)
    tasks = [(lv, 'walk', s, over) for lv in (0.0, 0.5, 1.0) for s in seeds]
    tasks += [(lv, b, s, over) for lv in (0.0, 1.0) for b in ('stand', 'shuffle') for s in list(seeds)[:6]]
    with mp.get_context('spawn').Pool(10) as pool:
        rows = pool.map(episode, tasks, chunksize=1)
    g4 = {**GOAL4, **over}
    res, ok, why = {}, True, []
    for lv in (0.0, 0.5, 1.0):
        for b in ('walk', 'stand', 'shuffle'):
            rs = [r for r in rows if r['level'] == lv and r['behaviour'] == b]
            if not rs:
                continue
            keys = rs[0]['terms'].keys()
            res[f'{b}@{lv}'] = {'episodes': len(rs), 'return': float(np.mean([sum(r['rewards']) for r in rs])),
                                'disc_return': float(np.mean([disc(r['rewards']) for r in rs])),
                                'reward_per_step': float(np.mean([np.mean(r['rewards']) for r in rs])),
                                'steps': float(np.mean([r['steps'] for r in rs])), 'terminated': float(np.mean([r['terminated'] for r in rs])),
                                'scale_p5': float(np.mean([r['scale_p5'] for r in rs])), 'wiped': float(np.mean([r['wiped'] for r in rs])),
                                'new_pen_max': max(r['new_pen_max'] for r in rs), 'new_pos_max': max(r['new_pos_max'] for r in rs),
                                'forward_m': float(np.mean([r['forward_m'] for r in rs])), 'success': float(np.mean([r['reached'] for r in rs])),
                                'terms': {k: np.mean([r['terms'][k] for r in rs], axis=0).round(4).tolist() for k in keys}}
    W = {lv: res[f'walk@{lv}'] for lv in (0.0, 0.5, 1.0)}

    def cont_gap(lv):
        """Value of continuing minus the termination reward (-10) at every WALKING step (before the goal is reached; the
        falling moment itself, which already contains the -10, excluded). The post-success hold (Goal V2's own 'stay' /
        progress terms turn negative when the robot walks past the target, <= 3 s before truncation) is reported apart."""
        gaps, post = [], []
        for r in (r for r in rows if r['behaviour'] == 'walk' and r['level'] == lv):
            g, out = 0.0, []
            for x in reversed(r['rewards']):
                g = x + GAMMA * g
                out.append(g + 10.0)
            out = out[::-1]
            out = out[:-10] if r['terminated'] else out
            k = r['success_at'] if r['success_at'] is not None else len(out)
            gaps += out[:k]
            post += out[k:]
        return float(np.percentile(gaps, 5)), float(np.min(gaps)), float(np.min(post)) if post else float('nan')
    gap = {lv: cont_gap(lv) for lv in W}
    ratio = lambda lv, b: W[lv]['disc_return'] / max(res[f'{b}@{lv}']['disc_return'], 1e-9)
    checks = [
        ('Goal V2 keeps >= 85 % of its level-0 return at every level', all(W[lv]['return'] >= 0.85 * W[0.0]['return'] for lv in W),
         ', '.join(f'{lv}: {W[lv]["return"]:.0f} ({100 * W[lv]["return"] / W[0.0]["return"]:.0f} %)' for lv in W)),
        ('reward never wiped (multiplier < 0.05 on < 2 % of steps); 5th-percentile multiplier >= 85 % of Goal V2\'s own (level 0)',
         all(W[lv]['wiped'] < 0.02 and W[lv]['scale_p5'] >= 0.85 * W[0.0]['scale_p5'] for lv in W),
         ', '.join(f'{lv}: p5 {W[lv]["scale_p5"]:.2f} wiped {100 * W[lv]["wiped"]:.1f} %' for lv in W)),
        ('new penalties inside their budget', all(W[lv]['new_pen_max'] <= g4['pen_budget'] + 1e-9 for lv in W), f'max {max(W[lv]["new_pen_max"] for lv in W):.3f} <= {g4["pen_budget"]}'),
        ('positive new terms inside their budget', all(W[lv]['new_pos_max'] <= g4['pos_budget'] + 1e-9 for lv in W), f'max {max(W[lv]["new_pos_max"] for lv in W):.3f}'),
        ('progress reward stays positive for walking', all(W[lv]['terms']['rew/progress'][0] > 0 for lv in W),
         ', '.join(f'{W[lv]["terms"]["rew/progress"][0]:.2f}' for lv in W)),
        ('walking beats STANDING STILL by >= 1.5x (discounted) and the margin keeps >= 90 % of Goal V2\'s own',
         all(ratio(lv, 'stand') >= 1.5 for lv in (0.0, 1.0)) and ratio(1.0, 'stand') >= 0.9 * ratio(0.0, 'stand'),
         ', '.join(f'{lv}: x{ratio(lv, "stand"):.2f}' for lv in (0.0, 1.0))),
        ('walking beats SHUFFLING IN PLACE by >= 1.5x and the margin keeps >= 90 % of Goal V2\'s own',
         all(ratio(lv, 'shuffle') >= 1.5 for lv in (0.0, 1.0)) and ratio(1.0, 'shuffle') >= 0.9 * ratio(0.0, 'shuffle'),
         ', '.join(f'{lv}: x{ratio(lv, "shuffle"):.2f}' for lv in (0.0, 1.0))),
        ('EARLY TERMINATION never pays: value of continuing > the -10 termination at EVERY step, 5th-percentile margin >= 85 % '
         'of Goal V2\'s own; after success too (post-goal fix)',
         all(gap[lv][1] > 0 for lv in W) and gap[1.0][0] >= 0.85 * gap[0.0][0]
         and all(gap[lv][2] > 0 for lv in W if math.isfinite(gap[lv][2])),
         ', '.join(f'{lv}: p5 {gap[lv][0]:.1f} min {gap[lv][1]:.1f} post-success min {gap[lv][2]:.1f}' for lv in W))]
    fall = {str(lv): gap[lv] for lv in W}
    print(f'{"term (Goal V2 policy, walk)":28s} ' + ' '.join(f'{"L" + str(lv) + " mean/p95":>18s}' for lv in W))
    keys = sorted(W[1.0]['terms'], key=lambda k: (not k.startswith(('rew/v4', 'pen/v4')), k))
    for k in keys:
        print(f'{k:28s} ' + ' '.join(f'{W[lv]["terms"][k][0]:9.4f}/{W[lv]["terms"][k][2]:8.4f}' for lv in W))
    print(f'\n{"behaviour@level":16s} {"return":>8s} {"disc":>7s} {"r/step":>7s} {"steps":>6s} {"term%":>6s} {"mult p5":>7s} {"fwd m":>6s} {"1m ok":>5s}')
    for k, v in res.items():
        print(f'{k:16s} {v["return"]:8.0f} {v["disc_return"]:7.1f} {v["reward_per_step"]:7.3f} {v["steps"]:6.0f} {100 * v["terminated"]:6.0f} '
              f'{v["scale_p5"]:7.2f} {v["forward_m"]:6.2f} {v["success"]:5.2f}')
    print()
    for name, c, d in checks:
        print(f'[{"PASS" if c else "FAIL"}] {name} ({d})')
        ok &= bool(c)
        if not c:
            why.append(name)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / 'reward_replay.json').write_text(json.dumps({'overrides': over, 'goal4': g4, 'results': res, 'continuation_margin_p5_min': fall,
                                                        'checks': [(n, bool(c), d) for n, c, d in checks], 'accepted': ok}, indent=1) + '\n')
    print('\nCONFIGURATION ACCEPTED' if ok else '\nCONFIGURATION REJECTED: ' + '; '.join(why))
    sys.exit(0 if ok else 1)


if __name__ == '__main__':
    main()
