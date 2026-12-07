#!/usr/bin/env python3
"""Goal V4 post-goal reward check (SIMULATION ONLY - no training). The UNCHANGED Goal V2 policy walks to a target; at the
moment of success the SAME seeded episode is branched (deterministic replay) into:
  hold       the policy continues (Goal V2 steps in place / drifts at command 0)
  stand      reference faded to the home crouch over 0.5 s + zero residual (stable balance, no stepping)
  overshoot  the command is forced to keep walking at 0.05 m/s (leaves the target region)
  fall       counterfactual: termination (-10) right after success
and the discounted post-success return G (gamma 0.99, until truncation 3 s after success) is compared, with the old
(Goal V2) post-goal reward and with the Goal V4 fix. Pre-success rewards must be IDENTICAL with and without the fix.

    .venv/bin/python scripts/v4_post_goal_replay.py                # ~2 min -> results/v4/post_goal_replay.json
Exit code 0 = all checks pass with the fix.
"""
import argparse
import json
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


def episode(task):
    fix, scen, case, target, seed, crouch, level = task
    from stable_baselines3 import PPO
    from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize
    from blue_bot_rl.v2.command_seq import CommandSequence
    from blue_bot_rl.v2.config_v2 import V2Config
    from blue_bot_rl.v2.env_goal3 import _SeqCtrl
    from blue_bot_rl.v2.env_goal4 import BlueBotGoal4Env, make_goal4
    cfg = V2Config.load(V2)
    over = {'rehearsal': 0.0, 'post_goal_fix': fix}
    if crouch:
        over['ref'] = {'crouch_m': crouch / 1000.0}
    make_goal4(cfg, over)
    cd = cfg.to_dict()
    if 'm' not in _CACHE:
        vn = VecNormalize.load(str(V2 / 'vecnormalize.pkl'), DummyVecEnv([lambda: BlueBotGoal4Env(cd)]))
        vn.training = False
        _CACHE['m'] = (PPO.load(str(V2 / 'final_model.zip'), device='cpu'), vn)
    model, vn = _CACHE['m']
    env = BlueBotGoal4Env(cd)
    env.set_curriculum_state(json.loads((V2 / 'curriculum.json').read_text()))
    env.set_v4_level(level)
    if case == 'train':                              # the TRAINING distribution (where the -13.9 case was found)
        env.physics_level, env.mix_c = 1.0, 1.0
        obs, _ = env.reset(seed=seed)
    else:
        env.ref_amp = 0.7325
        env.eval_case, env.eval_mode, env.eval_gate, env.eval_distance = case, 'goal', False, target
        env.cfg.randomization.enabled = case == 'randomized'
        obs, _ = env.reset(seed=seed, options={'target_m': target, 'mode': 'goal'})
    pre, post, terms, dists, floor = [], [], defaultdict(float), [], 0
    inside_flags, term_flags = [], []
    branched = False
    amp0 = env.ref_amp
    k_branch = None
    while True:
        succ = env.goal['success_t'] is not None
        if succ and not branched:
            branched, k_branch = True, len(pre)
            if scen == 'fall':
                return {'fix': fix, 'scen': scen, 'seed': seed, 'case': case, 'target': target, 'success': True, 'pre': pre,
                        'G': -10.0, 'terminated': True, 'steps': 0}
            if scen == 'overshoot':
                seq = CommandSequence(env.np_random, 1e3, accel=(1.0, 1.0))      # keep walking at 0.05 m/s at once
                seq.segments = [(0.05, 1e9)]
                seq.v = 0.05
                env.ctrl = _SeqCtrl(seq)
        if branched and scen == 'stand':
            env.ref_amp = max(0.0, env.ref_amp - amp0 * env.dt / 0.5)
            act = np.zeros(env.nu)
        else:
            act = model.predict(vn.normalize_obs(obs[None]), deterministic=True)[0][0]
        obs, r, term, trunc, info = env.step(act)
        if branched:
            post.append(float(r))
            dists.append(env.target_distance())
            inside_flags.append(env.target_distance() < env.g['success_radius'])
            term_flags.append(bool(term))
            floor += info.get('rew/post_floor', 0.0) > 0
            for k, v in info.items():
                if k.startswith(('rew/', 'pen/')):
                    terms[k] += float(v)
        else:
            pre.append(float(r))
        if term or trunc:
            if not branched:
                return {'fix': fix, 'scen': scen, 'seed': seed, 'case': case, 'target': target, 'success': False, 'pre': pre}
            n = max(len(post), 1)
            g, gt = 0.0, []
            for x in reversed(post):                                  # continuation value from EVERY post-success state
                g = x + GAMMA * g
                gt.append(g)
            upr = [x for x, t in zip(post, term_flags) if not t]
            rin = [x for x, i, t in zip(post, inside_flags, term_flags) if i and not t]
            rout = [x for x, i, t in zip(post, inside_flags, term_flags) if not i and not t]
            return {'G_t_min': float(min(gt[10:] if term else gt)) if gt else float('nan'),
                    'min_r_upright': float(min(upr)) if upr else float('nan'),
                    'r_in': float(np.mean(rin)) if rin else float('nan'), 'r_out': float(np.mean(rout)) if rout else float('nan'),'fix': fix, 'scen': scen, 'seed': seed, 'case': case, 'target': target, 'success': True, 'pre': pre,
                    'G': float(sum(x * GAMMA ** i for i, x in enumerate(post))), 'mean_r': float(np.mean(post)), 'min_r': float(min(post)),
                    'terminated': bool(term), 'steps': len(post), 'outside_share': float(np.mean(np.array(dists) > 0.10)),
                    'final_dist_m': float(dists[-1]), 'floor_steps': int(floor), 'terms': {k: v / n for k, v in terms.items()}}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--crouch-mm', type=float, default=9.0, help='reference crouch of the pilot (12.8 = original)')
    ap.add_argument('--level', type=float, default=1.0, help='Goal V4 introduction level during the replay')
    a = ap.parse_args()
    seeds = [(c, t, s) for c, t in (('nominal', 0.25), ('nominal', 0.5), ('randomized', 0.25), ('randomized', 0.5), ('randomized', 1.0))
             for s in range(880000, 880006)] + [('train', 0.0, s) for s in range(870000, 870012)]
    tasks = [(fix, scen, c, t, s, a.crouch_mm, a.level) for fix in (False, True) for scen in ('hold', 'stand', 'overshoot', 'fall') for c, t, s in seeds]
    with mp.get_context('spawn').Pool(10) as pool:
        rows = pool.map(episode, tasks, chunksize=1)
    ok_rows = [r for r in rows if r['success']]
    key = lambda r: (r['case'], r['target'], r['seed'])
    succ_keys = sorted({key(r) for r in ok_rows if r['fix'] and r['scen'] == 'hold'})
    res, checks = {}, []
    for fix in (False, True):
        for scen in ('hold', 'stand', 'overshoot', 'fall'):
            rs = [r for r in ok_rows if r['fix'] == fix and r['scen'] == scen and key(r) in succ_keys]
            res[f'{"fixed" if fix else "goal_v2"}/{scen}'] = {
                'n': len(rs), 'G_mean': float(np.mean([r['G'] for r in rs])), 'G_min': float(np.min([r['G'] for r in rs])),
                'mean_r': float(np.mean([r.get('mean_r', np.nan) for r in rs])) if scen != 'fall' else -10.0,
                'min_r': float(np.min([r.get('min_r', np.inf) for r in rs])) if scen != 'fall' else -10.0,
                'terminated': float(np.mean([r['terminated'] for r in rs])),
                'outside_share': float(np.mean([r.get('outside_share', np.nan) for r in rs])) if scen != 'fall' else float('nan'),
                'floor_steps': int(sum(r.get('floor_steps', 0) for r in rs)),
                'G_t_min': float(np.nanmin([r.get('G_t_min', np.nan) for r in rs])) if scen != 'fall' else -10.0,
                'min_r_upright': float(np.nanmin([r.get('min_r_upright', np.nan) for r in rs])) if scen != 'fall' else float('nan'),
                'r_in': float(np.nanmean([r.get('r_in', np.nan) for r in rs])) if scen != 'fall' else float('nan'),
                'r_out': float(np.nanmean([r.get('r_out', np.nan) for r in rs])) if scen != 'fall' else float('nan'),
                'terms': {k: float(np.mean([r['terms'].get(k, 0.0) for r in rs])) for k in (rs[0]['terms'] if rs and 'terms' in rs[0] else {})}}
    pair = lambda fix, scen: {key(r): r for r in ok_rows if r['fix'] == fix and r['scen'] == scen}
    F, O = {s: pair(True, s) for s in ('hold', 'stand', 'overshoot')}, {s: pair(False, s) for s in ('hold', 'stand', 'overshoot')}
    upright = lambda r: not r['terminated']
    old_bad = sum(1 for s in ('hold', 'overshoot') for k in succ_keys if k in O[s] and O[s][k].get('G_t_min', 0) < -10.0)
    pre_same = all(abs(sum(a['pre']) - sum(b['pre'])) < 1e-9 for a in rows for b in rows
                   if a['fix'] and not b['fix'] and a['scen'] == b['scen'] and key(a) == key(b))
    fx = lambda s: res[f'fixed/{s}']
    ov = lambda s: res[f'goal_v2/{s}']
    print(f'Goal V2 post-goal reward: {old_bad} branch(es) where staying up from some post-success state is worth LESS than falling '
          f'(worst continuation hold {ov("hold")["G_t_min"]:.1f}, overshoot {ov("overshoot")["G_t_min"]:.1f} vs -10) - '
          + ('problem REPRODUCED' if old_bad else 'not below -10 on these seeds'))
    checks += [
        ('pre-success reward IDENTICAL with and without the fix (Goal V2 walking incentives untouched)', pre_same, ''),
        ('FIX: from EVERY post-success state, staying up (hold / stand / overshoot) is worth more than falling',
         all(fx(s)['G_t_min'] > -10.0 for s in ('hold', 'stand', 'overshoot')),
         f'worst continuation hold {fx("hold")["G_t_min"]:.1f}, stand {fx("stand")["G_t_min"]:.1f}, overshoot {fx("overshoot")["G_t_min"]:.1f}'),
        ('FIX: per-step reward never below the 0.05 floor while upright after success',
         min(fx(s)['min_r_upright'] for s in ('hold', 'stand', 'overshoot')) >= 0.05 - 1e-9,
         f'min {min(fx(s)["min_r_upright"] for s in ("hold", "stand", "overshoot")):.3f}'),
        ('FIX: ordering stand (stable stop in the region) > hold (Goal V2 stepping / creeping) > overshoot (walking away) > fall',
         fx('stand')['G_mean'] > fx('hold')['G_mean'] > fx('overshoot')['G_mean'] > -10.0,
         f'{fx("stand")["G_mean"]:.1f} > {fx("hold")["G_mean"]:.1f} > {fx("overshoot")["G_mean"]:.1f} > -10'),
        ('FIX: leaving the target region is still clearly penalized (per-step reward outside <= inside - 0.5)',
         all(fx(s)['r_out'] <= fx(s)['r_in'] - 0.5 for s in ('hold', 'overshoot') if np.isfinite(fx(s)['r_out'])),
         ', '.join(f'{s}: inside {fx(s)["r_in"]:.2f} / outside {fx(s)["r_out"]:.2f}' for s in ('hold', 'overshoot'))),
        ('FIX: bounded post-goal terms (leaving penalty >= -0.7, stillness <= 0.5 per step)',
         all(-0.7 - 1e-9 <= r['terms'].get('rew/progress', 0) and r['terms'].get('rew/post_still', 0) <= 0.5 + 1e-9 for s in F for r in F[s].values()), ''),
    ]
    print(f'{len(succ_keys)} successful arrivals branched (nominal / randomized 0.25 / 0.5 / 1.0 m + training distribution); crouch '
          f'{a.crouch_mm} mm, level {a.level}')
    print(f'\n{"reward/scenario":22s} {"G mean":>7s} {"worst G_t":>9s} {"r/step":>7s} {"min r up":>8s} {"r in":>6s} {"r out":>6s} {"fell %":>6s} {"outside %":>9s}')
    for k, v in res.items():
        print(f'{k:22s} {v["G_mean"]:7.1f} {v["G_t_min"]:9.1f} {v["mean_r"]:7.3f} {v.get("min_r_upright", float("nan")):8.2f} '
              f'{v.get("r_in", float("nan")):6.2f} {v.get("r_out", float("nan")):6.2f} {100 * v["terminated"]:6.0f} {100 * v["outside_share"]:9.0f}')
    print('\npost-success term means (fixed reward): ' + ', '.join(
        f'{s}: progress {fx(s)["terms"].get("rew/progress", 0):+.2f} stay {fx(s)["terms"].get("rew/stay", 0):+.2f} still '
        f'{fx(s)["terms"].get("rew/post_still", 0):.2f} step_event {fx(s)["terms"].get("rew/step_event", 0):.2f}' for s in ('hold', 'stand', 'overshoot')))
    print('post-success term means (Goal V2 reward): ' + ', '.join(
        f'{s}: progress {res[f"goal_v2/{s}"]["terms"].get("rew/progress", 0):+.2f} stay {res[f"goal_v2/{s}"]["terms"].get("rew/stay", 0):+.2f}'
        for s in ('hold', 'stand', 'overshoot')))
    allok = True
    print()
    for name, c, d in checks:
        print(f'[{"PASS" if c else "FAIL"}] {name} {("(" + d + ")") if d else ""}')
        allok &= bool(c)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / 'post_goal_replay.json').write_text(json.dumps({'crouch_mm': a.crouch_mm, 'level': a.level, 'arrivals': len(succ_keys), 'results': res,
                                                           'checks': [(n, bool(c), d) for n, c, d in checks], 'goal_v2_reward_bad_branches': old_bad, 'passed': allok}, indent=1, default=float) + '\n')
    print('\nPOST-GOAL FIX VERIFIED' if allok else '\nPOST-GOAL CHECKS FAILED')
    sys.exit(0 if allok else 1)


if __name__ == '__main__':
    main()
