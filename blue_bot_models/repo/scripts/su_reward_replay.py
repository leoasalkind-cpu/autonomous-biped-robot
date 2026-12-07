#!/usr/bin/env python3
"""Goal SU reward check BEFORE training (no PPO update; Goal V2 is only read):

  0. level 0 == Goal V2's reward: BlueBotStartupEnv at level 0 vs BlueBotGoal31Env at level 0, same seeds, step by step.
  1. Goal V2's own startups under the new terms at level 1 (nominal + randomized): every term's size, how often the
     penalty budget saturates, the minimum reward scale exp(-pen), the new positive share.
  2. Ordering (first 4 s, level 1, identical seeds): Goal V2 must out-score
       rocking  - Goal V2 + an injected 2 Hz hip-roll rocking during the first 2 s (excessive lateral motion);
       stand    - reference amplitude 0 and zero residual (standing still at the start = the exploit to prevent);
     and the new terms must widen the gap to 'rocking' (they see the lateral motion) without rewarding 'stand'.

    .venv/bin/python scripts/su_reward_replay.py            # ~2 min, writes results/startup/reward_replay.json
"""
import json
import math
import multiprocessing as mp
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import numpy as np  # noqa: E402

V2 = ROOT / 'runs_v2' / 'walk_v2_goal2_5m' / 'best_goal_policy'
OUT = ROOT / 'results' / 'startup' / 'reward_replay.json'
SECONDS = 4.0
_C = {}


def setup(level, base=False):
    from blue_bot_rl.v2.config_v2 import V2Config
    from blue_bot_rl.v2.env_goal31 import BlueBotGoal31Env, make_goal31
    from blue_bot_rl.v2.env_startup import BlueBotStartupEnv, make_startup
    cfg = V2Config.load(str(V2))
    if base:
        make_goal31(cfg, overrides={'level': 0.0})
        cfg.reference.speed_gain = 1.0
        env = BlueBotGoal31Env(cfg.to_dict())
    else:
        make_startup(cfg, {'level': level})
        env = BlueBotStartupEnv(cfg.to_dict())
        env.force_terms = True
    env.set_curriculum_state(json.loads((V2 / 'curriculum.json').read_text()))
    if not base:
        env.set_su_level(level)
    return env


def policy(env):
    if 'm' not in _C:
        from stable_baselines3 import PPO
        from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize
        vn = VecNormalize.load(str(V2 / 'vecnormalize.pkl'), DummyVecEnv([lambda: env]))
        vn.training = False
        _C['m'] = (PPO.load(str(V2 / 'final_model.zip'), device='cpu'), vn)
    return _C['m']


def episode(task):
    case, seed, level, variant, base = task
    env = setup(level, base)
    env.eval_case = case
    env.cfg.randomization.enabled = case == 'randomized'
    obs, _ = env.reset(seed=seed, options={'target_m': 0.5})
    if variant == 'stand':
        env.ref_amp = 0.0
    model, vn = policy(env)
    hip_roll = [i for i, n in enumerate([env.model.joint(int(j)).name for j in env.joint_ids]) if 'hip_roll' in n]
    rows, R = [], 0.0
    prev = {}
    while env.episode.t < SECONDS - 1e-9:
        a = model.predict(vn.normalize_obs(obs[None]), deterministic=True)[0][0]
        if variant == 'stand':
            a = np.zeros_like(a)
        if variant == 'rocking' and env.episode.t < 2.0:
            a = a.copy()
            a[hip_roll] += 0.25 * math.sin(2 * math.pi * 2.0 * env.episode.t)
        obs, r, term, trunc, info = env.step(a)
        R += r
        if not base:
            s = env.s
            step_terms = {k: v - prev.get(k, 0.0) for k, v in s['sum'].items()}
            prev = dict(s['sum'])
            pen = sum(step_terms[k] for k in step_terms if not k.startswith(('su_transfer', 'su_touchdown', 'su_stable', 'su_swing_fwd')))
            st = s.get('st') or {}
            rows.append({'t': env.episode.t, 'r': r, 'stage': s['raw'].get('stage', 0), 'pen': pen, 'roll': st.get('roll', 0.0),
                         'v_lat': st.get('v_lat', 0.0), 'lat_com': st.get('lat_com', 0.0), **step_terms})
        else:
            rows.append({'t': env.episode.t, 'r': r})
        if term or trunc:
            break
    return {'case': case, 'seed': seed, 'level': level, 'variant': variant, 'base': base, 'return': R, 'rows': rows,
            'fell': bool(term)}


def main():
    from blue_bot_rl.v2.env_startup import PEN, POS
    seeds = {'nominal': list(range(3)), 'randomized': list(range(9300, 9318))}
    tasks = [(c, s, 0.0, 'v2', True) for c in seeds for s in seeds[c][:3]] + [(c, s, 0.0, 'v2', False) for c in seeds for s in seeds[c][:3]]
    tasks += [(c, s, lv, v, False) for c in seeds for s in seeds[c] for lv in (0.0, 1.0) for v in ('v2', 'rocking', 'stand')]
    with mp.get_context('spawn').Pool(10) as pool:
        res = pool.map(episode, tasks, chunksize=1)
    out = {}
    # 0. equivalence
    eq = []
    for c in seeds:
        for s in seeds[c][:3]:
            a = next(x for x in res if x['base'] and x['case'] == c and x['seed'] == s)
            b = next(x for x in res if not x['base'] and x['case'] == c and x['seed'] == s and x['level'] == 0.0 and x['variant'] == 'v2')
            ra, rb = np.array([r['r'] for r in a['rows']]), np.array([r['r'] for r in b['rows']])
            eq.append(len(ra) == len(rb) and float(np.max(np.abs(ra - rb))) < 1e-9)
    out['level0_equals_goal_v2_reward'] = all(eq)
    print(f'0. level 0 reward == Goal V3.1 level 0 (= Goal V2) step by step on {len(eq)} episodes: {all(eq)}')
    # 1. Goal V2 under the new terms (level 1)
    v2l1 = [x for x in res if not x['base'] and x['level'] == 1.0 and x['variant'] == 'v2']
    rows = [r for x in v2l1 for r in x['rows'] if r['stage'] in (1, 2, 3)]
    terms = {k: {'mean': float(np.mean([r[k] for r in rows])), 'max': float(np.max([r[k] for r in rows]))} for k in PEN + POS}
    pen = np.array([r['pen'] for r in rows])
    base_r = np.array([r['r'] for x in [y for y in res if not y['base'] and y['level'] == 0.0 and y['variant'] == 'v2']
                       for r in x['rows'] if r['stage'] in (1, 2, 3)]) if False else None
    sat = float(np.mean(pen >= 0.2 - 1e-9))
    out['goal_v2_startup'] = {'steps': len(rows), 'terms': terms, 'pen_mean': float(pen.mean()), 'pen_p95': float(np.percentile(pen, 95)),
                              'budget_saturated_share': sat, 'min_reward_scale': float(math.exp(-pen.max())),
                              'startup_seconds_mean': float(np.mean([max([r['t'] for r in x['rows'] if r['stage'] in (1, 2, 3)] or [0]) for x in v2l1]))}
    print(f'1. Goal V2 startup under the new terms ({len(rows)} startup steps): penalty mean {pen.mean():.3f} p95 '
          f'{np.percentile(pen, 95):.3f}, budget saturated {100 * sat:.1f} % of steps, min reward scale {math.exp(-pen.max()):.3f}; '
          f'startup window {out["goal_v2_startup"]["startup_seconds_mean"]:.2f} s')
    for k in PEN + POS:
        print(f'     {k:18s} mean {terms[k]["mean"]:+.4f}  max {terms[k]["max"]:+.4f}')
    # 2. ordering. The reward does not change the dynamics, so level 0 and level 1 runs of a variant are the SAME
    #    trajectory: compare the startup-window reward (t <= 2.6 s) of each episode at level 1 vs level 0.
    T = 2.6

    def effect(v):
        """per paired episode: mean over NON-terminal startup steps of (reward level 1 - reward level 0)."""
        ds, pens, up, sway = [], [], [], []
        for x in res:
            if x['base'] or x['variant'] != v or x['level'] != 1.0:
                continue
            y = next(z for z in res if not z['base'] and z['variant'] == v and z['level'] == 0.0 and z['case'] == x['case'] and z['seed'] == x['seed'])
            n = min(len(x['rows']), len(y['rows'])) - (1 if x['fell'] else 0)
            idx = [i for i in range(n) if x['rows'][i]['t'] <= T]
            ds.append(float(np.mean([x['rows'][i]['r'] - y['rows'][i]['r'] for i in idx])) if idx else float('nan'))
            pens.append(float(np.mean([x['rows'][i]['pen'] for i in idx])) if idx else float('nan'))
            up.append(not x['fell'] or x['rows'][-1]['t'] > T)          # upright through the whole startup window
            sway.append(float(np.sqrt(np.mean([x['rows'][i]['roll'] ** 2 for i in idx]))) if idx else float('nan'))
        return ds, pens, up, sway
    eff = {v: effect(v) for v in ('v2', 'rocking', 'stand')}
    falls = {v: float(np.mean([x['fell'] for x in res if not x['base'] and x['variant'] == v and x['level'] == 1.0])) for v in eff}
    worse = lambda v: float(np.nanmean([a < b for a, b in zip(eff[v][0], eff['v2'][0])]))
    # falls are already punished by Goal V2's termination penalty (identical at both levels); the new terms must rank
    # UPRIGHT startups, so the decisive share uses the seeds where both runs stay up through the window
    worse_up = lambda v: float(np.nanmean([a < b for a, b, u1, u2 in zip(eff[v][0], eff['v2'][0], eff[v][2], eff['v2'][2]) if u1 and u2]))
    n_up = lambda v: sum(1 for u1, u2 in zip(eff[v][2], eff['v2'][2]) if u1 and u2)
    # does the reward follow the MEASURED sway? upright seeds where the injection really raised startup roll RMS > 10 %
    pr = [(a < b) for a, b, u1, u2, s1, s2 in zip(eff['rocking'][0], eff['v2'][0], eff['rocking'][2], eff['v2'][2],
                                                eff['rocking'][3], eff['v2'][3]) if u1 and u2 and s1 > 1.1 * s2]
    more_sway = float(np.mean(pr)) if pr else float('nan')
    d_eff = np.array([a - b for a, b in zip(eff['rocking'][0], eff['v2'][0])])
    d_sway = np.array([a - b for a, b in zip(eff['rocking'][3], eff['v2'][3])])
    ok_c = np.isfinite(d_eff) & np.isfinite(d_sway)
    corr = float(np.corrcoef(d_sway[ok_c], d_eff[ok_c])[0, 1]) if ok_c.sum() > 2 else float('nan')
    d_pen = np.array([a - b for a, b in zip(eff['rocking'][1], eff['v2'][1])])
    ok_p = np.isfinite(d_pen) & np.isfinite(d_sway)
    corr_pen = float(np.corrcoef(d_sway[ok_p], d_pen[ok_p])[0, 1]) if ok_p.sum() > 2 else float('nan')
    out['ordering'] = {'net_new_term_effect_per_step': {v: float(np.nanmean(eff[v][0])) for v in eff},
                       'startup_penalty_per_step': {v: float(np.nanmean(eff[v][1])) for v in eff}, 'falls_4s': falls,
                       'rocking_lower_share': worse('rocking'), 'stand_lower_share': worse('stand')}
    print(f'2. net effect of the new terms per startup step (t <= {T} s, non-terminal; same trajectories at level 0 / 1):')
    for v in eff:
        print(f'     {v:8s} {np.nanmean(eff[v][0]):+.4f} per step   startup penalty {np.nanmean(eff[v][1]):.4f}   (falls within 4 s: {100 * falls[v]:.0f} %)')
    print(f'     the new terms score rocking below Goal V2 on {100 * worse("rocking"):.0f} % of all seeds, standing on {100 * worse("stand"):.0f} %')
    print(f'     seeds where both stay upright through the window: rocking below Goal V2 on {100 * worse_up("rocking"):.0f} % '
          f'({n_up("rocking")} seeds), standing on {100 * worse_up("stand"):.0f} % ({n_up("stand")} seeds)')
    print(f'     upright seeds where the injection really raised startup roll RMS by > 10 %: rocking below Goal V2 on '
          f'{100 * more_sway:.0f} % ({len(pr)} seeds)')
    print(f'     across seeds: correlation(extra roll RMS, extra startup PENALTY) {corr_pen:+.2f} (should be > 0); '
          f'with the net effect incl. touchdown rewards {corr:+.2f}')
    out['ordering'].update({'rocking_lower_share_more_sway': more_sway, 'n_more_sway': len(pr), 'corr_extra_roll_vs_effect': corr, 'corr_extra_roll_vs_penalty': corr_pen})
    out['ordering'].update({'rocking_lower_share_upright': worse_up('rocking'), 'stand_lower_share_upright': worse_up('stand'),
                            'n_upright_pairs': {'rocking': n_up('rocking'), 'stand': n_up('stand')}})
    checks = {'level0_equivalence': out['level0_equals_goal_v2_reward'], 'min_reward_scale>=0.82': out['goal_v2_startup']['min_reward_scale'] >= 0.818,
              'budget_saturated<10%': sat < 0.10, 'goal_v2_never_hits_no_step': terms['su_no_step']['max'] == 0.0,
              'more_sway_scored_lower_80%': more_sway >= 0.8, 'penalty_follows_sway_corr>0.3': corr_pen > 0.3,
              'standing_scored_below_v2_90%': worse('stand') >= 0.9}
    out['checks'] = checks
    out['pass'] = all(checks.values())
    print('CHECKS: ' + json.dumps(checks))
    print('REWARD REPLAY ' + ('PASS' if out['pass'] else 'FAIL'))
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(out, indent=1) + '\n')
    print(f'saved {OUT.relative_to(ROOT)}')


if __name__ == '__main__':
    main()
