"""startup_v20 sequence runner + summaries (SIMULATION ONLY). One continuous MuJoCo state per attempt (no reset / re-homing between commands);
pose, joint targets, observation history and servo lag carry across commands exactly as in turn_90_v4 (soft restart = the Pi's).

Families (both orders, no reset):
  PRES  walk -> STOP -> hold -> turn A -> hold -> walk on the new heading -> STOP -> hold -> turn B -> hold     (the presentation sequence)
  TT    walk -> STOP -> hold -> turn A -> hold -> turn B (right after A's hold, as on the floor) -> hold -> walk on the new heading -> STOP -> hold
Candidate = {'parent': 't17p50' | 'v3late', 'blend': 'B0' | 'B1' | 'B2', 'corr': None | path to a correction PPO zip}.
"""
import copy
import math

import numpy as np

import common20 as C20
import common4 as C4
import seq4

_ENV, _CORR = {}, {}


def env_for(profile, v_turn):
    key = (profile, float(v_turn))
    if key not in _ENV:
        import torch as th
        th.set_num_threads(1)
        from env20 import StartEnv
        cfg = C4.C17.load_config(C4.CFG17)
        env = StartEnv(C4.C17.cfg_d_turn(cfg), C4.K3['fin'], C4.K1_STOP, profile=profile, v_turn=v_turn, plan_watchdog=True)
        C4.C17.push_state(env)
        _ENV[key] = env
    return _ENV[key]


def corr_pol(path):
    if path not in _CORR:
        from stable_baselines3 import PPO
        _CORR[path] = PPO.load(path, device='cpu')
    return _CORR[path]


def family_seq(fam, sign, t_stop, hold=3.0, walk2=6.0):
    if fam == 'PRES':
        return seq4.presentation_seq(sign, t_stop=t_stop, hold=hold, walk2=walk2, second_turn=True)
    return [{'kind': 'walkstop', 'v': C20.V, 't_stop': t_stop, 'hold': hold},
            {'kind': 'turn', 'angle': sign * 90.0, 't_cmd': 0.0, 'hold': hold},
            {'kind': 'turn', 'angle': -sign * 90.0, 't_cmd': 0.0, 'hold': hold},
            {'kind': 'walkstop', 'v': C20.V, 't_stop': walk2, 'hold': hold, 'heading': 'final'}]


def tasks(cands, block, n_seeds, stresses=('nominal', 'fwd', 'fwd_lag', 'back'), fams=('PRES', 'TT'), orders=('LR', 'RL'), offset=0):
    T = []
    for surf, grip in C20.SURFACES:
        for i in range(n_seeds):
            s = C20.SEEDS[block] + offset + i
            t_stop = float(np.random.default_rng([s, 2020]).uniform(4.0, 7.0))
            for pl in C20.PLACEMENTS:
                for st in stresses:
                    for fam in fams:
                        for od in orders:
                            seq = family_seq(fam, +1 if od == 'LR' else -1, t_stop)
                            for name, c in cands.items():
                                P = C20.PARENTS[c['parent']]
                                T.append({'name': name, 'parent': c['parent'], 'blend': c.get('blend', 'B0'), 'corr': c.get('corr'), 'turn': P['turn'],
                                          'profile': P['profile'], 'v_turn': P['v_turn'], 'stop': 'S17', 'seed': s, 'placement': pl, 'grip': grip,
                                          'surface': surf, 'stress': st, 'family': fam, 'order': od, 'seq': seq, 'set': block})
    return T


def run_sequence(task):
    import torch as th
    th.set_num_threads(1)
    from env20 import pi_features
    env = env_for(task['profile'], task['v_turn'])
    env.set_variant(blend=task.get('blend', 'B0'), stress=task.get('stress', 'nominal'))
    env._corr_policy = task.get('corr')
    cp = corr_pol(task['corr']) if task.get('corr') else None
    seq = copy.deepcopy(task['seq'])
    cand = {'turn': task['turn'], 'walker': 'W', 'stop': 'S17'}
    for s in seq:
        s['walk_drv'], s['stop_drv'] = seq4.drivers(cand, s)
    c15 = C4.C17.cfg15()
    mu = task.get('mu')
    if mu is None:
        import eval15 as E15
        mu = E15.grip_mu(c15, task['grip'], task['seed'])
    env.set_eval(task['placement'], c15['robot']['mass_kg'], 'pi', mu, trace=False)
    env.set_cmd(seq[0].get('v', C20.V))
    env.set_push(None)
    env.set_sequence(seq)
    obs, _ = env.reset(seed=int(task['seed']))
    info = {}
    cap = {'t': [], 'qpos': []} if task.get('capture') else None
    cap_until = float(task.get('capture_s', 1e9))
    while True:
        d = env.driver()
        k = 'walker' if d in ('W', 'W_STR', 'WCHILD') else ('stop' if d == 'S17' else 'turn')
        if cp is not None and env.corr_active:
            env.corr_cmd = C20.expand_corr(np.clip(cp.predict(pi_features(env)[None], deterministic=True)[0][0], -1.0, 1.0))
        a = seq4.pol(d).predict(env.view(obs, k)[None], deterministic=True)[0][0]
        obs, _, term, trunc, info = env.step(a)
        if cap is not None:
            tg = env.t_off + float(env.env.episode.t)
            if tg <= cap_until:
                cap['t'].append(tg)
                cap['qpos'].append(env.env.data.qpos.copy())
        if term or trunc:
            break
    S = info['seq4']
    out = seq4.score(task, S, len(seq))
    for k2 in ('parent', 'blend', 'corr', 'stress', 'family'):
        out[k2] = task.get(k2)
    out['starts'] = S.get('starts', [])
    for st in out['starts']:
        if not task.get('keep_trace'):
            st.pop('trace', None)
    out['phys'] = {k: (float(v) if isinstance(v, (int, float, np.floating)) else v) for k, v in (getattr(env.env, 'phys', {}) or {}).items()}
    if cap is not None:
        out['capture'] = cap
    return out


def pool(T, workers):
    return seq4.pool(T, workers, run_sequence)


# ------------------------------------------------------------------ summaries
def _med(a):
    a = [x for x in a if x is not None]
    return float(np.median(a)) if a else None


def _pct(a, q):
    a = [x for x in a if x is not None]
    return float(np.percentile(a, q)) if a else None


START_KINDS = {'initial': 'initial walk', 'restart': 'restart (walk after STOP)', 'walk_after_turn': 'walk after turn',
               'turn_L': 'left turn from standing', 'turn_R': 'right turn from standing',
               'turn_L_after_turn': 'left turn right after a right turn', 'turn_R_after_turn': 'right turn right after a left turn'}


def start_stats(starts):
    n = len(starts)
    bal = [s for s in starts if C20.is_balance(s.get('stop'))]
    stops = {}
    for s in starts:
        if s.get('stop'):
            stops[s['stop']] = stops.get(s['stop'], 0) + 1
    return {'n': n, 'balance_fail': len(bal), 'balance_ci95': C20.wilson(len(bal), n) if n else None, 'stops': stops,
            'pitch_max_med': _med([s['pitch_max'] for s in starts]), 'pitch_max_p95': _pct([s['pitch_max'] for s in starts], 95),
            'pitch_min_p05': _pct([s['pitch_min'] for s in starts], 5),
            'rate_max_med': _med([s['rate_max'] for s in starts]), 'rate_max_p95': _pct([s['rate_max'] for s in starts], 95),
            'useful_t_med': _med([s['useful_t'] for s in starts]), 'no_useful': sum(1 for s in starts if s['useful_t'] is None),
            'first_step_t_med': _med([s['first_step_t'] for s in starts]),
            'prog3_med': _med([s['prog_3'] for s in starts]), 'prog6_med': _med([s['prog_6'] for s in starts]),
            'tgt_jump_med_deg': _med([s['tgt_jump_max_deg'] for s in starts]), 'tgt_jump_max_deg': max([s['tgt_jump_max_deg'] for s in starts], default=None)}


def summarize(rows):
    out = {}
    for n in sorted({r['name'] for r in rows}):
        R = [r for r in rows if r['name'] == n]
        d = {'n_sequences': len(R)}
        k = sum(1 for r in R if r['completed'])
        d['completed'] = k
        d['completed_ci95'] = C20.wilson(k, len(R))
        for fam in ('PRES', 'TT'):
            X = [r for r in R if r['family'] == fam]
            kk = sum(1 for r in X if r['completed'])
            d[f'{fam}_completed'] = (kk, len(X))
        for st in C20.STRESS:
            X = [r for r in R if r['stress'] == st]
            if X:
                d[f'stress_{st}'] = {'completed': sum(1 for r in X if r['completed']), 'n': len(X),
                                     'early_balance_fail': sum(1 for r in X for s in r['starts'] if C20.is_balance(s.get('stop')))}
        for surf, _ in C20.SURFACES:
            X = [r for r in R if r['surface'] == surf]
            d[f'{surf}_completed'] = (sum(1 for r in X if r['completed']), len(X))
        allst = [s for r in R for s in r['starts']]
        d['early_balance_fail'] = sum(1 for s in allst if C20.is_balance(s.get('stop')))
        d['seq_with_early_balance_fail'] = sum(1 for r in R if any(C20.is_balance(s.get('stop')) for s in r['starts']))
        d['seq_balance_ci95'] = C20.wilson(d['seq_with_early_balance_fail'], len(R))
        d['by_start'] = {lab: start_stats([s for s in allst if s['label'] == lab]) for lab in START_KINDS if any(s['label'] == lab for s in allst)}
        ff = {}
        for r in R:
            f = r['first_fail']
            if f:
                key = f"{f['segment']}: {f['why']}"
                ff[key] = ff.get(key, 0) + 1
        d['first_fail'] = dict(sorted(ff.items(), key=lambda x: -x[1]))
        W = [s for r in R for s in r['segs'] if s['kind'] == 'walkstop' and not s['protective']]
        d['walk_adv_med_m'] = _med([s['advance_m'] for s in W])
        d['walk_lat_ratio_med'] = _med([abs(s['lateral_m']) / max(s['advance_m'], 0.02) for s in W])
        T = [s for r in R for s in r['segs'] if s['kind'] == 'turn']
        d['turn_strict'] = (sum(1 for s in T if s.get('turn_strict')), len(T))
        d['turn_final_err_med'] = _med([abs(s['final_err_deg']) for s in T if s.get('final_err_deg') is not None])
        stops = [s for r in R for s in r['segs'] if s['kind'] == 'walkstop']
        d['stop_hold_ok'] = (sum(1 for s in stops if seq4.seg_ok(dict(s, advance_m=1.0))), len(stops))
        out[n] = d
    return out
