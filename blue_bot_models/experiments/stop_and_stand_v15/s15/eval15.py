"""Stop and Stand V15 evaluation (SIMULATION ONLY): identical episodes for every policy (seed, cover mass placement at 1.76 kg, grip -> mu,
settled start, Pi profile ramp to 0.025 m/s; stop episodes: Stop_and_Stand() at a seed-derived time, fixed hold). Policies: a V15 learner
(mode 'learner', 152 inputs) or a walking parent (mode 'parent', 147 inputs; with a stop request this is the stop_and_stand_v1 scripted
routine on that walker = the baseline). Every attempted episode counts."""
import math
import multiprocessing as mp
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common15 as C15  # noqa: E402

GRIPS = ('low', 'normal')
_W = {}


def seeds(cfg, block, n, offset=0):
    b = cfg['eval']['seeds'][block] + offset
    return list(range(b, b + n))


def grip_mu(cfg, grip, seed):
    lo, hi = cfg['eval']['grips'][grip]
    return float(np.random.default_rng([int(seed), 151, GRIPS.index(grip)]).uniform(lo, hi))


def t_stop_for(cfg, seed, rng_range):
    return float(np.random.default_rng([int(seed), 152]).uniform(*rng_range))


def _env(parent_stem, mode, cfg_path):
    key = (parent_stem, mode, cfg_path)
    if key not in _W:
        import torch as th
        th.set_num_threads(1)
        from env_s15 import V15Env
        cfg = C15.load_config(cfg_path)
        env = V15Env(C15.cfg_d_for(cfg, parent_stem), mode=mode)
        C15.push_state(env)
        _W[key] = (env, cfg)
    return _W[key]


def _policy(z):
    _W.setdefault('pol', {})
    if z not in _W['pol']:
        from stable_baselines3 import PPO
        _W['pol'][z] = PPO.load(z, device='cpu')
    return _W['pol'][z]


def run(task):
    """task: name, zip, parent_stem, mode, placement, seed, grip, mu, stop (None | {'t_stop', 'hold'}), cfg (path), capture."""
    import mujoco
    env, cfg = _env(task['parent_stem'], task['mode'], task.get('cfg'))
    env.set_eval(task['placement'], cfg['robot']['mass_kg'], 'pi', task['mu'], trace=False)
    env.set_cmd(0.025)
    env.set_push(None)
    env.set_stop(task['stop'])
    pol = _policy(task['zip'])
    cap, orig = [], None
    e0 = env.env
    if task.get('capture'):
        orig = mujoco.mj_step

        def step_cap(m, d, *a):
            orig(m, d, *a)
            if m is e0.model and int(round(d.time / m.opt.timestep)) % 4 == 0:
                cap.append((float(d.time), d.qpos.copy()))
        mujoco.mj_step = step_cap
    try:
        obs, _ = env.reset(seed=int(task['seed']))
        e = env.env
        t_start = float(e.data.time)
        if task.get('capture'):
            cap.append((t_start, e.data.qpos.copy()))
            start_view = [{'yaw': float(e.yaw()), 'torso_xy': e.data.xpos[e.root][:2].tolist()}]
        ptr = []
        while True:
            a = pol.predict(obs[None], deterministic=True)[0][0]
            obs, _, term, trunc, info = env.step(a)
            t = float(e.episode.t)
            if not ptr or t - ptr[-1][0] >= 0.1 - 1e-9:
                g = e.gravity_robot()
                ptr.append((round(t, 2), round(math.degrees(math.atan2(g[0], -g[2])), 2), round(math.degrees(math.atan2(-g[1], -g[2])), 2)))
            if term or trunc:
                break
    finally:
        if orig is not None:
            mujoco.mj_step = orig
    v = info['v9']
    row = {k: task.get(k) for k in ('name', 'run', 'kind', 'placement', 'seed', 'mu', 'grip', 'set')}
    row['stop_spec'] = task['stop']
    row['protective_stop'] = v.get('stop') or ''
    row['travel_m'] = float(v.get('travel_m', float('nan')))
    row['abs_xt_mean_m'] = float(v.get('abs_xt_mean_m', float('nan')))
    row['head_absmean_deg'] = float(v.get('head_absmean_deg', float('nan')))
    sw = [s for s in v.get('swings', []) if s['t0'] >= 1.0 and s.get('gate') == 'forward step']
    for f, nm in enumerate(('L', 'R')):
        D = [s['h_toe'] for s in sw if int(s['foot']) == f]
        row[f'toe_med_completed_mm_{nm}'] = 1000 * float(np.median(D)) if D else 0.0
    row['pitch_trace'] = ptr
    if task['stop'] is None:
        row['completed'] = float(not row['protective_stop'])
        row['moving_completion'] = float(row['completed'] and row['travel_m'] >= 0.5 * 0.344)
    else:
        s = v['s15']
        res = s['result'] or {'success': False, 'checks': {}, 'stop': row['protective_stop'] or 'ended'}
        row.update({'success': float(bool(res['success'])), 'checks': res['checks'], 'swing_at_req': s['swing_at_req'], 'req_t': s['req_t'],
                    'settle_s': s['settle_s'], 'stop_dist_m': s['travel_req_to_standing_m'], 'travel_after_req_m': s['travel_req_to_end_m'],
                    'extra_steps': s['steps_after'], 'peak_pitch_deg': s['peak_pitch_deg'], 'peak_roll_deg': s['peak_roll_deg'], 'hold': s['hold'],
                    'fall': float(row['protective_stop'] in ('fell', 'broke')), 'protective': float(bool(row['protective_stop'])),
                    'standing_t': s['standing_t']})
    if task.get('capture'):
        row['capture'] = {'t': [c[0] - t_start for c in cap], 'qpos': [c[1].tolist() for c in cap]}
        row['trace9'] = start_view
        row['tds'] = v.get('tds', [])
    return row


def tasks(policies, cfg, block, n_stop, n_nostop, t_range, hold, cfg_path=None, offset=0, set_name=None):
    """policies: {name: {'zip', 'parent_stem', 'mode', 'run', 'kind'}}; identical episodes for all."""
    T = []
    for g in GRIPS:
        for s in seeds(cfg, block, n_stop, offset):
            spec = {'t_stop': t_stop_for(cfg, s, t_range), 'hold': float(hold)}
            for pl in cfg['robot']['placements']:
                for n, p in policies.items():
                    T.append({**p, 'name': n, 'placement': pl, 'seed': s, 'grip': g, 'mu': grip_mu(cfg, g, s), 'stop': spec, 'set': set_name or 'stop', 'cfg': cfg_path})
        for s in seeds(cfg, block, n_nostop, offset + 5000):
            for pl in cfg['robot']['placements']:
                for n, p in policies.items():
                    T.append({**p, 'name': n, 'placement': pl, 'seed': s, 'grip': g, 'mu': grip_mu(cfg, g, s), 'stop': None, 'set': 'nostop', 'cfg': cfg_path})
    return T


def pool(n=3):
    return mp.get_context('spawn').Pool(n)


def wilson(k, n):
    return C15.C14.wilson(k, n)


def summarize(rows, name):
    S = [r for r in rows if r['name'] == name and r['stop_spec'] is not None]
    N = [r for r in rows if r['name'] == name and r['stop_spec'] is None]
    out = {'n_stop': len(S), 'n_nostop': len(N)}
    k = int(sum(r['success'] for r in S))
    out['success'] = {'k': k, 'rate': k / len(S) if S else float('nan'), 'ci95': wilson(k, len(S))}
    for key in ('fall', 'protective'):
        c = int(sum(r[key] for r in S))
        out[key] = {'k': c, 'rate': c / len(S) if S else float('nan'), 'ci95': wilson(c, len(S))}
    out['protective_by_reason'] = {}
    for r in S:
        if r['protective_stop']:
            out['protective_by_reason'][r['protective_stop']] = out['protective_by_reason'].get(r['protective_stop'], 0) + 1
    out['failed_checks'] = {}
    for r in S:
        for c, ok in (r.get('checks') or {}).items():
            if not ok:
                out['failed_checks'][c] = out['failed_checks'].get(c, 0) + 1
    def med(key, R=S):                                                     # noqa: E306
        a = np.array([r[key] for r in R if r.get(key) is not None and np.isfinite(r[key])], float)
        return {'median': float(np.median(a)) if len(a) else float('nan'), 'p90': float(np.percentile(a, 90)) if len(a) else float('nan'), 'n': int(len(a))}
    for key in ('stop_dist_m', 'settle_s', 'extra_steps', 'peak_pitch_deg', 'peak_roll_deg'):
        out[key] = med(key)
    out['by_swing'] = {}
    for sw in ('left swing', 'right swing', 'double support', 'both unloaded'):
        R = [r for r in S if r['swing_at_req'] == sw]
        if R:
            kk = int(sum(r['success'] for r in R))
            out['by_swing'][sw] = {'n': len(R), 'success': kk / len(R), 'ci95': wilson(kk, len(R)), 'stop_dist_m': med('stop_dist_m', R)['median'],
                                   'settle_s': med('settle_s', R)['median'], 'extra_steps': med('extra_steps', R)['median'],
                                   'falls_or_protective': int(sum(r['protective'] for r in R))}
    c = int(sum(r['completed'] for r in N))
    mc = int(sum(r['moving_completion'] for r in N))
    out['nostop'] = {'completed': {'k': c, 'rate': c / len(N) if N else float('nan'), 'ci95': wilson(c, len(N))},
                     'moving_completion': {'k': mc, 'rate': mc / len(N) if N else float('nan')},
                     **{key: float(np.nanmean([r[key] for r in N])) if N else float('nan') for key in
                        ('travel_m', 'abs_xt_mean_m', 'head_absmean_deg', 'toe_med_completed_mm_L', 'toe_med_completed_mm_R')}}
    return out
