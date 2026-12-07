"""V14 evaluation (SIMULATION ONLY): identical episodes for every policy (seed, cover mass placement at 1.76 kg, grip -> mu, settled start,
Pi profile 15 s at 0.025 m/s; optional matched pitch kick at a fixed gait phase). Every attempted episode counts, early stops included.
Outcome classes per episode: 'fall' (fell / 3 BW break), 'balance_stop' (tilt / rotation protective stop), 'heading_stop' (heading protective
stop), 'completed' (15 s without a stop); a MOVING completion also needs travel >= 0.5 x the commanded distance."""
import math
import multiprocessing as mp
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common14 as C14  # noqa: E402
import eval12 as E12  # noqa: E402
import eval13 as E13  # noqa: E402

GRIPS = ('low', 'normal')
_W = {}


def seeds(cfg, block, n):
    b = cfg['eval']['seeds'][block]
    return list(range(b, b + n))


def grip_mu(cfg, grip, seed):
    lo, hi = cfg['eval']['grips'][grip]
    return float(np.random.default_rng([int(seed), 141, GRIPS.index(grip)]).uniform(lo, hi))


def _env(lane, seconds, cal_path):
    key = ('env', lane, float(seconds), cal_path)
    if key not in _W:
        import torch as th
        th.set_num_threads(1)
        from env_v14 import V14Env
        cfg = C14.load_config(Path(cal_path).parent / 'config_used.json' if cal_path and (Path(cal_path).parent / 'config_used.json').exists() else None)
        cal = C14.calib(cal_path) if cal_path else C14.calib()
        env = V14Env(C14.cfg_d_for(cfg, lane, cal, training=False, seconds=seconds, scorer_lane=None))
        C14.push_state(env)
        _W[key] = (env, cfg)
    return _W[key]


def _policy(z):
    _W.setdefault('pol', {})
    if z not in _W['pol']:
        from stable_baselines3 import PPO
        _W['pol'][z] = PPO.load(z, device='cpu')
    return _W['pol'][z]


def outcome(stop):
    if not stop:
        return 'completed'
    if stop in C14.FALL_STOPS:
        return 'fall'
    if stop in ('tilt', 'gyro'):
        return 'balance_stop'
    if stop == 'heading':
        return 'heading_stop'
    return 'other_stop'


def run(task):
    """task: name, zip, lane (whose parent config), seconds, placement, seed, grip, mu, push (None or list), cal (path), optional capture."""
    import mujoco
    E12.VE._W['cfg_path'] = str(C14.C13.C12.RUNS / C14.C13.load_config()['v12_run'] / 'config_used.json')
    env, cfg = _env(task['lane'], task['seconds'], task.get('cal'))
    env.set_eval(task['placement'], C14.eval_kg(cfg), 'pi', task['mu'], trace=bool(task.get('capture')))
    env.set_cmd(0.025)
    env.set_push(task.get('push'))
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
        att, xs, track = [], [], []
        while True:
            a = pol.predict(obs[None], deterministic=True)[0][0]
            obs, _, term, trunc, info = env.step(a)
            g = e.gravity_robot()
            att.append((float(e.episode.t), math.degrees(math.atan2(g[0], -g[2])) - env._m['p0'], math.degrees(math.atan2(-g[1], -g[2])) - env._m['r0']))
            if env._m.get('ret') is None:
                xs.append((float(e.episode.t), env.r9.x))
                track.append((round(float(e.episode.t), 2), round(float(env.r9.x), 4), round(float(env.r9.y), 4), round(math.degrees(float(e.heading_error())), 2)))
            if term or trunc:
                break
    finally:
        if orig is not None:
            mujoco.mj_step = orig
    v = dict(info['v9'])
    row = {k: task.get(k) for k in ('name', 'lane', 'placement', 'seed', 'mu', 'grip', 'seconds', 'set', 'cond')}
    row['cmd'] = 0.025
    row['parent'] = 'CL'
    cfg12 = E12.VE._W['cfg_path']
    row.update(E12.metrics(v, att, task['seconds'], cfg12))
    row.update(E13.metrics13(v, xs, dict(task, parent='CL', cmd=0.025), env))
    row.update(metrics14(v, xs, task, cfg))
    row['pitch_trace'] = v.get('pitch_trace', [])
    row['track'] = track[::5]
    if task.get('capture') or task.get('keep'):
        row['tds'], row['swings'] = v['tds'], v['swings']
    if task.get('capture'):
        row['trace9'] = env.trace9
        row['capture'] = {'t': [c[0] - t_start for c in cap], 'qpos': [c[1].tolist() for c in cap]}
    return row


def metrics14(v, xs, task, cfg):
    out = {}
    stop = v.get('stop') or ''
    out['stop'] = stop
    out['stop_t'] = float(v.get('stop_t', float('nan'))) if stop else float('nan')
    out['outcome'] = outcome(stop)
    out['fall'] = float(out['outcome'] == 'fall')
    out['balance_fail'] = float(stop in C14.BALANCE_STOPS)
    out['balance_stop'] = float(out['outcome'] == 'balance_stop')
    out['heading_stop'] = float(out['outcome'] == 'heading_stop')
    out['completed15'] = float(out['outcome'] == 'completed')
    plan = C14.planned_m(cfg, task['seconds'])
    out['planned_m'] = plan
    out['moving_completion'] = float(out['completed15'] and float(v['travel_m']) >= 0.5 * plan)
    out['travel_m'] = float(v['travel_m'])
    out['pitch_max_deg'] = float(v.get('pitch_max_deg', float('nan')))
    out['pitch_mean_deg'] = float(v.get('pitch_mean_deg', float('nan')))
    out['pitch_above_free_s'] = float(v.get('pitch_above_free_s', float('nan')))
    out['kicks'] = v.get('kicks', [])
    sw = [s for s in v['swings'] if s['t0'] >= 1.0]
    done = [s for s in sw if s.get('gate') == 'forward step']
    for f in range(2):
        nm = C14.FOOT[f]
        D = [s['h_toe'] for s in done if int(s['foot']) == f]
        out[f'toe_med_completed_mm_{nm}'] = 1000 * float(np.median(D)) if D else 0.0
    out['weak_toe_completed_mm'] = min(out['toe_med_completed_mm_L'], out['toe_med_completed_mm_R'])
    for f in range(2):
        nm = C14.FOOT[f]
        D = [s['h_toe'] for s in done if int(s['foot']) == f]
        out[f'n_done_{nm}'] = len(D)
        for mk in cfg['eval'].get('clear_marks_mm', [20, 25, 30, 35, 40]):
            out[f'n_hit{mk}_{nm}'] = int(sum(1 for h in D if h >= mk / 1000.0))
    out['xt_final_abs_m'] = abs(float(v.get('xt_final_m', float('nan'))))
    out['drag_share'] = float(np.nanmean([s['toe_after_peak_t'] is not None for s in sw])) if sw else float('nan')
    return out


def tasks(policies, grips, seed_list, seconds, cfg, placements=None, pushes=None, set_name='nominal', cal=None, **extra):
    """policies: {name: (zip, lane)}; pushes: None or {cond_name: spec}"""
    conds = pushes or {'none': None}
    return [{'name': n, 'zip': z, 'lane': ln, 'seconds': float(seconds), 'placement': pl, 'seed': s, 'grip': g, 'mu': grip_mu(cfg, g, s), 'push': spec,
             'set': set_name, 'cond': cn, 'cal': cal, **extra}
            for cn, spec in conds.items() for g in grips for s in seed_list for pl, _kg in (placements or C14.placements(cfg)) for n, (z, ln) in policies.items()]


def robust_conditions(cfg, cal, which='full'):
    P = cal['push']
    ph, tmin = cfg['eval']['robust_phases'], cfg['eval']['robust_t_min_s']
    out = {}
    mags = [('M1', P['M1'])] if which == 'monitor' else [('M1', P['M1']), ('M2', P['M2'])]
    for mn, m in mags:
        for p in ph:
            out[f'fwd_{mn}_ph{p:.2f}'] = [{'phase': p, 'mag': float(m), 't_min': tmin}]
    if which != 'monitor':
        for p in (0.0, 0.5):
            out[f'back_M1_ph{p:.2f}'] = [{'phase': p, 'mag': -float(P['M1']), 't_min': tmin}]
    return out


def evaluate(task_list, pool):
    return pool.map(run, task_list, chunksize=1)


def pool(n=4):
    return mp.get_context('spawn').Pool(n)


# ------------------------------------------------------------------ summaries
SUMKEYS = ['travel_m', 'v_avg', 'pitch_max_deg', 'pitch_mean_deg', 'pitch_above_free_s', 'toe_med_completed_mm_L', 'toe_med_completed_mm_R', 'weak_toe_completed_mm',
           'toe_med_mm_L', 'toe_med_mm_R', 'weak_toe40', 'abs_xt_mean_m', 'xt_final_abs_m', 'head_absmean_deg', 'slip_rate', 'slip_mmps', 'drag_share', 'impact_p90_bw',
           'gap_weak_mm', 'v_ss']


def counts(R):
    n = len(R)
    out = {'n': n}
    for k in ('fall', 'balance_fail', 'balance_stop', 'heading_stop', 'completed15', 'moving_completion'):
        c = int(sum(r[k] for r in R))
        out[k] = {'k': c, 'rate': c / n if n else float('nan'), 'ci95': C14.wilson(c, n)}
    out['stops_by_reason'] = {}
    for r in R:
        if r['stop']:
            out['stops_by_reason'][r['stop']] = out['stops_by_reason'].get(r['stop'], 0) + 1
    return out


def summarize(rows, name, set_name=None):
    R = [r for r in rows if r['name'] == name and (set_name is None or r['set'] == set_name)]
    out = counts(R)
    for k in SUMKEYS:
        a = np.array([r.get(k, np.nan) for r in R], float)
        a = a[np.isfinite(a)]
        out[k] = float(a.mean()) if len(a) else float('nan')
    out.update(hits(R))
    out['stop_list'] = [{'seed': r['seed'], 'placement': r['placement'], 'grip': r['grip'], 'cond': r['cond'], 'stop': r['stop'], 't': r['stop_t']} for r in R if r['stop']]
    return out


def paired_rate(rows, a, b, key, set_name=None, n_boot=4000):
    """child a vs parent b on the same episodes: rates, difference and relative reduction with bootstrap 95% CIs."""
    K = lambda r: (r['set'], r['cond'], r['placement'], r['seed'], r['grip'])   # noqa: E731
    A = {K(r): r[key] for r in rows if r['name'] == a and (set_name is None or r['set'] == set_name)}
    B = {K(r): r[key] for r in rows if r['name'] == b and (set_name is None or r['set'] == set_name)}
    ks = [k for k in A if k in B]
    x, y = np.array([A[k] for k in ks], float), np.array([B[k] for k in ks], float)
    n = len(ks)
    out = {'n': n, 'child_k': int(x.sum()), 'parent_k': int(y.sum()), 'child_rate': float(x.mean()) if n else float('nan'),
           'parent_rate': float(y.mean()) if n else float('nan')}
    if n == 0:
        return out
    rng = np.random.default_rng(14)
    idx = rng.integers(0, n, size=(n_boot, n))
    bx, by = x[idx].mean(1), y[idx].mean(1)
    out['diff_ci95'] = [float(np.percentile(bx - by, 2.5)), float(np.percentile(bx - by, 97.5))]
    if y.sum() == 0:
        out['relative_reduction'] = None
        out['verdict'] = f'parent had 0 {key} events in {n} episodes: a reduction cannot be measured on this set'
        return out
    ok = by > 0
    rr = 1 - bx[ok] / by[ok]
    out['relative_reduction'] = float(1 - x.mean() / y.mean())
    out['relative_reduction_ci95'] = [float(np.percentile(rr, 2.5)), float(np.percentile(rr, 97.5))]
    lo = out['relative_reduction_ci95'][0]
    if lo >= 0.5:
        out['verdict'] = 'halving ESTABLISHED (lower 95% bound of the relative reduction >= 50%)'
    elif out['relative_reduction'] >= 0.5:
        out['verdict'] = f"point estimate >= 50% but NOT established (lower bound {100 * lo:.0f}%; {int(y.sum())} parent events in {n} episodes)"
    else:
        out['verdict'] = f"no halving (point estimate {100 * out['relative_reduction']:.0f}%)"
    return out


def hits(R, crit=0.8, min_steps=30):
    """pooled per-foot hit rates on completed forward steps at every mark + the highest reliable mark (both feet >= crit)."""
    marks = sorted({int(k[5:].split('_')[0]) for r in R for k in r if k.startswith('n_hit')})
    out = {'hit_rate': {}, 'n_done': {}}
    for nm in ('L', 'R'):
        n = int(sum(r.get(f'n_done_{nm}', 0) for r in R))
        out['n_done'][nm] = n
        for mk in marks:
            k = int(sum(r.get(f'n_hit{mk}_{nm}', 0) for r in R))
            out['hit_rate'].setdefault(str(mk), {})[nm] = k / n if n else 0.0
    ok = [mk for mk in marks if all(out['hit_rate'][str(mk)][nm] >= crit for nm in ('L', 'R')) and min(out['n_done'].values()) >= min_steps]
    out['reliable_mm'] = max(ok) if ok else 0
    return out
