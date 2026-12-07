"""V13 evaluation (SIMULATION ONLY): identical episodes for every policy (seed, mass placement, grip -> mu, settled start, Pi profile at a
fixed command). Metrics = V12's (eval12.metrics: score12, clearance, alignment, slip, stops ...) + the V13 objective measurements."""
import math
import multiprocessing as mp
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common13 as C13  # noqa: E402
import eval12 as E12  # noqa: E402
from reward11 import width_cost, lean_cost  # noqa: E402

GRIPS = ('low', 'normal')
MARKS = (20, 25, 30, 35, 40)
_W = {}


def seeds(cfg, block, n):
    b = cfg['eval']['seeds'][block]
    return list(range(b, b + n))


def grip_mu(cfg, grip, seed):
    lo, hi = cfg['eval']['grips'][grip]
    return float(np.random.default_rng([int(seed), 111, GRIPS.index(grip)]).uniform(lo, hi))


def _env(parent, seconds, cal_key):
    key = ('env', parent, float(seconds))
    if key not in _W:
        import torch as th
        th.set_num_threads(1)
        from env_v13 import V13Env
        cfg = C13.load_config()
        env = V13Env(C13.cfg_d_for(cfg, parent, None, C13.calib(), seconds=seconds))
        C13.push_state(env)
        _W[key] = env
    return _W[key]


def _policy(z):
    _W.setdefault('pol', {})
    if z not in _W['pol']:
        from stable_baselines3 import PPO
        _W['pol'][z] = PPO.load(z, device='cpu')
    return _W['pol'][z]


def run(task):
    """task: name, zip, parent (calibration / evaluation scorer), seconds, placement, seed, grip, mu, cmd, optional capture."""
    import mujoco
    E12.VE._W['cfg_path'] = str(C13.C12.RUNS / C13.load_config()['v12_run'] / 'config_used.json')
    env = _env(task['parent'], task['seconds'], None)
    env.set_eval(task['placement'], C13.EVAL_KG, 'pi', task['mu'], trace=bool(task.get('capture')))
    env.set_cmd(task['cmd'])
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
        att, xs = [], []
        while True:
            a = pol.predict(obs[None], deterministic=True)[0][0]
            obs, _, term, trunc, info = env.step(a)
            g = e.gravity_robot()
            att.append((float(e.episode.t), math.degrees(math.atan2(g[0], -g[2])) - env._m['p0'], math.degrees(math.atan2(-g[1], -g[2])) - env._m['r0']))
            if env._m.get('ret') is None:
                xs.append((float(e.episode.t), env.r9.x))
            if term or trunc:
                break
    finally:
        if orig is not None:
            mujoco.mj_step = orig
    v = dict(info['v9'])
    row = {k: task[k] for k in ('name', 'parent', 'placement', 'seed', 'mu', 'grip', 'seconds', 'cmd')}
    cfg12 = E12.VE._W['cfg_path']
    row.update(E12.metrics(v, att, task['seconds'], cfg12))
    row.update(metrics13(v, xs, task, env))
    if task.get('capture') or task.get('keep'):
        row['tds'], row['swings'] = v['tds'], v['swings']
    if task.get('capture'):
        row['trace9'] = env.trace9
        row['capture'] = {'t': [c[0] - t_start for c in cap], 'qpos': [c[1].tolist() for c in cap]}
    return row


def metrics13(v, xs, task, env):
    cfg = C13.load_config()
    cal = C13.calib()
    out = {}
    sw = [s for s in v['swings'] if s['t0'] >= 1.0]
    done = [s for s in sw if s.get('gate') == 'forward step']
    for f in range(2):
        nm = C13.FOOT[f]
        S = [s for s in sw if int(s['foot']) == f]
        D = [s for s in done if int(s['foot']) == f]
        out[f'toe_med_mm_{nm}'] = 1000 * float(np.median([s['h_toe'] for s in S])) if S else 0.0
        out[f'toe_max_mm_{nm}'] = 1000 * float(max([s['h_toe'] for s in S])) if S else 0.0
        out[f'foot_med_mm_{nm}'] = 1000 * float(np.median([s['h_foot'] for s in S])) if S else 0.0
        out[f'completed_{nm}'] = len(D)
        out[f'n40_{nm}'] = sum(1 for s in D if s['h_toe'] >= 0.040)
        for m in MARKS:
            out[f'toe{m}_{nm}'] = float(np.mean([s['h_toe'] >= m / 1000 for s in D])) if D else 0.0
        out[f'drag_after_peak_{nm}'] = float(np.mean([s['toe_after_peak_t'] is not None for s in S])) if S else float('nan')
    out['weak_toe_med_mm'] = min(out['toe_med_mm_L'], out['toe_med_mm_R'])
    out['weak_toe40'] = min(out['toe40_L'], out['toe40_R'])
    out['repeat40'] = float(out['n40_L'] >= 3 and out['n40_R'] >= 3)
    out['completed'] = float(not v.get('stop'))
    # speed: steady state = linear fit of torso progress from 5 s to the end of the walk (or the stop)
    X = np.array(xs) if xs else np.zeros((0, 2))
    ss = X[X[:, 0] >= 5.0] if len(X) else X
    out['v_ss'] = float(np.polyfit(ss[:, 0], ss[:, 1], 1)[0]) if len(ss) > 25 else float('nan')
    t_end = float(X[-1, 0]) if len(X) else task['seconds']
    out['v_avg'] = float(v['travel_m']) / max(t_end, 1e-6)
    c = task['cmd']
    if cal:
        vt = C13.v_target(cal, task['parent'], c)
        out['v_target'] = vt
        out['track_err'] = abs(out['v_ss'] - vt) if np.isfinite(out['v_ss']) else vt
    out['track_err_cmd'] = abs(out['v_ss'] - c) if np.isfinite(out['v_ss']) else c
    # steps
    tds = [t for t in v['tds'] if t['alt'] and t['max_load'] >= 0.5]
    for f in range(2):
        G = [t['gap'] for t in tds if int(t['foot']) == f and t.get('clean_step')]
        out[f'gap_med_mm_{C13.FOOT[f]}'] = 1000 * float(np.median(G)) if G else 0.0
    gl, gr = out['gap_med_mm_L'], out['gap_med_mm_R']
    out['gap_weak_mm'] = min(gl, gr)
    out['gap_asym'] = abs(gl - gr) / max(0.5 * (gl + gr), 1e-6) if gl + gr > 0 else 1.0
    out['impact_p90_bw'] = float(np.percentile([t['max_load'] for t in tds], 90)) if tds else float('nan')
    # straightness
    out['abs_xt_mean_m'] = float(v.get('abs_xt_mean_m', float('nan')))
    out['head_absmean_deg'] = float(v.get('head_absmean_deg', float('nan')))
    # alignment under the WIDTH objective's bands (reference band from AL 14000k)
    if cal:
        blk = C13.block(cfg, task['parent'], 'width', cal)['v11']['width']
        W0 = float(v['W0_m'])
        LB = [t for t in tds]
        wc = [width_cost(t['width'], W0, blk) for t in LB]
        lc = [lean_cost(t.get('lean_dev_deg', 0.0), blk['lean']) for t in LB]
        cm = blk['cm']
        a = float(v.get('cm_lean_absmean_deg', float('nan')))
        out['width_q13'] = 1.0 - (float(np.mean(wc)) if wc else 1.0)
        out['lean_q13'] = 1.0 - (float(np.mean(lc)) if lc else 1.0)
        out['cm_q13'] = 1.0 - (min(1.0, (max(0.0, a - cm['free_deg']) / (cm['full_deg'] - cm['free_deg'])) ** 2) if np.isfinite(a) else 1.0)
        out['align13'] = (out['width_q13'] + out['lean_q13'] + out['cm_q13']) / 3.0
    out['lean_absdev_deg'] = 0.5 * (v_get(v, 'lean', 0) + v_get(v, 'lean', 1))
    out['slip_mmps'] = float(v.get('slide9_mm', 0.0)) / max(t_end, 1e-6)
    return out


def v_get(v, k, f):
    tds = [t for t in v['tds'] if t['alt'] and t['max_load'] >= 0.5 and int(t['foot']) == f and 'lean_dev_deg' in t]
    return float(np.mean([abs(t['lean_dev_deg']) for t in tds])) if tds else float('nan')


# ------------------------------------------------------------------ objective scores
def obj_score(objective, S, P, travel_parent=None):
    """S = summary of the candidate (one grip or pooled), P = the parent's summary on the same episodes. Higher = better."""
    st = S['stopped']
    if objective == 'width':
        return S['align13'] - 0.5 * st
    if objective == 'straight':
        return 0.4 * (1 - min(1, S['abs_xt_mean_m'] / 0.10)) + 0.3 * (1 - min(1, S['head_absmean_deg'] / 10)) + 0.3 * min(1, S['travel_m'] / max(P['travel_m'], 1e-6)) - 0.5 * st
    if objective == 'speed':
        return S['speed_q'] - 0.5 * st
    if objective == 'clearance':
        return 0.5 * S['weak_toe40'] + 0.5 * min(1, S['weak_toe_med_mm'] / 40) - 0.5 * st
    if objective == 'step_length':
        g0 = 1000 * C13.calib()['parents'][S['parent']]['gap_median_m']
        return max(0.0, min(1.0, (S['gap_weak_mm'] - g0) / (0.5 * g0))) * (1 - min(1, S['gap_asym'])) - 0.5 * st
    raise ValueError(objective)


def summarize(rows, name, cmd=None):
    R = [r for r in rows if r['name'] == name and (cmd is None or abs(r['cmd'] - cmd) < 1e-9)]
    out = {'n': len(R), 'parent': R[0]['parent'] if R else None}
    keys = sorted({k for r in R for k, x in r.items() if isinstance(x, (int, float)) and not isinstance(x, bool)})
    for k in keys:
        a = np.array([r.get(k, np.nan) for r in R], float)
        a = a[np.isfinite(a)]
        out[k] = float(a.mean()) if len(a) else float('nan')
    out['stops'] = {s: sum(1 for r in R if r.get('stop') == s) for s in sorted({r.get('stop') for r in R if r.get('stop')})}
    out['stop_list'] = [{'seed': r['seed'], 'placement': r['placement'], 'grip': r['grip'], 'cmd': r['cmd'], 'stop': r['stop'], 't': r.get('stop_t')} for r in R if r.get('stop')]
    return out


def speed_q(rows, name, cmds):
    """mean over commands of min(1, v_ss / v*(c)) (stopped walks contribute their v_ss before the stop, nan -> 0)."""
    qs = []
    for c in cmds:
        R = [r for r in rows if r['name'] == name and abs(r['cmd'] - c) < 1e-9]
        if R:
            qs.append(float(np.mean([min(1.0, (r['v_ss'] if np.isfinite(r['v_ss']) else 0.0) / r['v_target']) for r in R])))
    return float(np.mean(qs)) if qs else float('nan')


def paired(rows, a, b, key, cmd=None):
    A = {(r['placement'], r['seed'], r['grip'], r['cmd']): r.get(key) for r in rows if r['name'] == a and (cmd is None or abs(r['cmd'] - cmd) < 1e-9)}
    B = {(r['placement'], r['seed'], r['grip'], r['cmd']): r.get(key) for r in rows if r['name'] == b and (cmd is None or abs(r['cmd'] - cmd) < 1e-9)}
    d = np.array([A[k] - B[k] for k in A if k in B and A[k] is not None and B[k] is not None and np.isfinite(A[k]) and np.isfinite(B[k])], float)
    if len(d) < 2:
        return {'mean': float('nan'), 'ci': [float('nan'), float('nan')], 'n': len(d)}
    rng = np.random.default_rng(0)
    bs = rng.choice(d, size=(2000, len(d)), replace=True).mean(axis=1)
    return {'mean': float(d.mean()), 'ci': [float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))], 'n': int(len(d))}


def tasks(policies, grips, seed_list, seconds, cmds, cfg, placements=None, **extra):
    """policies: {name: (zip, parent)}"""
    return [{'name': n, 'zip': z, 'parent': p, 'seconds': float(seconds), 'placement': pl, 'seed': s, 'grip': g, 'mu': grip_mu(cfg, g, s), 'cmd': float(c), **extra}
            for g in grips for c in cmds for s in seed_list for pl, _kg in (placements or C13.EVAL_PLACEMENTS) for n, (z, p) in policies.items()]


def evaluate(policies, grips, seed_list, pool, seconds, cmds, cfg, **extra):
    return pool.map(run, tasks(policies, grips, seed_list, seconds, cmds, cfg, **extra), chunksize=1)


def pool(n=4):
    return mp.get_context('spawn').Pool(n)
