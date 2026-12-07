#!/usr/bin/env python3
"""V22 matched evaluation (SIMULATION ONLY, Mac): every condition runs the SAME starts (seed x surface x cover placement), 1.76 kg, 50 Hz,
Pi-matched servo / bus / IMU model, 15 s, with every Pi protection active as a stop (env_v22) and the measured ankle window. Every attempt counts.
Condition = (label, policy zip, stepping pattern, command m/s)."""
import json
import math
import time
from pathlib import Path

import numpy as np

import common22 as C

_ENV, _POL = {}, {}


def env():
    if 'e' not in _ENV:
        import torch as th
        th.set_num_threads(1)
        import train21
        from env_v22 import V22Env
        e = V22Env(train21.cfg_d(), pattern='R0', mode='eval', cmd=0.025)
        e.rank = 0
        _ENV['e'] = e
    return _ENV['e']


def pol(z):
    if z not in _POL:
        from stable_baselines3 import PPO
        _POL[z] = PPO.load(z, device='cpu')
    return _POL[z]


def grip_mu(surface, seed):
    lo, hi = C.SURFACES[surface]
    return float(np.random.default_rng([int(seed), 111, list(C.SURFACES).index(surface)]).uniform(lo, hi))


def run(task):
    E = env()
    P = pol(task['zip'])
    E.set_pattern(task['pattern'])
    E.set_eval_cmd(task['cmd'])
    E.set_eval(task['placement'], C.KG, 'pi', grip_mu(task['surface'], task['seed']), trace=False)
    o, _ = E.reset(seed=int(task['seed']))
    cap = [] if task.get('capture') else None
    if cap is not None:
        cap0 = {'yaw0': float(E.env.yaw()), 'xy0': E.env.data.qpos[0:2].tolist()}
    info = {}
    for _ in range(int(round(C.SECONDS / 0.02)) + 5):
        a = P.predict(o[None], deterministic=True)[0][0]
        o, r, term, trunc, info = E.step(a)
        if cap is not None:
            cap.append(E.env.data.qpos.copy())
        if term or trunc:
            break
    out = {k: task[k] for k in ('label', 'pattern', 'cmd', 'seed', 'surface', 'placement', 'set')}
    out.update(info.get('v22') or {'completed': False, 'stop': 'no summary'})
    if cap is not None:
        out['_capture'] = {'qpos': cap, **cap0}
    return out


def tasks(conds, block, n_seeds, offset=0):
    T = []
    for label, z, pattern, cmd in conds:
        for surface in C.SURFACES:
            for pl in C.PLACEMENTS:
                for i in range(n_seeds):
                    T.append({'label': label, 'zip': str(z), 'pattern': pattern, 'cmd': float(cmd), 'seed': C.SEEDS[block] + offset + i, 'surface': surface,
                              'placement': pl, 'set': block})
    return T


def pool_run(T, workers, progress=None):
    import multiprocessing as mp
    rows = []
    with mp.get_context('spawn').Pool(workers, maxtasksperchild=60) as p:
        for i, r in enumerate(p.imap_unordered(run, T, chunksize=2)):
            rows.append(r)
            if progress and ((i + 1) % 40 == 0 or i + 1 == len(T)):
                progress(i + 1, len(T))
    return rows


def _med(a):
    a = [x for x in a if x is not None]
    return float(np.median(a)) if a else None


def _p(a, q):
    a = [x for x in a if x is not None]
    return float(np.percentile(a, q)) if a else None


def summarize(rows):
    from collections import Counter
    out = {}
    for key in sorted({(r['label'], r['cmd']) for r in rows}, key=lambda k: (k[1], k[0])):
        R = [r for r in rows if (r['label'], r['cmd']) == key]
        n, k = len(R), sum(1 for r in R if r['completed'])
        surf = {}
        for s in C.SURFACES:
            X = [r for r in R if r['surface'] == s]
            ks = sum(1 for r in X if r['completed'])
            surf[s] = {'completed': ks, 'n': len(X), 'rate': ks / max(len(X), 1), 'ci95': C.wilson(ks, len(X))}
        worse = min(surf, key=lambda s: surf[s]['rate'])
        done = [r for r in R if r['completed']]
        fail = [r for r in R if not r['completed']]
        stepped = [r for r in R if (r.get('n_steps') or 0) >= 4]
        g = lambda f, side: _med([r[f][side] for r in stepped if r.get(f)])     # noqa: E731
        gait = {'toe_apex_mm': {s: g('toe_apex_mm', s) for s in ('phys_left', 'phys_right')},
                'ankle_lift_mm': {s: g('ankle_lift_mm', s) for s in ('phys_left', 'phys_right')},
                'step_mm': {s: g('step_mm', s) for s in ('phys_left', 'phys_right')}, 'n_attempts_with_4_steps': len(stepped)}
        lift_mean = np.mean([v for v in gait['ankle_lift_mm'].values() if v is not None]) if any(v is not None for v in gait['ankle_lift_mm'].values()) else None
        step_mean = np.mean([v for v in gait['step_mm'].values() if v is not None]) if any(v is not None for v in gait['step_mm'].values()) else None
        MR = C.MIN_RETAINED
        retained = {'toe_apex': all((gait['toe_apex_mm'][s] or 0) >= MR['toe_apex_mm'][s] for s in ('phys_left', 'phys_right')),
                    'step': (step_mean or 0) >= MR['step_mm'], 'ankle_lift': (lift_mean or 0) >= MR['ankle_lift_mm']}
        ank = {}
        A = [r['ankle'] for r in R if r.get('ankle')]
        for s in ('phys_left', 'phys_right'):
            X = [a[s] for a in A if s in a]
            if X:
                ank[s] = {'interval_deg': X[0]['interval_deg'],
                          'commanded_min_max_deg': [min(x['commanded_min_max_deg'][0] for x in X), max(x['commanded_min_max_deg'][1] for x in X)],
                          'achieved_min_max_deg': [min(x['achieved_min_max_deg'][0] for x in X), max(x['achieved_min_max_deg'][1] for x in X)],
                          'unconstrained_min_max_deg': [min(x['unconstrained_min_max_deg'][0] for x in X), max(x['unconstrained_min_max_deg'][1] for x in X)],
                          'attempts_achieved_beyond': sum(1 for x in X if x['achieved_ticks_beyond']['lower'] + x['achieved_ticks_beyond']['upper'] > 0),
                          'unconstrained_tick_share_beyond': sum(x['unconstrained_ticks_beyond']['lower'] + x['unconstrained_ticks_beyond']['upper'] for x in X)
                          / max(sum(x['unconstrained_ticks_beyond']['ticks'] for x in X), 1)}
        out[f'{key[0]}|{key[1]}'] = {
            'label': key[0], 'cmd_mps': key[1], 'pattern': R[0]['pattern'], 'n': n, 'completed': k, 'ci95': C.wilson(k, n), 'by_surface': surf, 'worse_surface': worse,
            'worse_surface_rate': surf[worse]['rate'],
            'stops': dict(Counter(r['stop'] for r in fail)), 'stop_phase': dict(Counter(r['stop_phase'] for r in fail)), 'stop_t_med': _med([r['stop_t'] for r in fail]),
            'completed_runs': {'n': len(done), 'speed_after_ramp_mps_med': _med([r['speed_after_ramp_mps'] for r in done]), 'dist_m_med': _med([r['dist_m'] for r in done]),
                               'lat_cm_per_m_med': _med([r['lat_cm_per_m'] for r in done]), 'lat_cm_per_m_p90': _p([r['lat_cm_per_m'] for r in done], 90),
                               'head_end_abs_deg_med': _med([abs(r['head_end_deg']) for r in done]),
                               'head_max_abs_deg_med': _med([max(r['first3']['head_abs_max_deg'], r['sustained']['head_abs_max_deg']) for r in done])},
            'failed_runs': {'n': len(fail), 'dist_m_med': _med([r['dist_m'] for r in fail]), 'lat_abs_cm_med': _med([100 * abs(r['lat_end_m']) for r in fail]),
                            'seconds_med': _med([r['seconds'] for r in fail])},
            'launch_0_3s': {'tilt_max_med': _med([r['first3']['tilt_max'] for r in R]), 'tilt_max_p95': _p([r['first3']['tilt_max'] for r in R], 95),
                            'pitch_max_med': _med([r['first3']['pitch_max'] for r in R]), 'roll_abs_max_med': _med([r['first3']['roll_abs_max'] for r in R]),
                            'rate_fwd_max_med': _med([r['first3']['rate_fwd_max'] for r in R]), 'dist_3s_mm_med': _med([1000 * r['first3']['dist_m'] for r in R if r['first3']['dist_m'] is not None]),
                            't_first_step_med': _med([r['t_first_step'] for r in R]), 'stops': sum(1 for r in fail if r['stop_phase'] == 'launch 0-3 s')},
            'sustained': {'tilt_max_med': _med([r['sustained']['tilt_max'] for r in R if r['seconds'] > 3.0]),
                          'lat_abs_max_cm_med': _med([100 * r['sustained']['lat_abs_max_m'] for r in R if r['seconds'] > 3.0]),
                          'stops': sum(1 for r in fail if r['stop_phase'] == 'sustained > 3 s')},
            'gait': gait, 'gait_ankle_lift_mean_mm': lift_mean, 'gait_step_mean_mm': step_mean, 'retained_vs_min': retained, 'retains_gait': all(retained.values()),
            'joint_step': {'attempts_with_step_over_0p12': sum(1 for r in R if r['jumps_over_0p12']), 'max_step_deg_med': _med([r['jump_max_deg'] for r in R]),
                           'max_step_deg_max': max((r['jump_max_deg'] for r in R), default=None)},
            'clipping': {'attempts_with_limit_clip': sum(1 for r in R if r['limit_clip_ticks']), 'limit_clip_ticks_total': sum(r['limit_clip_ticks'] for r in R),
                         'ankle_window_clamp_ticks': {s: sum(r['ankle_window_clamp_ticks'][s] for r in R) for s in ('phys_left', 'phys_right')}},
            'impacts': {'attempts_over_3bw': sum(1 for r in R if r['impacts_over_3bw_ticks']), 'impact_max_bw_med': _med([r['impact_max_bw'] for r in R])},
            'ankle': ank}
    return out


def evaluate(conds, block, n_seeds, workers, tag, progress=None, keep_rows=True):
    t0 = time.time()
    T = tasks(conds, block, n_seeds)
    rows = pool_run(T, workers, progress)
    S = summarize(rows)
    C.RESULTS.mkdir(parents=True, exist_ok=True)
    if keep_rows:
        for r in rows:
            r.pop('_capture', None)
        (C.RESULTS / f'{tag}_rows.json').write_text(C.dumps(rows))
    (C.RESULTS / f'{tag}_summary.json').write_text(C.dumps({'summary': S, 'conditions': [list(map(str, c)) for c in conds], 'block': block, 'seeds': n_seeds,
                                                            'starts_per_condition': n_seeds * len(C.SURFACES) * len(C.PLACEMENTS), 'n_tasks': len(T),
                                                            'wall_min': round((time.time() - t0) / 60, 1), 'pi_protections': C.PI, 'min_retained': C.MIN_RETAINED,
                                                            'built': time.strftime('%Y-%m-%d %H:%M:%S')}))
    return S


def line(S):
    L = []
    for k, d in S.items():
        g = d['gait']
        f = lambda x, n=0: '-' if x is None else f'{x:.{n}f}'   # noqa: E731
        L.append(f"{k:24s} {d['completed']:3d}/{d['n']} worse {d['worse_surface']} {d['worse_surface_rate']:.2f} | stops {d['stops']} {d['stop_phase']} | "
                 f"spd {f(d['completed_runs']['speed_after_ramp_mps_med'], 3)} lat {f(d['completed_runs']['lat_cm_per_m_med'], 1)} cm/m head {f(d['completed_runs']['head_end_abs_deg_med'], 1)} | "
                 f"toe L/R {f(g['toe_apex_mm']['phys_left'])}/{f(g['toe_apex_mm']['phys_right'])} step L/R {f(g['step_mm']['phys_left'])}/{f(g['step_mm']['phys_right'])} "
                 f"lift {f(d['gait_ankle_lift_mean_mm'], 1)} retains {d['retains_gait']} | jump>0.12 {d['joint_step']['attempts_with_step_over_0p12']} max {f(d['joint_step']['max_step_deg_max'], 1)} deg")
    return '\n'.join(L)
