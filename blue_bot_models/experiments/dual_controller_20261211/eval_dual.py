#!/usr/bin/env python3
"""Dual-controller study, PHASE 3/4 runner (SIMULATION ONLY; no training, no Pi). One task = one paired walk:
    model zip + family (v13 harness eval22 / v19 harness seq4) + bus config (legacy | A | B | C | D) + surface (parquet | rug | high)
    + robot (nominal | weakR = right hip roll servo x0.45, the sim twin of the real robot) + command m/s + walk seconds + push + mass.
Identical seed = identical start, terrain friction draw, per-episode robot randomization and servo dead time in every configuration.
Metrics per walk (simulation truth unless named 'bus'): completed, stop / class / time, distance, steady speed, lateral mean / max / end,
final heading, est. pitch (sim + 3.2 deg, the Pi offset) RMS / max / time above 13, roll RMS / max, foot lift / slip / step length per
foot, step symmetry, joint tracking error (dynamic part), bus statistics (effective feedback Hz, feedback age, write wait), stale-servo
fault (Pi 120 ms rule), startup stop (< 2 s), push recovery.
Results are appended to results/<plan>.jsonl (resumable: finished keys are skipped).
    eval_dual.py PLAN            (plans in PLANS below)"""
import hashlib
import json
import math
import multiprocessing as mp
import os
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
EXP = HERE.parent
OUT = HERE / 'results'
OFFSET = 3.2
RUNS = 'v13_line_20261209/runs/'
MODELS = {   # name: (family, zip relative to experiments/)   -- verified paths (see PHASE1_FINDINGS.md)
    'v13_cl_str_4000k': ('v13', 'walk_v13_2/parent/checkpoint_4000k.zip'),
    'v13.2_strait_improved_7000k': ('v13', 'walk_v13_2/runs/v132_strait_improved/best/v13_2_strait_improved_7000k.zip'),
    'v13_3_robust_c3_4000k': ('v13', 'campaign_20261209/runs/v13_3_robust/checkpoints/c3_4000k.zip'),
    'v19_sess_w6000k (C_L125 6000k)': ('v19', 'night_v19/runs/w19_20261206/C_L125/checkpoints/checkpoint_6000k.zip'),
    'v40_38800k': ('v13', RUNS + 'v40/checkpoints/ln_38800k.zip'),
    'v41.2_40800k': ('v13', RUNS + 'v41.2/checkpoints/ln_40800k.zip'),
    'v41.4_60800k': ('v13', RUNS + 'v41.4/checkpoints/ln_60800k.zip'),
}
MASS = {   # second controller board: mass / position are NOT known -> assumptions (sensitivity); merged with the existing 79 g block
    'base': (0.079, (0.0117, -0.0001, 0.3592)),
    'ctrl25_center': (0.104, (0.0117, -0.0001, 0.3592)),                        # +25 g at the existing electronics location
    'ctrl50_back_side': (0.129, ((0.079 * 0.0117 + 0.050 * -0.03) / 0.129, (0.079 * -0.0001 + 0.050 * -0.03) / 0.129,
                                 (0.079 * 0.3592 + 0.050 * 0.3592) / 0.129)),    # +50 g, 3 cm back and 3 cm to the right
}


def surf_spec(name):
    import surf as S
    if name == 'parquet':
        return S.PARQUET
    sp = json.loads((S.RES / 'surface_ranges.json').read_text())['eval_surfaces'][name]
    return dict(sp, name=name)


def key(t):
    return '|'.join(str(t.get(k)) for k in ('model', 'bus', 'surface', 'robot', 'cmd', 'walk_s', 'push', 'mass', 'seed'))


def _setup(task):
    for p in (EXP / 'overnight_20261208', EXP / 'surface_20261209', EXP / 'v13_line_20261209', HERE):
        if str(p) not in sys.path:
            sys.path.insert(0, str(p))
    import torch as th
    th.set_num_threads(1)
    import evalc as E
    import dual_env as DE
    if not getattr(E, '_dual_mass', None):
        kg, pos = MASS[task.get('mass', 'base')]
        E.CONV['kg'], E.CONV['pos_robot_m'] = kg, pos            # before the first set_mass (install) in this process
        E._dual_mass = task.get('mass', 'base')
    elif E._dual_mass != task.get('mass', 'base'):
        raise RuntimeError('one mass variant per worker pool')
    DE.install(E._env13().env if task['family'] == 'v13' else E._env19().env)
    cfg, _, var = task['bus'].partition('+')                  # 'C+v55' = config C with a 55 ms speed window (diagnostic)
    DE.STATE['cfg'] = None if cfg == 'legacy' else cfg
    DE.STATE['vel_win'] = float(var[1:]) / 1000 if var.startswith('v') else None
    return E, DE


def _metrics(E, DE, env, M, task, stop, t, track, push_ok):
    s = M.summary(t)
    T = M.T
    tt, x, y = np.asarray(T['t']), np.asarray(T['x']), np.asarray(T['y'])
    pa = np.asarray(T['pitch']) + OFFSET
    ro = np.asarray(T['roll'])
    reach = task['cmd'] / 0.01
    sel = tt >= max(reach + 2.0, 6.0)
    v_ss = float(np.polyfit(tt[sel], x[sel], 1)[0]) if sel.sum() > 50 else None
    fo = s.get('foot') or {}
    L, R = fo.get('phys_left') or {}, fo.get('phys_right') or {}
    stepL, stepR = L.get('step_mm'), R.get('step_mm')
    tr = np.asarray(track) if track else None
    trk = float(np.sqrt(np.mean(np.var(tr, axis=0)))) if tr is not None and len(tr) > 10 else None
    bs = DE.bus_stats(env)
    return {**{k: task[k] for k in ('model', 'family', 'bus', 'surface', 'robot', 'cmd', 'walk_s', 'push', 'mass', 'seed')},
            'completed': stop is None, 'stop': stop, 'stop_class': E._classify(stop) if stop else None, 'stop_t': None if stop is None else t,
            'startup_stop': bool(stop) and t < 2.0, 'dist_m': float(x[-1]) if len(x) else 0.0, 'v_mean': float(x[-1]) / max(t, 1e-6) if len(x) else 0.0,
            'v_ss': v_ss, 'lat_mean_abs_cm': 100 * float(np.mean(np.abs(y))) if len(y) else None, 'lat_max_cm': 100 * float(np.max(np.abs(y))) if len(y) else None,
            'lat_end_cm': 100 * float(y[-1]) if len(y) else None, 'head_end_deg': s.get('head_end_deg'),
            'pitch_rms': float(np.sqrt(np.mean(pa ** 2))) if len(pa) else None, 'pitch_max': float(pa.max()) if len(pa) else None,
            'above13_s': 0.02 * int((pa > 13.0).sum()), 'roll_rms': float(np.sqrt(np.mean(ro ** 2))) if len(ro) else None,
            'roll_max': float(np.abs(ro).max()) if len(ro) else None, 'lift_mm': [L.get('lift_mm'), R.get('lift_mm')],
            'slip_mmps': [L.get('slip_mmps'), R.get('slip_mmps')], 'step_mm': [stepL, stepR],
            'step_asym': abs(stepL - stepR) / max(0.5 * (stepL + stepR), 1e-6) if stepL and stepR else None,
            'stance_share': [L.get('stance_share'), R.get('stance_share')], 'track_rms_deg': trk, 'busstats': bs,
            'stale_fault': getattr(env, 'stale_fault', None), 'push_recovered': push_ok}


def _push(env, M, task, t, done):
    p = task.get('push')
    if p and not done and t >= p['t']:
        sign = 1.0 if task['seed'] % 2 == 0 else -1.0
        env.data.qvel[0:2] += sign * float(p['mps']) * M.lat
        return True
    return done


def walk(task):
    E, DE = _setup(task)
    import surf as S
    sp = surf_spec(task['surface'])
    E.mu_for = lambda surface, seed, scale=1.0: scale * S.draw_mu(sp, seed)
    kg = E.set_mass('1.839')
    zipf = str(EXP / MODELS[task['model']][1])
    steps = int(round(task['walk_s'] / 0.02))
    track, pushed, push_t = [], False, None
    if task['family'] == 'v13':
        Env = E._env13()
        P = E._E['eval22'].pol(zipf)
        Env.set_pattern('V13')
        Env.set_eval_cmd(float(task['cmd']))
        Env.epi['pi']['accel'] = 0.01
        Env.epi['pi']['walk_ticks'] = steps + 50
        S.apply_surface(Env.env, sp)
        Env.set_eval('v7_cad', kg, 'pi', E.mu_for(task['surface'], task['seed']), trace=False)
        o, _ = Env.reset(seed=int(task['seed']))
        env = Env.env
        if task['robot'] == 'weakR':
            env.servo.kp[4] = env.servo.kp[4] * 0.45
        M = E.Meter(env)
        stop, t = None, 0.0
        for k in range(steps):
            a = P.predict(o[None], deterministic=True)[0][0]
            o, r, term, trunc, info = Env.step(a)
            t = (k + 1) * 0.02
            M.tick(t)
            track.append(np.degrees(env.data.qpos[env.qpos_idx] - env.servo.joint_offset - env.episode.target_buf[-1]))
            was = pushed
            pushed = _push(env, M, task, t, pushed)
            if pushed and not was:
                push_t = t
            if M.rule_fault is not None:
                stop = 'tilt (Pi rule)'
                break
            if getattr(env, 'stale_fault', None):
                stop = 'stale servo (Pi 120 ms)'
                break
            if term or trunc:
                stop = Env.m.get('stop') or ((info.get('v22') or {}).get('stop')) or 'ended'
                break
    else:
        env4 = E._env19()
        seq4 = E._E['seq4']
        seq4.POLS['WCHILD'] = zipf
        seq = [{'kind': 'walkstop', 'v': float(task['cmd']), 't_stop': float(task['walk_s']), 'hold': 1.0, 'walk_drv': 'WCHILD', 'stop_drv': 'S17'}]
        S.apply_surface(env4.env, sp)
        env4.set_eval('v7_cad', kg, 'pi', E.mu_for(task['surface'], task['seed']), trace=False)
        env4.set_cmd(float(task['cmd']))
        env4.set_push(None)
        env4.set_sequence(seq)
        o, _ = env4.reset(seed=int(task['seed']))
        env4.env.g['stop_tilt_deg'] = 15.5
        env = env4.env
        if task['robot'] == 'weakR':
            env.servo.kp[4] = env.servo.kp[4] * 0.45
        M = E.Meter(env)
        stop, t = None, 0.0
        while True:
            d = env4.driver()
            kind = 'walker' if d in ('W', 'W_STR', 'WCHILD') else ('stop' if d == 'S17' else 'turn')
            if kind != 'walker':
                break                                             # walk completed: the stop driver takes over at t_stop
            a = seq4.pol(d).predict(env4.view(o, kind)[None], deterministic=True)[0][0]
            o, r, term, trunc, info = env4.step(a)
            t = env4.t_off + float(env.episode.t)
            M.tick(t)
            track.append(np.degrees(env.data.qpos[env.qpos_idx] - env.servo.joint_offset - env.episode.target_buf[-1]))
            was = pushed
            pushed = _push(env, M, task, t, pushed)
            if pushed and not was:
                push_t = t
            if M.rule_fault is not None:
                stop = 'tilt (Pi rule)'
                break
            if getattr(env, 'stale_fault', None):
                stop = 'stale servo (Pi 120 ms)'
                break
            if term or trunc:
                segs = (info.get('seq4') or {}).get('segs') or [{}]
                stop = segs[0].get('stop') or 'ended'
                break
            if t > task['walk_s'] + 2.0:
                break
    push_ok = None
    if task.get('push'):
        push_ok = push_t is not None and (stop is None or (t - push_t) > 5.0)
    return _metrics(E, DE, env, M, task, stop, t, track, push_ok)


def tasks_for(models, buses, surfaces, robots, cmds, walk_s, seeds, push=None, mass='base'):
    sys.path.insert(0, str(EXP / 'v13_line_20261209'))
    import line as L
    s0 = L.SEEDS['DEV']
    return [{'model': m, 'family': MODELS[m][0], 'bus': b, 'surface': s, 'robot': r, 'cmd': c, 'walk_s': walk_s, 'push': push, 'mass': mass, 'seed': s0 + i}
            for m in models for s in surfaces for r in robots for c in cmds for i in range(seeds) for b in buses]


ALL = list(MODELS)
TOP3 = ['v41.2_40800k', 'v40_38800k', 'v13.2_strait_improved_7000k']        # replaced after the core results (see report)
PUSH = {'t': 8.0, 'mps': 0.12}
PLANS = {
    'smoke': lambda: tasks_for(['v41.2_40800k', 'v19_sess_w6000k (C_L125 6000k)'], ['legacy', 'A', 'C'], ['parquet'], ['nominal'], [0.025], 10.0, 2),
    'core': lambda: tasks_for(ALL, ['A', 'B', 'C', 'D'], ['parquet', 'rug', 'high'], ['nominal'], [0.025], 30.0, 100),
    'legacy': lambda: tasks_for(ALL, ['legacy'], ['parquet'], ['nominal'], [0.025], 30.0, 100),
    'weakR': lambda: tasks_for(ALL, ['A', 'B', 'C', 'D'], ['parquet'], ['weakR'], [0.025], 30.0, 100),
    'speed': lambda: tasks_for(TOP3, ['A', 'C', 'D'], ['parquet'], ['nominal'], [0.035, 0.045, 0.055, 0.065], 30.0, 100),
    'endurance': lambda: tasks_for(TOP3, ['A', 'C'], ['parquet'], ['nominal', 'weakR'], [0.025], 60.0, 100),
    'push': lambda: tasks_for(TOP3, ['A', 'C'], ['parquet'], ['nominal'], [0.025], 30.0, 100, push=PUSH),
    'velwin': lambda: tasks_for(VELWIN_MODELS, ['A', 'C', 'D', 'C+v55', 'D+v55'], ['parquet'], ['nominal'], [0.025], 30.0, 100),
    'velwinA': lambda: tasks_for(VELWIN_MODELS, ['A+v55'], ['parquet'], ['nominal'], [0.025], 30.0, 100),     # is the window safe on today's bus?
}
VELWIN_MODELS = ['v41.2_40800k', 'v40_38800k', 'v41.4_60800k', 'v13.2_strait_improved_7000k', 'v13_cl_str_4000k']
MASS_PLANS = {'mass_' + m: m for m in ('ctrl25_center', 'ctrl50_back_side')}


def run(plan, workers=int(os.environ.get('DUAL_WORKERS', 10))):
    OUT.mkdir(exist_ok=True)
    f = OUT / f'{plan}.jsonl'
    done = set()
    if f.exists():
        for ln in f.read_text().splitlines():
            try:
                done.add(key(json.loads(ln)))
            except Exception:                                     # noqa: BLE001
                pass
    if plan in MASS_PLANS:
        T = tasks_for(TOP3[:2], ['C'], ['parquet'], ['nominal'], [0.025], 30.0, 100, mass=MASS_PLANS[plan])
    else:
        T = PLANS[plan]()
    todo = [t for t in T if key(t) not in done]
    print(f'{plan}: {len(T)} tasks, {len(todo)} to run', flush=True)
    t0 = time.time()
    with mp.get_context('spawn').Pool(workers, maxtasksperchild=40) as p, open(f, 'a') as fh:
        for i, r in enumerate(p.imap_unordered(walk, todo, chunksize=1)):
            fh.write(json.dumps(r, default=float) + '\n')
            fh.flush()
            if (i + 1) % 200 == 0:
                print(f'{plan}: {i + 1}/{len(todo)} in {(time.time() - t0) / 60:.1f} min', flush=True)
    print(f'{plan}: done in {(time.time() - t0) / 60:.1f} min', flush=True)


if __name__ == '__main__':
    for pl in sys.argv[1:]:
        run(pl)
