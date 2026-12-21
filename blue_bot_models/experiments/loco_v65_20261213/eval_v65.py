#!/usr/bin/env python3
"""V65 sequence evaluation (SIMULATION ONLY): one continuous MuJoCo state per attempt (turn_90_v4 seq4 runner) at 1.839 kg, the measured
Pi servo bus (config A), the Pi floor tilt rule on the simulated gravity (harness standard), surfaces rug / parquet / fric8 from the surface
study, the deployed LATE profile (v_turn 0.015) unless the candidate says otherwise. Drivers: walking = the walker (V60.2 unless given),
Stop_and_Stand = the stop network (S17 unless given), turns = the turn network, which also brakes after its own turn (K1, as deployed).
Tests:
  L / R   walk 4-7 s -> Stop_and_Stand -> hold 2 s -> Turn_Left / Turn_Right 90 from rest -> hold 3 s            (scored: the turn segment)
  S       walk 3-12 s (any gait phase) -> Stop_and_Stand -> hold 3 s -> restart -> walk 3-5 s -> Stop -> hold 3 s  (scored: both stops)
  FULL    walk -> stop -> Turn_Left -> Turn_Right -> walk -> stop  (the user's target sequence; scored: every segment)
Per attempt: seq4.score (completed / strict / first failure), per-segment rows, robot-equivalent pitch max / min (harness + 3.2 + 2.24)."""
import copy
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
EXP = HERE.parent
for p in (str(EXP / 'turn_models/turn_90_v4/t4'), str(EXP / 'turn_models/turn_90_v3/t3'), str(EXP / 'overnight_20261208'), str(EXP / 'surface_20261209'),
          str(EXP / 'dual_controller_20261211'), str(EXP / 'friction_v50_20261212'), str(HERE)):
    if p not in sys.path:
        sys.path.insert(0, p)
V60_2 = str(EXP / 'pitch_v60_20261212/runs/v60_2_pitch_8_13/checkpoints/g1_2162k.zip')
import common4 as _C4  # noqa: E402
_C4.PROFILES.setdefault('LATE_SLOW', {'kind': 'late', 'T1': 10.0, 'T2': 8.0, 'slow_deg': 25.0})   # deployable: the Pi turn.py 'late' kind
_C4.PROFILES.setdefault('MJ18', {'kind': 'minjerk', 'T': 18.0})                                     # deployable: minjerk at 90 / 18 s mean rate
_C4.PROFILES.setdefault('LATE_SLOW2', {'kind': 'late', 'T1': 14.0, 'T2': 10.0, 'slow_deg': 25.0})  # 24 s variants (12-13 cycle 3 sweep)
_C4.PROFILES.setdefault('LATE_SLOW3', {'kind': 'late', 'T1': 12.0, 'T2': 12.0, 'slow_deg': 35.0})
_C4.PROFILES.setdefault('MJ24', {'kind': 'minjerk', 'T': 24.0})
_C4.PROFILES.setdefault('LATE_SLOW4', {'kind': 'late', 'T1': 18.0, 'T2': 12.0, 'slow_deg': 25.0})   # 30 s
_C4.PROFILES.setdefault('LATE_SLOW5', {'kind': 'late', 'T1': 16.0, 'T2': 14.0, 'slow_deg': 35.0})   # 30 s
_C4.PROFILES.setdefault('LATE_SLOW6', {'kind': 'late', 'T1': 22.0, 'T2': 14.0, 'slow_deg': 25.0})   # 36 s
CAL_EVAL = 2.24
SURFS = ('rug', 'parquet', 'fric8')
_ENV = {}


def surf_spec(name):
    import surf as S
    if name == 'parquet':
        return S.PARQUET
    if name.startswith('fric'):
        import friction_study as FS  # noqa: F401  (registers fricN in eval_dual)
        import eval_dual as ED
        return ED.surf_spec(name)
    sp = json.loads((S.RES / 'surface_ranges.json').read_text())['eval_surfaces'][name]
    return dict(sp, name=name)


def _env(profile, v_turn):
    key = (profile, float(v_turn))
    if key not in _ENV:
        import torch as th
        th.set_num_threads(1)
        import evalc as E
        import seq4
        import dual_env as DE
        env = seq4.env_for(profile, v_turn)
        env.env.g['stop_tilt_deg'] = 15.5                 # env's uniform stop at the cap; the Pi rule (Meter) decides
        DE.install(env.env)
        DE.STATE['cfg'] = 'A'
        _ENV[key] = (env, E, seq4)
    return _ENV[key]


def seq_for(test, r, task):
    v = 0.025
    if test in ('L', 'R'):
        ts = float(r.uniform(4.0, 7.0))
        if task.get('t_stop') is not None:                               # probe: a fixed walking time before the stop (gait-phase effect)
            ts = float(task['t_stop'])
        return [{'kind': 'walkstop', 'v': v, 't_stop': ts, 'hold': float(task.get('hold_before_turn', 2.0))},   # probe: standing time before the turn
                {'kind': 'turn', 'angle': 90.0 if test == 'L' else -90.0, 't_cmd': 0.0, 'hold': 3.0}]
    if test == 'S':
        return [{'kind': 'walkstop', 'v': v, 't_stop': float(r.uniform(3.0, 12.0)), 'hold': 3.0},
                {'kind': 'walkstop', 'v': v, 't_stop': float(r.uniform(3.0, 5.0)), 'hold': 3.0, 'heading': 'keep'}]
    return [{'kind': 'walkstop', 'v': v, 't_stop': 6.0, 'hold': 2.0}, {'kind': 'turn', 'angle': 90.0, 't_cmd': 0.0, 'hold': 2.0},
            {'kind': 'turn', 'angle': -90.0, 't_cmd': 0.0, 'hold': 2.0}, {'kind': 'walkstop', 'v': v, 't_stop': 5.0, 'hold': 2.0, 'heading': 'keep'}]


def run(task):
    """task: name, test (L/R/S/FULL), surface, seed, walker, stop, turn (zips), profile, v_turn"""
    try:
        return _run(task)
    except Exception as ex:                                                # noqa: BLE001
        return {**{k: task.get(k) for k in ('name', 'test', 'surface', 'seed')}, 'error': repr(ex)[:300]}


def _run(task):
    import surf as S
    env, E, seq4 = _env(task.get('profile', 'LATE'), task.get('v_turn', 0.015))
    kg = E.set_mass('1.839')
    roles = {task.get('walker', V60_2): 'walker', task['stop']: 'stop', task['turn']: 'turn'}
    r = np.random.default_rng([int(task['seed']), 6565])
    seq = seq_for(task['test'], r, task)
    for s in seq:
        if s['kind'] == 'walkstop':
            s['walk_drv'], s['stop_drv'] = task.get('walker', V60_2), task['stop']
        else:
            s['walk_drv'], s['stop_drv'] = task['turn'], task['turn']
    sp = surf_spec(task['surface'])
    S.apply_surface(env.env, sp)
    mu = S.draw_mu(sp, task['seed'])
    env.set_eval('v7_cad', kg, 'pi', mu, trace=False)
    env.set_cmd(0.025)
    env.set_push(None)
    env.set_sequence(seq)
    obs, _ = env.reset(seed=int(task['seed']))
    env.env.g['stop_tilt_deg'] = 15.5
    M = E.Meter(env.env)
    pmax, pmin, stop = -90.0, 90.0, None
    info = {}
    n = 0
    while True:
        d = env.driver()
        kind = roles.get(d, 'turn')
        a = seq4.pol(d).predict(env.view(obs, kind)[None], deterministic=True)[0][0]
        obs, _, term, trunc, info = env.step(a)
        n += 1
        t = env.t_off + float(env.env.episode.t)
        M.tick(t)
        p = M.T['pitch'][-1] + 3.2 + CAL_EVAL
        pmax, pmin = max(pmax, p), min(pmin, p)
        if M.rule_fault is not None:
            stop = 'tilt (Pi rule)'
            break
        if term or trunc:
            break
        if n > 6000:
            break
    if stop is not None:                                                   # the Pi rule stopped it: close the sequence as a protective stop
        segs = list(getattr(env, 'segs', []))
        out = {k: task.get(k) for k in ('name', 'test', 'surface', 'seed')}
        out.update({'completed': 0.0, 'strict': 0.0, 'first_fail': {'segment': len(segs), 'why': stop}, 'seg_ok': [seq4.seg_ok(s) for s in segs] + [False],
                    'n_segs_done': len(segs), 'pi_rule': True})
    else:
        S4 = info.get('seq4') or {'segs': list(getattr(env, 'segs', []))}
        out = seq4.score(dict(task, seed=task['seed']), S4, len(seq))
        out = {k: v for k, v in out.items() if k != 'segs'}
        out['segs'] = [{k: s.get(k) for k in ('kind', 'angle', 'stop', 'protective', 'standing', 'heading_ok', 'advance_m', 'peak_pitch_deg', 'final_err_deg',
                                               'hold_tilt_change_deg', 'stop_success') if k in s} for s in S4['segs']]
        out.update({'name': task['name'], 'test': task['test'], 'surface': task['surface'], 'pi_rule': False})
    out.update({'p_max': pmax, 'p_min': pmin, 't': float(M.T['t'][-1]) if M.T['t'] else 0.0, 'n_seq': len(seq)})
    return out


def score_test(rows, test):
    """success share for the test's scored segment(s)"""
    X = [r for r in rows if 'error' not in r]
    if not X:
        return None
    if test in ('L', 'R'):
        ok = [bool(len(r.get('seg_ok') or []) >= 2 and r['seg_ok'][1]) for r in X]
        reached = [bool(len(r.get('seg_ok') or []) >= 1 and r['seg_ok'][0]) for r in X]
        okr = [o for o, rc in zip(ok, reached) if rc]
        return {'n': len(X), 'ok': float(np.mean(ok)), 'reached_turn': float(np.mean(reached)), 'ok_given_reached': float(np.mean(okr)) if okr else None,
                'pi_rule': float(np.mean([bool(r.get('pi_rule')) for r in X])), 'p_max_med': float(np.median([r['p_max'] for r in X])),
                'p_min_med': float(np.median([r['p_min'] for r in X])),
                'fails': _fails(X)}
    if test == 'S':
        n_ok = [sum(bool(v) for v in (r.get('seg_ok') or [])[:2]) for r in X]
        return {'n': len(X), 'ok': float(np.mean([v / 2.0 for v in n_ok])), 'both': float(np.mean([v == 2 for v in n_ok])),
                'pi_rule': float(np.mean([bool(r.get('pi_rule')) for r in X])), 'p_max_med': float(np.median([r['p_max'] for r in X])),
                'p_min_med': float(np.median([r['p_min'] for r in X])), 'fails': _fails(X)}
    return {'n': len(X), 'ok': float(np.mean([r['completed'] for r in X])), 'strict': float(np.mean([r['strict'] for r in X])),
            'p_max_med': float(np.median([r['p_max'] for r in X])), 'fails': _fails(X)}


def _fails(X):
    c = {}
    for r in X:
        f = r.get('first_fail')
        if f:
            k = f"{f.get('segment')}:{f.get('why')}"
            c[k] = c.get(k, 0) + 1
    return dict(sorted(c.items(), key=lambda kv: -kv[1])[:8])


def tasks(name, test, turn, stop, seed0, n_per_surface, surfaces=SURFS, walker=V60_2, profile='LATE', v_turn=0.015):
    T = []
    for j, sf in enumerate(surfaces):
        n = n_per_surface[sf] if isinstance(n_per_surface, dict) else n_per_surface
        T += [{'name': name, 'test': test, 'surface': sf, 'seed': seed0 + 1000 * j + i, 'turn': turn, 'stop': stop, 'walker': walker,
               'profile': profile, 'v_turn': v_turn} for i in range(n)]
    return T


def pool(T, workers=10):
    import multiprocessing as mp
    with mp.get_context('spawn').Pool(workers, maxtasksperchild=30) as p:
        return list(p.imap_unordered(run, T, chunksize=1))


def summarize(rows):
    out = {}
    for nm in sorted({r['name'] for r in rows}):
        for test in sorted({r['test'] for r in rows if r['name'] == nm}):
            X = [r for r in rows if r['name'] == nm and r['test'] == test]
            out.setdefault(nm, {})[test] = {'all': score_test(X, test), **{sf: score_test([r for r in X if r['surface'] == sf], test)
                                                                          for sf in sorted({r['surface'] for r in X})},
                                            'errors': sum(1 for r in X if 'error' in r)}
    return out


if __name__ == '__main__':
    import time
    a = sys.argv[1:]
    out = Path(a[0])
    n = int(a[1]) if len(a) > 1 else 4
    import common4 as C4
    T = []
    for test in ('L', 'R', 'S'):
        T += tasks('parent', test, C4.V3_ZIP, C4.S_ZIP, 66900000 + {'L': 0, 'R': 100000, 'S': 200000}[test], n)
    t0 = time.time()
    R = pool(T)
    print(f'{len(R)} sequences in {time.time() - t0:.0f} s, errors {sum("error" in r for r in R)}', [r['error'] for r in R if 'error' in r][:2], flush=True)
    S_ = summarize(R)
    out.write_text(json.dumps({'summary': S_, 'rows': R}, indent=1, default=float))
    print(json.dumps(S_, indent=1, default=float))
