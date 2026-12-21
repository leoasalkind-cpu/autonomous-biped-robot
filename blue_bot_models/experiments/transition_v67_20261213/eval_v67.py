#!/usr/bin/env python3
"""V67 transition evaluation (SIMULATION ONLY): one continuous MuJoCo state per sequence (turn_90_v4 Pres4Env via the V65 harness: 1.839 kg,
measured Pi servo bus config A, the Pi floor tilt rule on the simulated gravity), with PER-TICK torso pitch / roll / heading / speed and a
movement-phase label, so every requirement of the 12-13 V67 brief can be reported per phase and per command.

Tests (drivers: walk = walker, Stop_and_Stand = stop network, turns = turn network, which also brakes / holds after its own turn, as deployed):
  SS    walk 4-10 s -> Stop_and_Stand -> hold 5 s
  SW    walk 4-10 s -> stop -> hold 1.5-4 s -> Walk_Forward 4-6 s -> stop -> hold 3 s
  SL/SR walk 4-10 s -> stop -> hold 1.5-4 s -> Turn_Left / Turn_Right 90 -> hold 3 s
  FULL  walk 8-15 s -> stop -> hold -> Turn_Left -> hold -> Turn_Right -> hold -> Walk_Forward 5 s -> stop -> hold 2 s
Phases: walk, restart (first 3 s of a Walk_Forward from standing), brake, stand, turn_init (first 3 s after a turn command), turn,
turn_brake, turn_stand. Pitch = signed forward torso pitch, robot-equivalent = simulated gravity pitch + 3.2 (IMU mounting offset) + CAL
(walking calibration, V63/V65) + the per-phase, time-dependent sim -> robot correction pmap_v67.offset (pmap=0 in a task: raw).
    eval_v67.py OUT.json walker=zip stop=zip turn=zip [tests=SL,SR] [n=8] [surfaces=rug] [profile=LATE_SLOW4]"""
import json
import math
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
EXP = HERE.parent
sys.path.insert(0, str(EXP / 'loco_v65_20261213'))
import eval_v65 as EV  # noqa: E402  (paths, profiles, surfaces, the cached harness env)

V60_2 = EV.V60_2
CAL = EV.CAL_EVAL
sys.path.insert(0, str(HERE))
import pmap_v67 as PM  # noqa: E402
_ENV67 = {}
BANDS = {'walk': (8.0, 12.0), 'stand': (5.0, 7.0), 'turn_init': (6.0, 8.0), 'turn': (8.0, 12.0), 'turn_stand': (5.0, 7.0)}
PHASES = ('walk', 'restart', 'brake', 'stand', 'turn_init', 'turn', 'turn_brake', 'turn_stand')
WINDOWS = (0.5, 1.0, 1.5, 2.0, 3.0)


def seq_for(test, r, task):
    v = 0.025
    ts = float(task['t_stop']) if task.get('t_stop') is not None else float(r.uniform(4.0, 10.0))
    hold = lambda: float(task['hold']) if task.get('hold') is not None else float(r.uniform(1.5, 4.0))  # noqa: E731
    if test == 'SS':
        return [{'kind': 'walkstop', 'v': v, 't_stop': ts, 'hold': 5.0}]
    if test == 'SW':
        return [{'kind': 'walkstop', 'v': v, 't_stop': ts, 'hold': hold()},
                {'kind': 'walkstop', 'v': v, 't_stop': float(r.uniform(4.0, 6.0)), 'hold': 3.0, 'heading': 'keep'}]
    if test in ('SL', 'SR'):
        return [{'kind': 'walkstop', 'v': v, 't_stop': ts, 'hold': hold()},
                {'kind': 'turn', 'angle': 90.0 if test == 'SL' else -90.0, 't_cmd': 0.0, 'hold': 3.0}]
    ts = float(task['t_stop']) if task.get('t_stop') is not None else float(r.uniform(8.0, 15.0))
    return [{'kind': 'walkstop', 'v': v, 't_stop': ts, 'hold': hold()}, {'kind': 'turn', 'angle': 90.0, 't_cmd': 0.0, 'hold': hold()},
            {'kind': 'turn', 'angle': -90.0, 't_cmd': 0.0, 'hold': hold()}, {'kind': 'walkstop', 'v': v, 't_stop': 5.0, 'hold': 2.0, 'heading': 'keep'}]


def phase_of(env, seq):
    si = env.si
    seg = seq[si] if si < len(seq) else seq[-1]
    ts = float(env.env.episode.t)
    if seg['kind'] == 'walkstop':
        if env.req_t is None:
            return 'restart' if (si > 0 and ts < 3.0) else 'walk'
        return 'stand' if env.standing else 'brake'
    if env.req_t is None:
        return 'turn_init' if ts < 3.0 else 'turn'
    return 'turn_stand' if env.standing else 'turn_brake'


def run(task):
    try:
        return _run(task)
    except Exception as ex:                                                # noqa: BLE001
        import traceback
        return {**{k: task.get(k) for k in ('name', 'test', 'surface', 'seed')}, 'error': repr(ex)[:300], 'tb': traceback.format_exc()[-800:]}


def _env67(profile, v_turn, k_post):
    """the V65 harness env with this bundle's hold authority k_post (controller.json handoff.k_post; deployed 0.15)"""
    key = (profile, float(v_turn), float(k_post))
    if key not in _ENV67:
        import copy
        import torch as th
        th.set_num_threads(1)
        import evalc as E
        import seq4
        import dual_env as DE
        from env4 import Pres4Env
        C4 = EV._C4
        st = copy.deepcopy(C4.K1_STOP)
        st['k_post'] = float(k_post)
        cfg = C4.C17.load_config(C4.CFG17)
        env = Pres4Env(C4.C17.cfg_d_turn(cfg), C4.K3['fin'], st, profile=profile, v_turn=v_turn, plan_watchdog=True)
        C4.C17.push_state(env)
        env.env.g['stop_tilt_deg'] = 15.5
        DE.install(env.env)
        DE.STATE['cfg'] = 'A'
        _ENV67[key] = (env, E, seq4)
    return _ENV67[key]


def _run(task):
    import surf as S
    env, E, seq4 = _env67(task.get('profile', 'LATE_SLOW4'), task.get('v_turn', 0.025), task.get('k_post', 0.15))
    dead = task.get('dead_ms')                                              # robustness: a different servo dead-time range for this sequence
    inner = env.env
    _cfg_dead = None
    if dead is not None:
        rb = getattr(inner, 'rb', None)
        if isinstance(rb, dict) and 'dead_ms' in rb:
            _cfg_dead = rb['dead_ms']
            rb['dead_ms'] = tuple(dead)
        else:
            raise RuntimeError('servo dead-time override not available (env.rb)')
    kg = E.set_mass('1.839')
    walker = task.get('walker', V60_2)
    roles = {walker: 'walker', task['stop']: 'stop', task['turn']: 'turn'}
    r = np.random.default_rng([int(task['seed']), 6767])
    seq = seq_for(task['test'], r, task)
    for s in seq:
        if s['kind'] == 'walkstop':
            s['walk_drv'], s['stop_drv'] = walker, task['stop']
        else:
            s['walk_drv'], s['stop_drv'] = task['turn'], task['turn']
    sp = EV.surf_spec(task['surface'])
    S.apply_surface(inner, sp)
    mu = S.draw_mu(sp, task['seed'])
    env.set_eval('v7_cad', kg, 'pi', mu, trace=False)
    env.set_cmd(0.025)
    env.set_push(None)
    env.set_sequence(seq)
    obs, _ = env.reset(seed=int(task['seed']))
    inner.g['stop_tilt_deg'] = 15.5
    M = E.Meter(inner)
    stop, info, n = None, {}, 0
    rec = {k: [] for k in ('t', 'p', 'roll', 'h', 'x', 'y', 'ph', 'si', 'ts')}
    feet = {'apex': [[], []], 'cur': [None, None], 'drag': 0, 'slip': [], 'ticks': 0}
    mg = None
    while True:
        d = env.driver()
        a = seq4.pol(d).predict(env.view(obs, roles.get(d, 'turn'))[None], deterministic=True)[0][0]
        obs, _, term, trunc, info = env.step(a)
        n += 1
        t = env.t_off + float(inner.episode.t)
        M.tick(t)
        p = M.T['pitch'][-1] + 3.2 + CAL
        ph = phase_of(env, seq) if not (term or trunc) else (rec['ph'][-1] if rec['ph'] else 'walk')
        if task.get('pmap', 1):
            p += PM.offset(ph, float(inner.episode.t), env.req_t)
        for k, v in (('t', t), ('p', p), ('roll', M.T['roll'][-1]), ('h', M.T['h'][-1]), ('x', M.T['x'][-1]), ('y', M.T['y'][-1]), ('ph', ph),
                     ('si', env.si), ('ts', float(inner.episode.t))):
            rec[k].append(v)
        try:                                                               # feet: swing apex, light-load dragging, loaded-foot slip
            e = inner
            if mg is None:
                mg = float(e.model.geom_margin[S.geoms(e)[0]])
            loads = e.foot_forces() / max(float(e.weight), 1e-6)
            pts, _ = e.soles()
            xy = np.array([[float(pts[f][0]), float(pts[f][1])] for f in (0, 1)])
            prev = feet.get('prev')
            feet['ticks'] += 1
            for f in (0, 1):
                z = 1000.0 * (float(pts[f][2]) - mg)
                sp_ = float(np.linalg.norm(xy[f] - prev[f])) / 0.02 if prev is not None else 0.0
                if loads[f] <= 0.05:
                    feet['cur'][f] = z if feet['cur'][f] is None else max(feet['cur'][f], z)
                    if z < 4.0 and sp_ > 0.05:
                        feet['drag'] += 1
                else:
                    if feet['cur'][f] is not None:
                        feet['apex'][f].append(feet['cur'][f])
                        feet['cur'][f] = None
                    if loads[f] > 0.5:
                        feet['slip'].append(1000.0 * sp_)
            feet['prev'] = xy
        except Exception:                                                  # noqa: BLE001
            pass
        if M.rule_fault is not None:
            stop = 'tilt (Pi rule)'
            break
        if term or trunc or n > 9000:
            break
    if _cfg_dead is not None:
        inner.rb['dead_ms'] = _cfg_dead
    bus_dead = float(inner.bus['dead']) * 1000 if isinstance(getattr(inner, 'bus', None), dict) and 'dead' in inner.bus else None
    segs = list(getattr(env, 'segs', []))
    if stop is not None:
        out = {k: task.get(k) for k in ('name', 'test', 'surface', 'seed')}
        out.update({'completed': 0.0, 'strict': 0.0, 'first_fail': {'segment': len(segs), 'why': stop}, 'seg_ok': [seq4.seg_ok(s) for s in segs] + [False],
                    'n_segs_done': len(segs), 'pi_rule': True})
    else:
        S4 = info.get('seq4') or {'segs': segs}
        segs = S4['segs']
        out = seq4.score(dict(task, seed=task['seed']), S4, len(seq))
        out = {k: v for k, v in out.items() if k != 'segs'}
        out.update({'name': task['name'], 'test': task['test'], 'surface': task['surface'], 'pi_rule': False})
    P = np.array(rec['p'])
    pf = float(P[-1]) if len(P) else 0.0
    fall = None
    if stop is not None or (out.get('first_fail') and 'tilt' in str(out['first_fail'].get('why', ''))):
        fall = 'forward' if pf > 5.0 else 'backward' if pf < 0.0 else 'other'
    out['fall'] = fall
    out['segs'] = [{k: s.get(k) for k in ('kind', 'angle', 'stop', 'standing', 'heading_ok', 'advance_m', 'final_err_deg', 'overshoot_deg', 'settle_s',
                                           'travel_req_to_standing_m', 'steps_after', 't0_glob', 't_end_glob', 'turn_s', 'hold_tilt_change_deg') if k in s} for s in segs]
    out.update(metrics(rec, seq, out['segs']))
    ap = [np.array(feet['apex'][f]) for f in (0, 1)]
    out['feet'] = {'apex_mm': [float(np.mean(a)) if len(a) else None for a in ap], 'steps': [int(len(a)) for a in ap],
                   'drag_share': feet['drag'] / max(1, 2 * feet['ticks']), 'slip_mmps': float(np.mean(feet['slip'])) if feet['slip'] else None}
    out['dead_ms'] = dead
    out['bus_dead_ms'] = bus_dead
    if task.get('trace'):
        k = slice(None, None, 5)
        tt = np.array(rec['t'])
        vx = np.gradient(np.array(rec['x']), tt) if len(tt) > 2 else np.zeros(len(tt))
        vy = np.gradient(np.array(rec['y']), tt) if len(tt) > 2 else np.zeros(len(tt))
        hd = np.array(rec['h'], dtype=float)                             # the meter records heading in DEGREES
        hh = np.radians(hd)
        vf = vx * np.cos(hh) + vy * np.sin(hh)
        if len(vf) > 25:                                                   # 0.5 s moving average: gait-averaged speed, not the step sway
            vf = np.convolve(vf, np.ones(25) / 25.0, mode='same')
        out['trace'] = {'t': tt[k].round(2).tolist(), 'pitch': P[k].round(2).tolist(), 'roll': np.array(rec['roll'])[k].round(2).tolist(),
                        'heading_deg': hd[k].round(1).tolist(), 'v_fwd': vf[k].round(4).tolist(),
                        'pitch_rate': (np.gradient(P, tt) if len(tt) > 2 else np.zeros(len(tt)))[k].round(1).tolist(), 'phase': rec['ph'][::5]}
    out['p_max'], out['p_min'], out['t'] = float(P.max()) if len(P) else None, float(P.min()) if len(P) else None, float(rec['t'][-1]) if rec['t'] else 0.0
    return out


def metrics(rec, seq, segs):
    """per-phase pitch statistics, band shares, per-command excursions, standing / stopping / heading / speed numbers"""
    P, T, PH, SI, TS = np.array(rec['p']), np.array(rec['t']), rec['ph'], np.array(rec['si']), np.array(rec['ts'])
    if len(P) < 3:
        return {}
    rate = np.gradient(P, T)
    out = {'phase': {}, 'events': []}
    for ph in PHASES:
        m = np.array([x == ph for x in PH])
        if not m.any():
            continue
        q = P[m]
        b = BANDS.get(ph)
        out['phase'][ph] = {'n': int(m.sum()), 'mean': float(q.mean()), 'min': float(q.min()), 'max': float(q.max()), 'rate_rms': float(np.sqrt(np.mean(rate[m] ** 2))),
                            'rate_max': float(np.abs(rate[m]).max()), 'in_band': float(np.mean((q >= b[0]) & (q <= b[1]))) if b else None}
    # command events: each Stop_and_Stand request (walk -> brake), each new segment start (turn command / walk restart)
    for i in range(1, len(P)):
        ev = None
        if PH[i] in ('brake', 'turn_brake') and PH[i - 1] not in ('brake', 'turn_brake', 'stand', 'turn_stand'):
            ev = 'S' if PH[i] == 'brake' else 'turn_end_brake'
        elif SI[i] != SI[i - 1]:
            ev = {'turn': ('L' if seq[SI[i]].get('angle', 0) > 0 else 'R')}.get(seq[SI[i]]['kind'], 'W')
        if ev is None:
            continue
        p0 = float(P[i])
        e = {'cmd': ev, 't': float(T[i]), 'p0': p0, 'phase_before': PH[i - 1]}
        for w in WINDOWS:
            m = (T >= T[i]) & (T <= T[i] + w)
            e[f'max_{w:g}s'] = float(P[m].max())
            e[f'exc_{w:g}s'] = float(P[m].max() - p0)
            e[f'min_{w:g}s'] = float(P[m].min())
        out['events'].append(e)
    st = [s for s in segs if s.get('kind') == 'walkstop' and s.get('standing')]
    out['stop'] = {'settle_s': [s.get('settle_s') for s in st], 'travel_m': [s.get('travel_req_to_standing_m') for s in st], 'steps_after': [s.get('steps_after') for s in st]}
    tu = [s for s in segs if s.get('kind') == 'turn']
    out['turns'] = [{'angle': s.get('angle'), 'final_err_deg': s.get('final_err_deg'), 'overshoot_deg': s.get('overshoot_deg'), 'heading_ok': s.get('heading_ok'),
                     'turn_s': s.get('turn_s')} for s in tu]
    wk = [s for s in segs if s.get('kind') == 'walkstop' and s.get('advance_m') is not None]
    out['walk'] = {'advance_m': [s['advance_m'] for s in wk], 'speed_mps': [s['advance_m'] / max(1e-6, (s['t_end_glob'] - s['t0_glob'])) for s in wk if s.get('t_end_glob') is not None]}
    return out


def tasks(name, test, walker, stop, turn, seed0, n_per_surface, surfaces=('rug',), profile='LATE_SLOW4', v_turn=0.025, **extra):
    T = []
    for j, sf in enumerate(surfaces):
        n = n_per_surface[sf] if isinstance(n_per_surface, dict) else n_per_surface
        T += [dict({'name': name, 'test': test, 'surface': sf, 'seed': seed0 + 1000 * j + i, 'walker': walker, 'stop': stop, 'turn': turn,
                    'profile': profile, 'v_turn': v_turn}, **extra) for i in range(n)]
    return T


def pool(T, workers=10):
    import multiprocessing as mp
    with mp.get_context('spawn').Pool(workers, maxtasksperchild=25) as p:
        return list(p.imap_unordered(run, T, chunksize=1))


def summarize(rows):
    """per name x test: completion, falls, phase statistics (mean of per-sequence means; min / max over sequences), band shares, events"""
    out = {}
    for nm in sorted({r['name'] for r in rows}):
        for test in sorted({r['test'] for r in rows if r['name'] == nm}):
            X = [r for r in rows if r['name'] == nm and r['test'] == test and 'error' not in r]
            if not X:
                continue
            s = {'n': len(X), 'errors': sum(1 for r in rows if r['name'] == nm and r['test'] == test and 'error' in r),
                 'completed': float(np.mean([r['completed'] for r in X])), 'pi_rule': float(np.mean([bool(r.get('pi_rule')) for r in X])),
                 'fall_fwd': float(np.mean([r.get('fall') == 'forward' for r in X])), 'fall_back': float(np.mean([r.get('fall') == 'backward' for r in X])),
                 'by_surface': {sf: float(np.mean([r['completed'] for r in X if r['surface'] == sf])) for sf in sorted({r['surface'] for r in X})},
                 'fails': EV._fails(X)}
            ph = {}
            for p_ in PHASES:
                Y = [r['phase'][p_] for r in X if p_ in (r.get('phase') or {})]
                if Y:
                    ib = [y['in_band'] for y in Y if y['in_band'] is not None]
                    ph[p_] = {'mean': float(np.mean([y['mean'] for y in Y])), 'min': float(np.min([y['min'] for y in Y])), 'max': float(np.max([y['max'] for y in Y])),
                              'in_band': float(np.mean(ib)) if ib else None, 'rate_rms': float(np.mean([y['rate_rms'] for y in Y])), 'n_seq': len(Y)}
            s['phase'] = ph
            ev = {}
            for r in X:
                for e in r.get('events') or []:
                    ev.setdefault(e['cmd'], []).append(e)
            s['events'] = {c: {'n': len(E_), 'p0': float(np.mean([e['p0'] for e in E_])), **{f'exc_{w:g}s': float(np.mean([e[f'exc_{w:g}s'] for e in E_])) for w in WINDOWS},
                               **{f'max_{w:g}s_p95': float(np.percentile([e[f'max_{w:g}s'] for e in E_], 95)) for w in (1.0, 3.0)}} for c, E_ in ev.items()}
            st = [x for r in X for x in (r.get('stop') or {}).get('settle_s') or [] if x is not None]
            tv = [x for r in X for x in (r.get('stop') or {}).get('travel_m') or [] if x is not None]
            s['stop'] = {'settle_s': float(np.mean(st)) if st else None, 'travel_m': float(np.mean(tv)) if tv else None}
            tu = [x for r in X for x in r.get('turns') or []]
            for sg in ('L', 'R'):
                Y = [x for x in tu if (x.get('angle') or 0) * (1 if sg == 'L' else -1) > 0]
                if Y:
                    fe = [abs(x['final_err_deg']) for x in Y if x.get('final_err_deg') is not None]
                    ov = [x['overshoot_deg'] for x in Y if x.get('overshoot_deg') is not None]
                    s[f'turn_{sg}'] = {'n': len(Y), 'heading_ok': float(np.mean([bool(x.get('heading_ok')) for x in Y])), 'final_err_abs': float(np.mean(fe)) if fe else None,
                                       'overshoot': float(np.mean(ov)) if ov else None}
            sp = [x for r in X for x in (r.get('walk') or {}).get('speed_mps') or []]
            s['speed_mps'] = float(np.mean(sp)) if sp else None
            ap = [r['feet']['apex_mm'] for r in X if r.get('feet')]
            s['feet'] = {'apex_mm': [float(np.mean([a[f] for a in ap if a[f] is not None])) if ap else None for f in (0, 1)],
                         'drag_share': float(np.mean([r['feet']['drag_share'] for r in X if r.get('feet')])),
                         'slip_mmps': float(np.mean([r['feet']['slip_mmps'] for r in X if r.get('feet') and r['feet']['slip_mmps'] is not None] or [0.0]))}
            out.setdefault(nm, {})[test] = s
    return out


if __name__ == '__main__':
    import time
    a = sys.argv[1:]
    out = Path(a[0])
    kv = dict(x.split('=', 1) for x in a[1:] if '=' in x)
    T = []
    for i, test in enumerate(kv.get('tests', 'SL,SR').split(',')):
        T += tasks('probe', test, kv.get('walker', V60_2), kv['stop'], kv['turn'], int(kv.get('seed', 67900000)) + 100000 * i, int(kv.get('n', 8)),
                   surfaces=tuple(kv.get('surfaces', 'rug').split(',')), profile=kv.get('profile', 'LATE_SLOW4'), trace=True)
    t0 = time.time()
    R = pool(T, int(kv.get('workers', 10)))
    print(f'{len(R)} sequences in {time.time() - t0:.0f} s, errors {sum("error" in r for r in R)}', [r.get('tb') for r in R if 'error' in r][:1], flush=True)
    S_ = summarize(R)
    out.write_text(json.dumps({'summary': S_, 'rows': R}, indent=1, default=float))
    print(json.dumps(S_, indent=1, default=float)[:6000])
