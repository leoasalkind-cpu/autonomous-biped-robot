#!/usr/bin/env python3
"""V13.2 matched evaluation (SIMULATION ONLY, Mac). Same harness as V22/V23 (eval22: V22Env in eval mode, V13 stepping pattern, 1.76 kg,
both cover placements, parquet-like and mat-like grip, 50 Hz Pi-matched servo / bus / IMU model, measured ankle window, 15 s from the
start of the Pi speed ramp (0.01 m/s^2 to 0.025 m/s), every Pi protection as a stop: total tilt 15 deg, rotation 3 rad/s, heading 20 deg,
joint lag 6 deg for 0.6 s, target step 0.12 rad). Every attempt counts; no assistance.

Added per tick (Pi formulas from the simulated gravity vector): total tilt, forward pitch (+ = nose down), roll; time above 13 / 14 / 15 deg;
tilt excursions above 14 deg and whether the robot came back below 14 deg AND kept walking >= 3 gait cycles (3 x 0.514 s) - else the
excursion only delayed a stop; per gait cycle (phase wrap after 1 s): net heading change and lateral offset from the start line at the
cycle end, forward progress per cycle."""
import json
import math
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import common132 as C  # noqa: E402
import eval22  # noqa: E402

PATTERN = 'V13'


def _excursions(tilt, stop_t, dt=0.02, thr=14.0, back=14.0, after_s=None):
    after_s = after_s if after_s is not None else C.RECOVER['strides_after'] * C.STRIDE_S
    ev, i, n = [], 0, len(tilt)
    T_end = n * dt
    while i < n:
        if tilt[i] > thr:
            j = i
            while j < n and tilt[j] > back:
                j += 1
            peak = float(max(tilt[i:j]))
            if j >= n:                                   # never came back below 14 before the episode ended
                ev.append({'t': i * dt, 'peak': peak, 'returned': False, 'kept_walking_3_cycles': False,
                           'outcome': 'stop' if stop_t is not None else 'end of walk'})
            else:
                t_back = j * dt
                if stop_t is not None and stop_t - t_back < after_s:
                    out = 'delayed stop'
                elif stop_t is None and T_end - t_back < after_s:
                    out = 'end of walk'
                else:
                    out = 'recovered'
                ev.append({'t': i * dt, 'peak': peak, 'returned': True, 'kept_walking_3_cycles': out == 'recovered', 'outcome': out})
            i = j
        i += 1
    return ev


_PUSHED = {}


def env132():
    """eval22's V22Env (Pi protections, ankle window) + the V13 saved training state (C13.push_state), exactly as eval13 / train13 do."""
    E = eval22.env()
    if 'done' not in _PUSHED:
        import common13 as C13
        C13.push_state(E)
        _PUSHED['done'] = True
    return E


def run(task):
    E = env132()
    P = eval22.pol(task['zip'])
    E.set_pattern(task['pattern'])
    E.set_eval_cmd(task['cmd'])
    E.set_eval(task['placement'], C.C22.KG, 'pi', eval22.grip_mu(task['surface'], task['seed']), trace=False)
    o, _ = E.reset(seed=int(task['seed']))
    e = E.env
    yaw0 = float(e.yaw())
    xy0 = e.data.qpos[0:2].copy()
    fwd = np.array([math.cos(yaw0), math.sin(yaw0)])
    lat_v = np.array([-fwd[1], fwd[0]])
    tilt, pitch, roll, xs = [], [], [], []
    cyc, ph_prev, cyc_start = [], None, None
    info = {}
    for _ in range(int(round(C.C22.SECONDS / 0.02)) + 5):
        a = P.predict(o[None], deterministic=True)[0][0]
        o, r, term, trunc, info = E.step(a)
        g = e.gravity_robot()
        tilt.append(math.degrees(math.acos(float(np.clip(-g[2] / max(np.linalg.norm(g), 1e-9), -1, 1)))))
        pitch.append(math.degrees(math.atan2(g[0], -g[2])))
        roll.append(math.degrees(math.atan2(-g[1], -g[2])))
        t = E.m['t']
        dxy = e.data.qpos[0:2] - xy0
        x, y = float(dxy @ fwd), float(dxy @ lat_v)
        xs.append(x)
        h = math.degrees((float(e.yaw()) - yaw0 + math.pi) % (2 * math.pi) - math.pi)
        ph = float(e.phase()) % 1.0
        if ph_prev is not None and ph < ph_prev - 0.5 and t > 1.0:          # gait-cycle wrap
            if cyc_start is not None:
                cyc.append({'t': t, 'dx': x - cyc_start['x'], 'head_end': h, 'head_change': h - cyc_start['h'], 'lat_end': y,
                            'yaw_swing': cyc_start['hmax'] - cyc_start['hmin']})
            cyc_start = {'x': x, 'h': h, 'hmax': h, 'hmin': h}
        if cyc_start is not None:
            cyc_start['hmax'], cyc_start['hmin'] = max(cyc_start['hmax'], h), min(cyc_start['hmin'], h)
        ph_prev = ph
        if term or trunc:
            break
    out = {k: task[k] for k in ('label', 'pattern', 'cmd', 'seed', 'surface', 'placement', 'set')}
    out.update(info.get('v22') or {'completed': False, 'stop': 'no summary'})
    st = out.get('stop_t') if not out.get('completed') else None
    tl = np.asarray(tilt)
    pl = np.asarray(pitch)
    # robot-matched view of the SAME walk: estimated tilt = pitch + 3.2 deg standing offset (C.PITCH) with the simulated roll; the walk
    # counts as stopped at its first estimated crossing of 15 deg (a watchdog only ends a walk, so the walk up to that tick is identical)
    pe = np.radians(pl + C.PITCH['offset_deg'])
    et = np.degrees(np.arccos(np.clip(np.cos(pe) * np.cos(np.radians(np.asarray(roll))), -1, 1))) if len(pl) else np.zeros(0)
    cross = int(np.argmax(et > 15.0)) if (et > 15.0).any() else None
    m_stop_t = (cross + 1) * 0.02 if cross is not None else None
    if st is not None and (m_stop_t is None or st < m_stop_t):
        m_stop_t = st
    i10 = int(round(C.DIST_AT_S / 0.02)) - 1
    d10 = xs[min(i10, len(xs) - 1)] if xs else 0.0
    d10m = xs[min(i10, len(xs) - 1, (cross if cross is not None else 10 ** 9))] if xs else 0.0
    out['matched'] = {'completed': bool(out.get('completed')) and cross is None, 'stop_t': m_stop_t,
                      'stop': None if (bool(out.get('completed')) and cross is None) else ('est tilt > 15' if (cross is not None and (st is None or (cross + 1) * 0.02 <= st)) else out.get('stop')),
                      'dist_10s_m': d10m, 'time_above_s': {f'est_tilt_{k:.0f}': 0.02 * int((et > k).sum()) for k in C.THRESH},
                      'est_tilt_max': float(et.max()) if len(et) else None,
                      'excursions_14': _excursions(et[:(cross + 1) if cross is not None else len(et)], m_stop_t)}   # only up to the robot-matched stop
    out['dist_10s_m'] = d10
    out['v132'] = {
        'time_above_s': {f'tilt_{k:.0f}': 0.02 * int((tl > k).sum()) for k in C.THRESH} | {f'pitch_{k:.0f}': 0.02 * int((pl > k).sum()) for k in C.THRESH},
        'tilt_max': float(tl.max()) if len(tl) else None, 'pitch_max': float(pl.max()) if len(pl) else None, 'pitch_min': float(pl.min()) if len(pl) else None,
        'pitch_mean': float(pl.mean()) if len(pl) else None, 'pitch_p95': float(np.percentile(pl, 95)) if len(pl) else None,
        'excursions_14': _excursions(tl, st),
        'cycles': {'n': len(cyc), 'head_end_abs_mean': float(np.mean([abs(c['head_end']) for c in cyc])) if cyc else None,
                   'head_change_abs_mean': float(np.mean([abs(c['head_change']) for c in cyc])) if cyc else None,
                   'lat_end_abs_mean_m': float(np.mean([abs(c['lat_end']) for c in cyc])) if cyc else None,
                   'yaw_swing_mean_deg': float(np.mean([c['yaw_swing'] for c in cyc])) if cyc else None,
                   'dx_mean_m': float(np.mean([c['dx'] for c in cyc])) if cyc else None}}
    if task.get('trace'):
        out['v132']['trace'] = {'tilt': tl.round(3).tolist(), 'pitch': pl.round(3).tolist(), 'roll': np.round(roll, 3).tolist(), 'x': np.round(xs, 4).tolist()}
    return out


def tasks(conds, block, n_seeds, offset=0, trace=False):
    T = eval22.tasks([(lbl, z, PATTERN, C.CMD) for lbl, z in conds], block, n_seeds, offset)
    for t in T:
        t['trace'] = trace
    return T


def pool(T, workers, progress=None):
    import multiprocessing as mp
    rows = []
    with mp.get_context('spawn').Pool(workers, maxtasksperchild=40) as p:
        for i, r in enumerate(p.imap_unordered(run, T, chunksize=2)):
            rows.append(r)
            if progress and ((i + 1) % 20 == 0 or i + 1 == len(T)):
                progress(i + 1, len(T))
    return rows


def summarize132(rows):
    """per label: the eval22 summary + forward-pitch / recovery / straightness block."""
    base = eval22.summarize(rows)
    out = {}
    for key, s in base.items():
        lbl = key[0] if isinstance(key, tuple) else str(key).split('|')[0]
        R = [r for r in rows if r['label'] == lbl]
        V = [r['v132'] for r in R]
        ex = [x for v in V for x in v['excursions_14']]
        oc = {}
        for x in ex:
            oc[x['outcome']] = oc.get(x['outcome'], 0) + 1
        done = [r for r in R if r.get('completed')]
        apex = [min(v for v in r['toe_apex_mm'].values() if v is not None) for r in R if r.get('toe_apex_mm') and any(v is not None for v in r['toe_apex_mm'].values())]
        cyc = lambda k, X: float(np.mean([r['v132']['cycles'][k] for r in X if r['v132']['cycles'][k] is not None])) if any(r['v132']['cycles'][k] is not None for r in X) else None  # noqa: E731
        M = [r['matched'] for r in R]
        mex = [x for m in M for x in m['excursions_14']]
        moc = {}
        for x in mex:
            moc[x['outcome']] = moc.get(x['outcome'], 0) + 1
        mdone = [r for r in R if r['matched']['completed']]
        out[lbl] = {'eval22': s, 'n': len(R), 'completed': len(done),
                    'matched': {'completed': len(mdone), 'by_surface': {sf: sum(1 for r in mdone if r['surface'] == sf) for sf in C.C22.SURFACES},
                                'stops': {k: sum(1 for m in M if m['stop'] == k) for k in sorted({m['stop'] for m in M if m['stop']})},
                                'dist_10s_m_med': float(np.median([m['dist_10s_m'] for m in M])),
                                'time_above_s_mean': {k: float(np.mean([m['time_above_s'][k] for m in M])) for k in M[0]['time_above_s']},
                                'est_tilt_max_med': float(np.median([m['est_tilt_max'] for m in M])), 'excursions_14': {'n': len(mex), 'outcomes': moc}},
                    'dist_10s_m_med': float(np.median([r['dist_10s_m'] for r in R])), 'tilt_stops': sum(1 for r in R if r.get('stop') == 'tilt'),
                    'stops': dict(sorted({k: sum(1 for r in R if r.get('stop') == k) for k in {r.get('stop') for r in R if r.get('stop')}}.items())),
                    'by_surface': {sf: {'n': sum(1 for r in R if r['surface'] == sf), 'completed': sum(1 for r in R if r['surface'] == sf and r.get('completed'))} for sf in C.C22.SURFACES},
                    'dist_m_med_all': float(np.median([r['dist_m'] for r in R])), 'dist_m_med_completed': float(np.median([r['dist_m'] for r in done])) if done else None,
                    'toe_apex_worse_foot_mm_med': float(np.median(apex)) if apex else None,
                    'time_above_s_mean': {k: float(np.mean([v['time_above_s'][k] for v in V])) for k in V[0]['time_above_s']},
                    'runs_above_14': sum(1 for v in V if v['time_above_s']['tilt_14'] > 0), 'pitch_mean_med': float(np.median([v['pitch_mean'] for v in V])),
                    'pitch_p95_med': float(np.median([v['pitch_p95'] for v in V])), 'pitch_max_med': float(np.median([v['pitch_max'] for v in V])),
                    'excursions_14': {'n': len(ex), 'outcomes': oc},
                    'straight_completed': {'lat_cm_per_m_med': (float(np.median([r['lat_cm_per_m'] for r in done if r.get('lat_cm_per_m') is not None])) if done else None),
                                           'head_end_abs_med': float(np.median([abs(r['head_end_deg']) for r in done])) if done else None,
                                           'cycle_head_end_abs_mean': cyc('head_end_abs_mean', done) if done else None,
                                           'cycle_lat_end_abs_mean_m': cyc('lat_end_abs_mean_m', done) if done else None,
                                           'cycle_yaw_swing_mean_deg': cyc('yaw_swing_mean_deg', done) if done else None}}
    return out


def rank_key(s, parent=None):
    """user rule (2026-12-08): unassisted completions first (robot-matched view: no estimated 15-deg crossing, then the plain 15-deg Pi
    watchdog as tie-break), then actual forward distance at 10 s (robot-matched; a stop before 10 s keeps the distance reached), then
    straightness (lateral cm/m on completed walks, then end heading). A slow shuffle that stays upright gains nothing from the order."""
    lat = s['straight_completed']['lat_cm_per_m_med']
    head = s['straight_completed']['head_end_abs_med']
    return (-s['matched']['completed'], -s['completed'], -round(s['matched']['dist_10s_m_med'], 3), lat if lat is not None else 99, head if head is not None else 99)


if __name__ == '__main__':
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument('--zip', action='append', required=True, help='label=path.zip')
    ap.add_argument('--block', default='DEV')
    ap.add_argument('--seeds', type=int, default=10)
    ap.add_argument('--workers', type=int, default=2)
    ap.add_argument('--out', required=True)
    ap.add_argument('--trace', action='store_true')
    a = ap.parse_args()
    conds = [tuple(z.split('=', 1)) for z in a.zip]
    T = tasks(conds, a.block, a.seeds, trace=a.trace)
    t0 = time.time()
    rows = pool(T, a.workers, lambda i, n: print(f'{time.strftime("%H:%M:%S")} {i}/{n}', flush=True))
    Path(a.out).write_text(C.dumps({'conds': conds, 'block': a.block, 'seeds': a.seeds, 'rows': rows}))      # rows first
    S = summarize132(rows)
    Path(a.out).write_text(C.dumps({'conds': conds, 'block': a.block, 'seeds': a.seeds, 'minutes': (time.time() - t0) / 60, 'summary': S, 'rows': rows}))
    for k, s in S.items():
        print(k, json.dumps({x: s[x] for x in ('completed', 'n', 'matched', 'dist_10s_m_med', 'stops', 'by_surface', 'dist_m_med_all', 'toe_apex_worse_foot_mm_med', 'pitch_mean_med',
                                                 'pitch_p95_med', 'pitch_max_med', 'time_above_s_mean', 'excursions_14', 'straight_completed')}, default=float))
