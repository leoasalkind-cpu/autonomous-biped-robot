#!/usr/bin/env python3
"""Straight-then-fast evaluation (SIMULATION ONLY, Mac). Rules fixed before any trained checkpoint was evaluated.

SESSION (every attempt) = the evaluation harness of the reports (overnight_20261208/evalc.run19, V19 seq4 session, Pi tilt rule + every Pi
protective stop, 1.839 kg with the converter at its ESTIMATED position): START from standing -> Walk_Forward 10 s -> Stop_and_Stand (frozen
V17 stop) -> hold 3 s -> RESTART Walk_Forward 5 s -> Stop_and_Stand -> hold 2 s. Command v (0.025 m/s unless the speed sweep says otherwise).
Surfaces: parquet (mu 0.40-0.50) and the surface campaign's evaluation rug (ESTIMATE: mu 1.55-1.65, pivot torsion 0.03 m, soft, 3 mm pile).

PATH ERROR: each Walk_Forward segment anchors a straight line at the torso's start position in the commanded direction (the start heading;
the restart re-anchors, as the Pi does). Torso signed sideways distance y from that line every 20 ms tick; mean of y over each gait cycle
(stepping-reference phase wrap); path error = |cycle mean| in cm. Pooled over every gait cycle of every walking segment of every attempt
(attempts that stop contribute their cycles up to the stop) -> median and 95th percentile. Also |y| at the end of the 10 s walk.
SPEED along the line: forward distance / walking time for each completed 10 s walk (includes the Pi ramp) -> median; steady speed 5-10 s.
COUNTS (every attempt counted, denominator = attempts): walk completed (10 s, no stop, >= 10 cm), full session (walk + brake hold +
restart walk + hold), falls (sim fall / broken hardware), watchdog stops by cause (any phase), stalls.

DEV (selection; seeds 29700000.., 8 seeds x v7_cad x parquet + rug = 16 attempts per checkpoint): candidates = every arm's 800k-multiple
checkpoints + final. Per arm: eligible = DEV full sessions >= baseline DEV full sessions - 1; choose the lowest median path error (ties: more
full sessions, then later checkpoint); none eligible -> most full sessions.
HELD (comparison; seeds 29800000.., 40 seeds x 2 placements x 2 surfaces = 80 attempts per surface, identical for every model): baseline +
the three arm picks.
TARGET (user, per surface, vs baseline at 0.025 m/s): median path error <= 50 % of baseline, p95 lower, speed >= 95 % of baseline, full
sessions >= baseline. BEST = the passing arm pick with the lowest pooled median path error.
SPEED (only if a candidate passed): the best candidate on the HELD attempts at 0.035 / 0.050 / 0.065 / 0.080 / 0.100 m/s commands; the fastest command that still
meets the straightness and reliability parts of the target (median path error <= 50 % of baseline's at 0.025, p95 lower, full sessions >=
baseline's at 0.025, each surface) and is faster than the candidate at 0.025. The baseline is also run at that command for reference.
"""
import argparse
import inspect
import json
import math
import multiprocessing as mp
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import ss  # noqa: E402

RES = ss.RES
DEV0, HELD0 = 29700000, 29800000
N_DEV, N_HELD = 8, 40
WORKERS = 9
SPEEDS = (0.035, 0.050, 0.065, 0.080, 0.100)      # widened 16:55: actual speed barely follows the command (probe: 0.025 -> 0.10 = +5-15 % distance)
_RUN = {}


# ------------------------------------------------------------------ one attempt
def _run19_v():
    import evalc as E
    if 'f' not in _RUN:
        src = inspect.getsource(E.run19)
        n = src.count("'v': 0.025") + src.count('env.set_cmd(0.025)')
        assert n == 3, n
        src = src.replace("'v': 0.025", "'v': float(task.get('v', 0.025))").replace('env.set_cmd(0.025)', "env.set_cmd(float(task.get('v', 0.025)))")
        src = src.replace('def run19(task):', 'def run19_v(task):')
        exec(compile(src, 'run19_v', 'exec'), E.__dict__)
        _RUN['f'] = E.__dict__['run19_v']
    return _RUN['f']


def _meter():
    import evalc as E
    import surf as S
    if getattr(E, '_ss_meter', None) is None:
        base = S.meter_class()

        class MeterSS(base):
            REG = []

            def __init__(self, e):
                super().__init__(e)
                self.ph = []
                MeterSS.REG.append(self)

            def tick(self, t):
                super().tick(t)
                try:
                    self.ph.append(float(self.e.phase()) % 1.0)
                except Exception:                                       # noqa: BLE001
                    self.ph.append(None)
        E._ss_meter = MeterSS
    E.Meter = E._ss_meter
    return E._ss_meter


def _segment(M, t_max):
    T = M.T
    t = np.asarray(T['t'], float)
    keep = t <= t_max + 1e-6
    x, y = np.asarray(T['x'], float)[keep], np.asarray(T['y'], float)[keep]
    ph = [p for p, k in zip(M.ph, keep) if k]
    cyc, cur = [], []
    for i in range(len(y)):
        cur.append(y[i])
        if i and ph[i] is not None and ph[i - 1] is not None and ph[i] < ph[i - 1] - 0.5:
            cyc.append(float(np.mean(cur)))
            cur = []
    if ph and ph[0] is None:                                            # no phase: 0.9 s windows
        cyc = [float(np.mean(y[i:i + 45])) for i in range(0, len(y) - 44, 45)]
    tt = t[keep]
    steady = None
    if len(tt) and tt[-1] >= 9.99:
        i5 = int(np.searchsorted(tt, 5.0))
        steady = float((x[-1] - x[i5]) / max(tt[-1] - tt[i5], 1e-9))
    return {'cyc_cm': [100 * abs(c) for c in cyc], 'cyc_signed_cm': [100 * c for c in cyc], 't_end': float(tt[-1]) if len(tt) else 0.0,
            'x_end': float(x[-1]) if len(x) else 0.0, 'y_end': float(y[-1]) if len(y) else 0.0, 'steady_mps': steady,
            'path': [(round(float(a), 4), round(float(b), 4)) for a, b in zip(x[::5], y[::5])]}


def attempt(task):
    import torch as th
    th.set_num_threads(1)
    import surf as S
    import evalc as E
    MS = _meter()
    MS.REG.clear()
    sp = S.PARQUET if task['surface'] == 'parquet' else dict(json.loads((S.RES / 'surface_ranges.json').read_text())['eval_surfaces']['rug'])
    E.mu_for = lambda surface, seed, scale=1.0: scale * S.draw_mu(sp, seed)
    env = E._env19()
    S.apply_surface(env.env, sp)
    row = _run19_v()(dict(task, cond='nominal', mass='1.839', family='v19', set=task['set']))
    walk_ok = bool(row['completed'])
    row['stall'] = bool(walk_ok and row['dist_m'] < S.STALL_DIST_M)
    regs = list(MS.REG)
    segs = [_segment(regs[0], 10.0)] if regs else []
    if len(regs) > 1:
        segs.append(_segment(regs[1], 5.0))
    rs = row.get('restart') or {}
    br = row.get('brake') or {}
    stops = []
    if row.get('stop'):
        stops.append(row['stop'])
    elif br.get('stop_reason'):
        stops.append(br['stop_reason'])
    if rs.get('stop'):
        stops.append(rs['stop'])
    out = {k: task[k] for k in ('label', 'zip', 'seed', 'placement', 'surface', 'v', 'set')}
    out.update({'walk_ok': walk_ok and not row['stall'], 'stall': row['stall'], 'brake_hold_ok': bool(br.get('hold_ok')), 'restart_reached': bool(row.get('restart_reached')),
                'restart_walk_ok': bool(rs.get('walk_completed')), 'restart_hold_ok': bool(rs.get('hold_ok')), 'stops': stops,
                'falls': sum(1 for s in stops if s in ('fell', 'broke')), 'watchdog': [s for s in stops if s not in ('fell', 'broke')],
                'dist_m': row['dist_m'], 'lat_end_m': row['lat_end_m'], 'head_end_deg': row.get('head_end_deg'), 'segs': segs})
    out['session_ok'] = bool(out['walk_ok'] and out['brake_hold_ok'] and out['restart_walk_ok'] and out['restart_hold_ok'] and not stops)
    return out


def pool(T, tag):
    rows = []
    t0 = time.time()
    with mp.get_context('spawn').Pool(WORKERS, maxtasksperchild=30) as p:
        for i, r in enumerate(p.imap_unordered(attempt, T, chunksize=1)):
            rows.append(r)
            if (i + 1) % 40 == 0:
                print(f'{time.strftime("%H:%M:%S")} {tag} {i + 1}/{len(T)} ({time.time() - t0:.0f} s)', flush=True)
    return rows


def tasks(models, seed0, n, placements, v=0.025, set_='DEV', surfaces=('parquet', 'rug')):
    return [{'label': lab, 'zip': z, 'seed': seed0 + i, 'placement': pl, 'surface': s, 'v': v, 'set': set_}
            for lab, z in models for s in surfaces for pl in placements for i in range(n)]


# ------------------------------------------------------------------ summaries
def summ(rows):
    n = len(rows)
    cyc = [c for r in rows for s in r['segs'] for c in s['cyc_cm']]
    sp = [r['segs'][0]['x_end'] / 10.0 for r in rows if r['walk_ok'] and r['segs']]
    st = [r['segs'][0]['steady_mps'] for r in rows if r['walk_ok'] and r['segs'] and r['segs'][0]['steady_mps'] is not None]
    wd = {}
    for r in rows:
        for s in r['watchdog']:
            wd[s] = wd.get(s, 0) + 1
    yend = [abs(r['segs'][0]['y_end']) * 100 for r in rows if r['walk_ok'] and r['segs']]
    return {'n': n, 'walk_ok': sum(r['walk_ok'] for r in rows), 'session_ok': sum(r['session_ok'] for r in rows), 'falls': sum(r['falls'] for r in rows),
            'watchdog': wd, 'watchdog_n': sum(wd.values()), 'stalls': sum(r['stall'] for r in rows),
            'brake_ok': sum(r['brake_hold_ok'] for r in rows), 'restart_ok': sum(r['restart_walk_ok'] for r in rows),
            'path_med_cm': float(np.median(cyc)) if cyc else None, 'path_p95_cm': float(np.percentile(cyc, 95)) if cyc else None, 'n_cycles': len(cyc),
            'end_abs_med_cm': float(np.median(yend)) if yend else None, 'speed_mps': float(np.median(sp)) if sp else None,
            'steady_mps': float(np.median(st)) if st else None}


def by(rows, **k):
    return [r for r in rows if all(r[a] == b for a, b in k.items())]


def target(c, b):
    """per surface: candidate summary c vs baseline summary b -> (pass, reasons)"""
    why = []
    if not (c['path_med_cm'] <= 0.5 * b['path_med_cm']):
        why.append(f"median path error {c['path_med_cm']:.2f} > 50 % of {b['path_med_cm']:.2f} cm")
    if not (c['path_p95_cm'] < b['path_p95_cm']):
        why.append(f"p95 {c['path_p95_cm']:.2f} not < {b['path_p95_cm']:.2f} cm")
    if c.get('speed_mps') is None or c['speed_mps'] < 0.95 * b['speed_mps']:
        why.append(f"speed {c.get('speed_mps') or 0:.4f} < 95 % of {b['speed_mps']:.4f} m/s")
    if c['session_ok'] < b['session_ok']:
        why.append(f"full sessions {c['session_ok']} < {b['session_ok']}")
    return not why, why


def speed_ok(c, b):
    why = []
    if not (c['path_med_cm'] <= 0.5 * b['path_med_cm']):
        why.append(f"median path error {c['path_med_cm']:.2f} > 50 % of baseline {b['path_med_cm']:.2f}")
    if not (c['path_p95_cm'] < b['path_p95_cm']):
        why.append(f"p95 {c['path_p95_cm']:.2f} not < {b['path_p95_cm']:.2f}")
    if c['session_ok'] < b['session_ok']:
        why.append(f"full sessions {c['session_ok']} < {b['session_ok']}")
    return not why, why


# ------------------------------------------------------------------ main
def checkpoints():
    out = []
    for arm in ss.ARMS:
        run = ss.RUNS / arm
        ck = sorted((run / 'checkpoints').glob('ss_*k.zip'), key=lambda p: int(p.stem.split('_')[1][:-1]))
        sel = [p for p in ck if int(p.stem.split('_')[1][:-1]) % 800 == 0]
        sel += sorted((run / 'final').glob('ss_final_*k.zip'))
        out += [(f'{arm}@{p.stem}', str(p)) for p in sel]
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--stage', default='all', choices=['all', 'dev', 'held', 'speed', 'report'])
    a = ap.parse_args()
    RES.mkdir(exist_ok=True)
    st_f = RES / 'eval_state.json'
    ST = json.loads(st_f.read_text()) if st_f.exists() else {}
    save = lambda: st_f.write_text(ss.dumps(ST))  # noqa: E731
    base = (ss.BASE_LABEL, str(ss.BASE) + '.zip')
    if a.stage in ('all', 'dev') and 'dev' not in ST:
        C = checkpoints()
        rows = pool(tasks([base] + C, DEV0, N_DEV, ('v7_cad',), set_='DEV'), 'DEV')
        (RES / 'dev_rows.json').write_text(ss.dumps(rows))
        S = {lab: summ(by(rows, label=lab)) for lab, _ in [base] + C}
        b = S[ss.BASE_LABEL]
        pick = {}
        for arm in ss.ARMS:
            cand = [(lab, z) for lab, z in C if lab.startswith(arm + '@')]
            el = [(lab, z) for lab, z in cand if S[lab]['session_ok'] >= b['session_ok'] - 1 and S[lab]['path_med_cm'] is not None]
            if el:
                lab, z = min(el, key=lambda q: (S[q[0]]['path_med_cm'], -S[q[0]]['session_ok'], -cand.index(q)))
                why = 'eligible (DEV full sessions >= baseline - 1), lowest median path error'
            elif cand:
                lab, z = max(cand, key=lambda q: (S[q[0]]['session_ok'], -(S[q[0]]['path_med_cm'] or 99)))
                why = 'none eligible: most DEV full sessions'
            else:
                continue
            pick[arm] = {'label': lab, 'zip': z, 'why': why}
        ST['dev'] = {'summary': S, 'pick': pick, 'at': time.strftime('%H:%M:%S')}
        save()
    if a.stage in ('all', 'held') and 'held' not in ST:
        models = [base] + [(p['label'], p['zip']) for p in ST['dev']['pick'].values()]
        rows = pool(tasks(models, HELD0, N_HELD, ('v7_shell', 'v7_cad'), set_='HELD'), 'HELD')
        (RES / 'held_rows.json').write_text(ss.dumps(rows))
        S = {lab: {s: summ(by(rows, label=lab, surface=s)) for s in ('parquet', 'rug')} for lab, _ in models}
        res, best = {}, None
        for arm, p in ST['dev']['pick'].items():
            per = {s: target(S[p['label']][s], S[ss.BASE_LABEL][s]) for s in ('parquet', 'rug')}
            ok = all(v[0] for v in per.values())
            res[arm] = {'label': p['label'], 'pass': ok, 'why': {s: v[1] for s, v in per.items()}}
            pooled = summ(by(rows, label=p['label']))
            if ok and (best is None or pooled['path_med_cm'] < best[1]):
                best = (arm, pooled['path_med_cm'])
        ST['held'] = {'summary': S, 'target': res, 'best': best[0] if best else None, 'at': time.strftime('%H:%M:%S')}
        save()
    if a.stage in ('all', 'speed') and 'speed' not in ST:
        bst = ST['held']['best']
        if bst is None:
            ST['speed'] = {'ran': False, 'why': 'no candidate met the straightness / reliability / speed target; speed not increased'}
        else:
            p = ST['dev']['pick'][bst]
            rows = pool([dict(t, v=v) for v in SPEEDS for t in tasks([(p['label'], p['zip'])], HELD0, N_HELD, ('v7_shell', 'v7_cad'), set_='SPEED')], 'SPEED')
            (RES / 'speed_rows.json').write_text(ss.dumps(rows))
            B = ST['held']['summary'][ss.BASE_LABEL]
            tab, fastest = {}, None
            for v in SPEEDS:
                Sv = {s: summ(by(rows, v=v, surface=s)) for s in ('parquet', 'rug')}
                chk = {s: speed_ok(Sv[s], B[s]) for s in ('parquet', 'rug')}
                ok = all(c[0] for c in chk.values())
                tab[f'{v:.3f}'] = {'summary': Sv, 'pass': ok, 'why': {s: c[1] for s, c in chk.items()}}
                if ok:
                    fastest = v
            ST['speed'] = {'ran': True, 'candidate': p['label'], 'table': tab, 'fastest_passing': fastest}
            save()
            if fastest is not None:
                rb = pool(tasks([base], HELD0, N_HELD, ('v7_shell', 'v7_cad'), set_='SPEED_BASE', v=fastest), 'BASE@fastest')
                (RES / 'speed_base_rows.json').write_text(ss.dumps(rb))
                ST['speed']['baseline_at_fastest'] = {s: summ(by(rb, surface=s)) for s in ('parquet', 'rug')}
        save()
    report(ST)


# ------------------------------------------------------------------ overlay + report
def overlay(ST):
    """top-down overlay (PIL): baseline vs candidate (and the candidate at the fastest passing command), every held-out first Walk_Forward
    segment, one panel per surface, IDENTICAL scale in every panel. Sideways is drawn 4x the forward scale (stated on the image)."""
    from PIL import Image, ImageDraw, ImageFont
    rows = json.loads((RES / 'held_rows.json').read_text())
    pick = ST['dev']['pick']
    best = ST['held']['best'] or min(pick, key=lambda k: summ(by(rows, label=pick[k]['label']))['path_med_cm'])
    lab_c = pick[best]['label']
    series = [(f'{ss.BASE_LABEL} (baseline) @0.025', by(rows, label=ss.BASE_LABEL), (120, 120, 120)), (f'{lab_c} @0.025', by(rows, label=lab_c), (209, 73, 91))]
    sp = ST.get('speed') or {}
    if sp.get('fastest_passing'):
        srows = json.loads((RES / 'speed_rows.json').read_text())
        series.append((f"{lab_c} @{sp['fastest_passing']:.3f}", by(srows, v=sp['fastest_passing']), (42, 157, 143)))

    def F(sz):
        for f in ('/System/Library/Fonts/Supplemental/Arial.ttf', '/System/Library/Fonts/Helvetica.ttc'):
            try:
                return ImageFont.truetype(f, sz)
            except OSError:
                pass
        return ImageFont.load_default()
    W, H, PW = 1800, 1150, 860
    img = Image.new('RGB', (W, H), 'white')
    g = ImageDraw.Draw(img)
    g.text((30, 18), 'Top-down overlay: every held-out attempt, first Walk_Forward segment (10 s). Same scale in both panels; sideways drawn 4x the forward scale.', font=F(22), fill=(20, 20, 20))
    fwd_m, side_cm = 1.3, 25.0
    py0, ph = 90, 960
    sy = ph / fwd_m                                    # px per m forward
    sx = 4 * sy / 100                                  # px per cm sideways (4x)
    for k, s in enumerate(('parquet', 'rug')):
        x0 = 30 + k * (PW + 40)
        cx = x0 + PW / 2
        g.rectangle([x0, py0, x0 + PW, py0 + ph], outline=(210, 210, 210))
        for c in range(-25, 26, 5):
            X = cx - c * sx                                # + = left of the start line = image left (robot walks up the image)
            if x0 <= X <= x0 + PW:
                g.line([X, py0, X, py0 + ph], fill=(236, 236, 236) if c else (27, 158, 75), width=1 if c else 3)
                g.text((X, py0 + ph + 6), f'{c:+d}' if c else '0', font=F(15), fill=(90, 90, 90), anchor='ma')
        for m10 in range(0, 13):
            Y = py0 + ph - m10 / 10 * sy
            g.line([x0, Y, x0 + 10, Y], fill=(90, 90, 90))
            if m10 % 2 == 0:
                g.text((x0 + 14, Y), f'{m10 / 10:.1f} m', font=F(15), fill=(90, 90, 90), anchor='lm')
        g.text((x0 + 8, py0 - 30), f'{s}', font=F(22), fill=(20, 20, 20))
        g.text((cx, py0 + ph + 28), 'sideways from the start line (cm; + = LEFT, drawn on the left)', font=F(15), fill=(90, 90, 90), anchor='ma')
        for name, R, col in series:
            for r in by(R, surface=s):
                if not r['segs'] or len(r['segs'][0]['path']) < 2:
                    continue
                pts = [(cx - 100 * y * sx, py0 + ph - x * sy) for x, y in r['segs'][0]['path']]
                g.line(pts, fill=col, width=1)
                g.ellipse([pts[-1][0] - 3, pts[-1][1] - 3, pts[-1][0] + 3, pts[-1][1] + 3], fill=col)
            Sm = summ(by(R, surface=s))
            j = series.index((name, R, col))
            g.text((x0 + 14, py0 + 12 + 24 * j), f"{name}: path error med {Sm['path_med_cm']:.2f} / p95 {Sm['path_p95_cm']:.2f} cm, full sessions {Sm['session_ok']}/{Sm['n']}",
                   font=F(15), fill=col)
    f = RES / 'overlay_topdown.png'
    img.save(f)
    return [f]


def audit_section():
    f = RES / 'audit_rows.json'
    if not f.exists():
        return []
    R = json.loads(f.read_text())

    def grp(r):
        p11, t, m, fct = r['pen11'], r['r9_tick_paid_sum'], r['r9_tick_max'], r['hw_factor_mean']
        return {'speed: progress paid (quality, capped at the command)': t['progress'] * fct,
                'drift: R9 straight quality, lost vs max': (t['straight'] - m['straight']) * fct,
                'drift: straight_b (stride-avg lateral + heading)': p11['straight'],
                'balance: pitch / sustain / rate / still': sum(r['pen14'].values()),
                'balance: stop penalty + stop charge + balance stop': r['stop_pen'] + p11['stop_charge'] + r['bal_stop'],
                'gait: steps + startup + lift credit': t['steps'] + t['startup'] + sum(r['v16_pay'].values()),
                'gait: clearance / width / lean / V16 penalties': p11['clear'] + p11['width'] + p11['lean'] + p11['stance'] + sum(r['v16_pen'].values()),
                'TOTAL episode reward': r['R_total']}
    C = [r for r in R if not r['stop']]
    Sx = [r for r in R if r['stop']]
    L = ['## Reward audit of the baseline (its own training env, 1.839 kg, parquet + rug, 0.025 and 0.05 m/s, 64 episodes)', '',
         f'| term | mean per completed walk (n={len(C)}) | mean per stopped walk (n={len(Sx)}) |', '|---|---|---|']
    for k in grp(R[0]):
        L.append(f"| {k} | {np.mean([grp(r)[k] for r in C]):.1f} | {np.mean([grp(r)[k] for r in Sx]):.1f} |")
    x = np.array([r['cyc_abs_mean_cm'] for r in C])
    sl = [np.polyfit(x, np.array([grp(r)[k] / r['n_cycles'] for r in C]), 1)[0] for k in ('drift: straight_b (stride-avg lateral + heading)', 'drift: R9 straight quality, lost vs max')]
    L += ['', f"Marginal pull of the EXISTING drift terms: {sl[0]:.2f} (straight_b) + {sl[1]:.2f} (R9 straight) reward per cm of gait-cycle offset per cycle - both are "
          f"saturated (squared costs capped at 1; mean R9 straight quality {np.mean([r['q_mean']['straight'] for r in R]):.2f}), so drifting further costs almost nothing. "
          f"Progress quality averages {np.mean([r['q_mean']['progress'] for r in R]):.2f} (capped at the command): there is no reward for walking faster. Stops dominate balance.",
          f"New drift cost per cm per cycle: {json.loads((RES / 'arms.json').read_text())['w_drift']}.", '']
    return L


def dev_section(ST):
    D = ST.get('dev')
    if not D:
        return []
    S = D['summary']
    L = ['## DEV selection (16 attempts per checkpoint: 8 seeds x parquet + rug, v7_cad)', '', '| checkpoint | full sessions | falls | watchdog | path median / p95 (cm) | speed (m/s) |', '|---|---|---|---|---|---|']
    for k, x in S.items():
        L.append(f"| {k} | {x['session_ok']}/{x['n']} | {x['falls']} | {x['watchdog_n']} | {(x['path_med_cm'] or 0):.2f} / {(x['path_p95_cm'] or 0):.2f} | {(x['speed_mps'] or 0):.4f} |")
    L += [''] + [f"- **{a}** -> {p['label']} ({p['why']})" for a, p in D['pick'].items()] + ['']
    return L


def report(ST):
    L = ['# Straight-then-fast campaign 2026-12-09 (SIMULATION ONLY)', '', f'Generated {time.strftime("%Y-%m-%d %H:%M")}. Code: `experiments/straight_speed_20261209/`.', '',
         f'**Baseline (frozen, deployed):** {ss.BASE_LABEL} = `{ss.BASE}.zip` sha256 `{ss.BASE_SHA}`.', '']
    L += audit_section() + dev_section(ST)
    if 'held' not in ST:
        L.append('Evaluation incomplete: ' + ', '.join(k for k in ('dev', 'held', 'speed') if k not in ST) + ' missing.')
        (HERE / 'REPORT_SS.md').write_text('\n'.join(L) + '\n')
        return
    S = ST['held']['summary']
    L += ['## Held-out comparison (identical starts; 80 attempts per surface per model; every attempt counted)', '',
          '| model | surface | full sessions | walks completed | falls | watchdog stops (cause) | stalls | path error median / p95 (cm) | end-of-walk abs sideways median (cm) | speed along line (m/s, 10 s walk) | steady 5-10 s (m/s) | target |',
          '|---|---|---|---|---|---|---|---|---|---|---|---|']
    for lab in S:
        arm = next((k for k, p in ST['dev']['pick'].items() if p['label'] == lab), None)
        for s in ('parquet', 'rug'):
            x = S[lab][s]
            tg = '' if arm is None else ('PASS' if not ST['held']['target'][arm]['why'][s] else 'fail: ' + '; '.join(ST['held']['target'][arm]['why'][s]))
            L.append(f"| {lab} | {s} | {x['session_ok']}/{x['n']} | {x['walk_ok']}/{x['n']} | {x['falls']} | {x['watchdog_n']} ({', '.join(f'{k} {v}' for k, v in x['watchdog'].items()) or 'none'}) | {x['stalls']} | "
                     f"{x['path_med_cm']:.2f} / {x['path_p95_cm']:.2f} | {x['end_abs_med_cm']:.1f} | {x['speed_mps']:.4f} | {x['steady_mps'] or float('nan'):.4f} | {tg} |")
    L += ['', f"**Best candidate:** {ST['held']['best'] or 'none met the target'}", '']
    sp = ST.get('speed') or {}
    if sp.get('ran'):
        L += ['## Speed sweep (best candidate, same held-out attempts)', '', '| command (m/s) | surface | full sessions | falls | watchdog | path median / p95 (cm) | speed (m/s) | meets straightness + reliability |', '|---|---|---|---|---|---|---|---|']
        for v, t in sp['table'].items():
            for s in ('parquet', 'rug'):
                x = t['summary'][s]
                L.append(f"| {v} | {s} | {x['session_ok']}/{x['n']} | {x['falls']} | {x['watchdog_n']} | {x['path_med_cm']:.2f} / {x['path_p95_cm']:.2f} | {x['speed_mps'] or 0:.4f} | {'yes' if not t['why'][s] else '; '.join(t['why'][s])} |")
        L += ['', f"Fastest passing command: {sp['fastest_passing']}"]
    elif sp:
        L += ['## Speed', '', sp.get('why', '')]
    try:
        figs = overlay(ST)
        L += ['', '## Overlay', ''] + [f'![overlay]({f.relative_to(HERE)})' for f in figs]
    except Exception as ex:                                             # noqa: BLE001
        L += ['', f'(overlay failed: {ex})']
    (HERE / 'REPORT_SS.md').write_text('\n'.join(L) + '\n')


if __name__ == '__main__':
    main()
