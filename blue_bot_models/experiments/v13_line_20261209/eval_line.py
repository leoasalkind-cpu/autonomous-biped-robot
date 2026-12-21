#!/usr/bin/env python3
"""V13 line campaign evaluation (SIMULATION ONLY). Harness = the overnight/campaign V13 harness (evalc.run13: eval22 env, V13 stepping
pattern, 30 s walk (line.EVAL_S) at 0.025 m/s from the Pi ramp start, every Pi protection + the Pi floor tilt rule, 1.839 kg with the converter at its
ESTIMATED position, both cover placements) on two surfaces: parquet (mu 0.40-0.50) and the surface campaign's evaluation rug (ESTIMATE).

Path error = |sideways distance of the torso from the start line| sampled at every gait-cycle end after 1 s (the black dot vs the green line,
same phase of the step each time, so the normal sway does not count), pooled over all walks of a model on a surface -> median and p95 (cm).
Every attempt counts: completions, falls (sim fall / broken hardware), Pi watchdog stops by cause. Speed = forward distance at 30 s / 30 s on
completed walks.

DEV (seeds 30100000.., 8 x 2 placements x 2 surfaces = 32 walks): baseline + every 800k checkpoint + final of each arm. Pick per arm (fixed
before results): completions >= baseline - 1 AND time above 13 deg (est) <= baseline, then the lowest pooled median path slope.
HELD (seeds 30200000.., 30 x 2 x 2 = 120 walks): baseline vs the two picks. Target per surface: median path error <= 50 % of baseline, p95
lower, speed >= 95 % of baseline, completions >= baseline. Writes results/dev_rows.json, held_rows.json, eval_state.json, REPORT_LINE.md."""
import json
import multiprocessing as mp
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import line as L  # noqa: E402

N_DEV, N_HELD, WORKERS = 8, 30, 10
SURFS = ('parquet', 'rug')


def surf_spec(name):
    import surf as S
    if name == 'parquet':
        return S.PARQUET
    return dict(json.loads((S.RES / 'surface_ranges.json').read_text())['eval_surfaces']['rug'], name='rug')


def walk(task):
    import torch as th
    th.set_num_threads(1)
    import evalc as E
    import surf as S
    if not getattr(E, '_line_meter', False):
        Base = E.Meter

        class MeterL(Base):
            last = None

            def __init__(self, e):
                Base.__init__(self, e)
                MeterL.last = self
        E.Meter = MeterL
        E._line_meter = True
    E.WALK_S = L.EVAL_S
    s = surf_spec(task['surface'])
    E._env13().epi['pi']['walk_ticks'] = int(round(L.EVAL_S / 0.02)) + 50     # the eval env's own episode end comes after the walk
    E.mu_for = lambda surface, seed, scale=1.0: scale * S.draw_mu(s, seed)
    env = E._env13()
    S.apply_surface(env.env, s)
    row = E.run13(task)
    M = E.Meter.last
    row['cyc_abs_cm'] = [100.0 * float(v) for v in M.cyc_y]
    import math
    t, x, y = (np.asarray(M.T[k]) for k in ('t', 'x', 'y'))
    sel = t > 2.0
    row['slope_deg'] = abs(math.degrees(math.atan(np.polyfit(x[sel], y[sel], 1)[0]))) if sel.sum() > 50 and np.ptp(x[sel]) > 0.05 else None
    row['speed_mps'] = row['dist_m'] / E.WALK_S if row['completed'] else None
    return row


def tasks(models, seed0, n):
    import evalc as E
    return [{'label': lab, 'zip': z, 'family': 'v13', 'seed': seed0 + i, 'surface': sf, 'placement': pl, 'cond': 'nominal', 'set': 'X', 'mass': '1.839'}
            for lab, z in models for sf in SURFS for pl in E.PLACEMENTS for i in range(n)]


def run(T):
    out = []
    with mp.get_context('spawn').Pool(WORKERS, maxtasksperchild=40) as p:
        for i, r in enumerate(p.imap_unordered(walk, T, chunksize=1)):
            out.append(r)
            if (i + 1) % 100 == 0:
                print(f'{time.strftime("%H:%M:%S")} {i + 1}/{len(T)}', flush=True)
    return out


def summ(rows):
    S = {}
    for sf in SURFS:
        R = [r for r in rows if r['surface'] == sf]
        if not R:
            continue
        cyc = [v for r in R for v in r['cyc_abs_cm']]
        sp = [r['speed_mps'] for r in R if r['speed_mps'] is not None]
        wd = {}
        for r in R:
            if r['stop'] and r['stop_class'] != 'sim fall / broken':
                wd[str(r['stop'])] = wd.get(str(r['stop']), 0) + 1
        S[sf] = {'n': len(R), 'completed': sum(r['completed'] for r in R), 'falls': sum(1 for r in R if r['stop_class'] == 'sim fall / broken'),
                 'watchdog': sum(wd.values()), 'watchdog_by_cause': wd,
                 'path_med_cm': float(np.median(cyc)) if cyc else None, 'path_p95_cm': float(np.percentile(cyc, 95)) if cyc else None,
                 'end_abs_med_cm': float(np.median([100 * abs(r['lat_end_m']) for r in R])),
                 'dist_med_m': float(np.median([r['dist_m'] for r in R])), 'speed_mps': float(np.mean(sp)) if sp else None,
                 'above13_s_mean': float(np.mean([r['above_s']['adj_13'] for r in R])),
                 'walks_above13': sum(1 for r in R if r['above_s']['adj_13'] > 0),
                 'pitch_adj_max_med': float(np.median([r['pitch_adj']['max'] for r in R if r['pitch_adj']['max'] is not None])),
                 'slope_med_deg': float(np.median([r['slope_deg'] for r in R if r.get('slope_deg') is not None] or [float('nan')])),
                 'slope_p95_deg': float(np.percentile([r['slope_deg'] for r in R if r.get('slope_deg') is not None] or [float('nan')], 95)),
                 'head_end_abs_med_deg': float(np.median([abs(r['head_end_deg'] or 0) for r in R]))}
    cyc = [v for r in rows for v in r['cyc_abs_cm']]
    sl = [r['slope_deg'] for r in rows if r.get('slope_deg') is not None]
    S['pooled'] = {'n': len(rows), 'completed': sum(r['completed'] for r in rows), 'path_med_cm': float(np.median(cyc)) if cyc else None,
                   'slope_med_deg': float(np.median(sl)) if sl else None, 'above13_s_mean': float(np.mean([r['above_s']['adj_13'] for r in rows])),
                   'path_p95_cm': float(np.percentile(cyc, 95)) if cyc else None}
    return S


def ckpts(arm):
    run = L.RUNS / arm
    out = []
    for z in sorted((run / 'checkpoints').glob('ln_*k.zip'), key=lambda p: int(p.stem.split('_')[1][:-1])):
        k = int(z.stem.split('_')[1][:-1])
        if k % 800 == 0:
            out.append((f'{arm}@{k}k', str(z)))
    out += [(f'{arm}@final_{z.stem.split("_")[-1]}', str(z)) for z in (run / 'final').glob('ln_final_*k.zip')]
    return out


def target(b, c):
    out = {}
    for sf in SURFS:
        B, C = b[sf], c[sf]
        chk = {'median path error <= 50 % of baseline': C['path_med_cm'] <= 0.5 * B['path_med_cm'],
               'p95 path error lower': C['path_p95_cm'] < B['path_p95_cm'],
               'speed >= 95 % of baseline': (C['speed_mps'] or 0) >= 0.95 * (B['speed_mps'] or 0),
               'completions >= baseline': C['completed'] >= B['completed'],
               'path slope median lower': C['slope_med_deg'] < B['slope_med_deg'],
               'time above 13 deg (est) <= baseline': C['above13_s_mean'] <= B['above13_s_mean']}
        out[sf] = {'checks': chk, 'pass': all(chk.values())}
    out['pass'] = all(out[sf]['pass'] for sf in SURFS)
    return out


def fmt(x, d=1):
    return '-' if x is None else f'{x:.{d}f}'


def report(st):
    base = L.PARENT_LABEL
    lines = ['# V13 line-keeping campaign - report (SIMULATION ONLY)', '',
             f'Generated {time.strftime("%Y-%m-%d %H:%M")}. 30 s walks (training and evaluation). Parent {base} (frozen, sha256 {L.PARENT_SHA[:12]}...). Training: the parent\'s own V13 env, '
             '1.839 kg (converter position ESTIMATED), 55/15/30 % parquet/medium/rug (ESTIMATES), 2 h per arm in parallel. Line terms in line.py.',
             f'Weights: {json.dumps(L.weights())}', '',
             '## Training (last logged window of 300 episodes, mixed surfaces)', '',
             '| arm | steps | completed | cycle drift cm | end abs lat cm | dist m (30 s) |', '|---|---|---|---|---|---|']
    for arm in L.ACTIVE:
        f = L.RUNS / arm / 'train_state.json'
        if f.exists():
            H = json.loads(f.read_text())['history']
            if H:
                h0, h = H[0], H[-1]
                lines.append(f"| {arm} | {h['steps']} | {h0['completed']:.2f} -> {h['completed']:.2f} | {fmt(h0['cyc_cm_mean'], 2)} -> {fmt(h['cyc_cm_mean'], 2)} | "
                             f"{h0['lat_end_abs_cm']:.1f} -> {h['lat_end_abs_cm']:.1f} | {h0['dist_m_mean']:.2f} -> {h['dist_m_mean']:.2f} |")
    lines += ['', '## DEV selection (32 walks per checkpoint: 8 seeds x 2 placements x parquet + rug)', '',
              '| model | completed /32 | path median cm | path p95 cm | slope median deg | time >13 deg est s/walk |', '|---|---|---|---|---|---|']
    for lab, s in st['dev'].items():
        P = s['pooled']
        lines.append(f"| {lab} | {P['completed']} | {fmt(P['path_med_cm'], 2)} | {fmt(P['path_p95_cm'], 2)} | {fmt(P['slope_med_deg'], 2)} | {fmt(P['above13_s_mean'], 2)} |")
    lines += ['', f"Picks: {json.dumps(st['picks'])}", '']
    if 'held' in st:
        lines += ['## HELD comparison (60 walks per surface per model: 30 seeds x 2 placements; every attempt counted)', '',
                  '| model | surface | completed | falls | watchdog (cause) | path median cm | path p95 cm | slope median deg | slope p95 deg | end abs cm (median) | dist 30 s m | speed m/s | time >13 deg est s/walk | walks >13 deg | peak est pitch median deg |',
                  '|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|']
        for lab, s in st['held'].items():
            for sf in SURFS:
                x = s[sf]
                lines.append(f"| {lab} | {sf} | {x['completed']}/{x['n']} | {x['falls']} | {x['watchdog']} {json.dumps(x['watchdog_by_cause']) if x['watchdog'] else ''} | "
                             f"{fmt(x['path_med_cm'], 2)} | {fmt(x['path_p95_cm'], 2)} | {fmt(x['slope_med_deg'], 2)} | {fmt(x['slope_p95_deg'], 2)} | {fmt(x['end_abs_med_cm'])} | {fmt(x['dist_med_m'], 3)} | {fmt(x['speed_mps'], 4)} | {fmt(x['above13_s_mean'], 2)} | {x['walks_above13']}/{x['n']} | {fmt(x['pitch_adj_max_med'])} |")
        lines += ['', '## Target (per surface: median path error <= 50 % of baseline, p95 lower, speed >= 95 %, completions >= baseline, slope lower, time above 13 deg (est) <= baseline)', '']
        for lab, t in st['targets'].items():
            lines.append(f"- **{lab}**: {'PASS' if t['pass'] else 'not met'} - " + '; '.join(
                f"{sf}: " + ', '.join(f"{k} {'yes' if v else 'NO'}" for k, v in t[sf]['checks'].items()) for sf in SURFS))
        lines += ['', f"Best candidate: {st.get('best') or 'none passes the full target'}", '']
    lines += ['Checkpoint files: runs/<arm>/checkpoints/ln_<k>k.zip (+ _vecnormalize.pkl); final in runs/<arm>/final/. Simulation only: no Pi export, no deployment.']
    (HERE / 'REPORT_LINE.md').write_text('\n'.join(lines) + '\n')


def main():
    sf = L.RES / 'eval_state.json'
    st = json.loads(sf.read_text()) if sf.exists() else {}
    base = [(L.PARENT_LABEL, str(L.PARENT) + '.zip')]
    if 'dev' not in st:
        models = base + [m for arm in L.ACTIVE for m in ckpts(arm)]
        rows = run(tasks(models, L.SEEDS['DEV'], N_DEV))
        (L.RES / 'dev_rows.json').write_text(L.dumps(rows))
        st['dev'] = {lab: summ([r for r in rows if r['label'] == lab]) for lab, _ in models}
        st['dev_models'] = dict(models)
        b = st['dev'][L.PARENT_LABEL]['pooled']
        picks = {}
        for arm in L.ACTIVE:
            C = [(lab, s['pooled']) for lab, s in st['dev'].items() if lab.startswith(arm + '@') and s['pooled']['completed'] >= b['completed'] - 1
                 and s['pooled']['above13_s_mean'] <= b['above13_s_mean']]
            if C:
                picks[arm] = min(C, key=lambda x: x[1]['slope_med_deg'])[0]
        st['picks'] = picks
        sf.write_text(L.dumps(st))
        report(st)
    if 'held' not in st:
        models = base + [(lab, st['dev_models'][lab]) for lab in st['picks'].values()]
        rows = run(tasks(models, L.SEEDS['HELD'], N_HELD))
        (L.RES / 'held_rows.json').write_text(L.dumps(rows))
        st['held'] = {lab: summ([r for r in rows if r['label'] == lab]) for lab, _ in models}
        st['targets'] = {lab: target(st['held'][L.PARENT_LABEL], st['held'][lab]) for lab, _ in models[1:]}
        ok = [lab for lab, t in st['targets'].items() if t['pass']]
        st['best'] = min(ok, key=lambda lab: st['held'][lab]['pooled']['path_med_cm']) if ok else None
        st['best_zip'] = st['dev_models'].get(st['best']) if st['best'] else None
        sf.write_text(L.dumps(st))
    report(st)
    print('eval done', json.dumps({'picks': st['picks'], 'best': st.get('best')}), flush=True)


if __name__ == '__main__':
    main()
