#!/usr/bin/env python3
"""Heading-trim test (SIMULATION ONLY), user 12-10 ~00:00: "if you turn the IMU by the angle does the walking improve with respect to the
green line?" The Pi anchors the heading target to the FIRST yaw reading, so a constant IMU rotation cancels out; the equivalent that does
act is an offset on the heading target after anchoring (aim the nose by -theta). In sim: env.command.heading_target += trim right after
reset (the policy's heading-error input and the 20 deg heading stop both follow it; the green line stays the start heading, line meter).
Pass 1: trim 0 -> each walk's signed travel angle theta (fit of y on x after 2 s, + = left).
Pass 2: 'oracle' trim = -theta of the SAME walk; 'calibrated' trim = -theta measured on the OTHER cover placement of the same seed + surface
(the same simulated robot build: "measure once, apply").
HELD starts 30200000.., 30 x 2 placements x parquet + rug, 30 s walks, eval_line harness. Writes results/trim_rows.json, REPORT_TRIM.md."""
import json
import math
import multiprocessing as mp
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import line as L  # noqa: E402

MODELS = [('v13_cl_str_4000k', str(L.PARENT) + '.zip'),
          ('v13_line30p_slope@final_6258k', str(L.RUNS / 'v13_line30p_slope/final/ln_final_6258k.zip'))]
N, WORKERS = 30, 10
_T = [0.0]


def walk_trim(task):
    import eval_line as EL
    import evalc as E
    EL.walk.__globals__  # noqa: B018
    env = E._env13()
    if not hasattr(env, '_trim_wrapped'):
        orig = env.reset

        def r(*a, **k):
            o, i = orig(*a, **k)
            env.env.command.heading_target = env.env.command.heading_target + math.radians(_T[0])
            return o, i
        env.reset = r
        env._trim_wrapped = True
    _T[0] = float(task['trim_deg'])
    row = EL.walk(task)
    M = E.Meter.last
    t, x, y = (np.asarray(M.T[k]) for k in ('t', 'x', 'y'))
    sel = t > 2.0
    row['slope_signed_deg'] = math.degrees(math.atan(np.polyfit(x[sel], y[sel], 1)[0])) if sel.sum() > 50 and np.ptp(x[sel]) > 0.05 else None
    row['trim_deg'] = task['trim_deg']
    row['kind'] = task['kind']
    row['cyc_abs_cm'] = row.get('cyc_abs_cm') or []
    return row


def run(T):
    out = []
    with mp.get_context('spawn').Pool(WORKERS, maxtasksperchild=40) as p:
        for i, r in enumerate(p.imap_unordered(walk_trim, T, chunksize=1)):
            out.append(r)
            if (i + 1) % 100 == 0:
                print(f'{time.strftime("%H:%M:%S")} {i + 1}/{len(T)}', flush=True)
    return out


def base_tasks():
    import evalc as E
    return [{'label': lab, 'zip': z, 'family': 'v13', 'seed': L.SEEDS['HELD'] + i, 'surface': sf, 'placement': pl, 'cond': 'nominal', 'set': 'X',
             'mass': '1.839', 'trim_deg': 0.0, 'kind': 'none'} for lab, z in MODELS for sf in ('parquet', 'rug') for pl in E.PLACEMENTS for i in range(N)]


def summ(R):
    sl = [abs(r['slope_signed_deg']) for r in R if r.get('slope_signed_deg') is not None]
    cyc = [v for r in R for v in r['cyc_abs_cm']]
    sp = [r['speed_mps'] for r in R if r.get('speed_mps') is not None]
    wd = {}
    for r in R:
        if r['stop']:
            wd[str(r['stop'])] = wd.get(str(r['stop']), 0) + 1
    return {'n': len(R), 'completed': sum(r['completed'] for r in R), 'slope_abs_med': float(np.median(sl)) if sl else None,
            'slope_abs_p90': float(np.percentile(sl, 90)) if sl else None, 'within2deg': sum(1 for v in sl if v <= 2.0), 'n_sl': len(sl),
            'path_med_cm': float(np.median(cyc)) if cyc else None, 'path_p95_cm': float(np.percentile(cyc, 95)) if cyc else None,
            'end_abs_med_cm': float(np.median([100 * abs(r['lat_end_m']) for r in R])), 'speed': float(np.mean(sp)) if sp else None,
            'head_end_med_deg': float(np.median([abs(r['head_end_deg'] or 0) for r in R])), 'stops': wd}


def main():
    import evalc as E
    b = run(base_tasks())
    key = {(r['label'], r['surface'], r['placement'], r['seed']): r for r in b}
    other = {E.PLACEMENTS[0]: E.PLACEMENTS[1], E.PLACEMENTS[1]: E.PLACEMENTS[0]}
    T2 = []
    for r in b:
        own = r.get('slope_signed_deg')
        oth = key.get((r['label'], r['surface'], other[r['placement']], r['seed']), {}).get('slope_signed_deg')
        base = {k: r[k] for k in ('label', 'zip', 'family', 'seed', 'surface', 'placement', 'cond', 'set', 'mass')}
        if own is not None:
            T2.append(dict(base, trim_deg=-own, kind='oracle'))
        if oth is not None:
            T2.append(dict(base, trim_deg=-oth, kind='calibrated'))
    rows = b + run(T2)
    (L.RES / 'trim_rows.json').write_text(L.dumps(rows))
    lines = ['# Heading-trim test (SIMULATION ONLY)', '', f'Generated {time.strftime("%Y-%m-%d %H:%M")}. ' + __doc__.split('\n', 1)[1].replace('\n', ' '), '',
             '| model | surface | trim | completed | stops | travel angle median deg | p90 | walks within 2 deg | path median cm | path p95 cm | end abs cm | speed m/s | nose angle at end deg |',
             '|---|---|---|---|---|---|---|---|---|---|---|---|---|']
    S = {}
    for lab, _ in MODELS:
        for sf in ('parquet', 'rug'):
            for kind in ('none', 'calibrated', 'oracle'):
                R = [r for r in rows if r['label'] == lab and r['surface'] == sf and r['kind'] == kind]
                if not R:
                    continue
                s = summ(R)
                S[f'{lab}|{sf}|{kind}'] = s
                lines.append(f"| {lab} | {sf} | {kind} | {s['completed']}/{s['n']} | {json.dumps(s['stops'])} | {s['slope_abs_med']:.2f} | {s['slope_abs_p90']:.2f} | "
                             f"{s['within2deg']}/{s['n_sl']} | {s['path_med_cm']:.2f} | {s['path_p95_cm']:.2f} | {s['end_abs_med_cm']:.1f} | {(s['speed'] or float('nan')):.4f} | {s['head_end_med_deg']:.1f} |")
    (L.RES / 'trim_summary.json').write_text(L.dumps(S))
    (HERE / 'REPORT_TRIM.md').write_text('\n'.join(lines) + '\n')
    print('trim test done', flush=True)


if __name__ == '__main__':
    main()
