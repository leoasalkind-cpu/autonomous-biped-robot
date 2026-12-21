#!/usr/bin/env python3
"""How does a V13 walker respond to a higher speed command? (SIMULATION ONLY). evalc.run13 harness with set_eval_cmd(v) and the
command ramp accel (env epi pi accel); 30 s walks, parquet, nominal robot. Prints completed, steady speed (fit of x over 10..30 s, or
over the walked part), time above 13 deg (est), peak est pitch."""
import json
import math
import multiprocessing as mp
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / 'v13_line_20261209'))
import line as L  # noqa: E402


def walk(task):
    import eval_line as EL
    import evalc as E
    env = E._env13()
    if not hasattr(E, '_cmd_patched'):
        orig = E.run13

        def run13(t):
            env.set_eval_cmd = (lambda v, _f=env.set_eval_cmd: _f(E._probe_cmd))
            return orig(t)
        E.run13 = run13
        E._cmd_patched = True
    E._probe_cmd = task['v']
    env.epi['pi']['accel'] = task['accel']
    t2 = {k: v for k, v in task.items() if k not in ('v', 'accel')}
    row = EL.walk(t2)
    M = E.Meter.last
    t, x = np.asarray(M.T['t']), np.asarray(M.T['x'])
    sel = t > 10.0
    v_ss = float(np.polyfit(t[sel], x[sel], 1)[0]) if sel.sum() > 50 else None
    return {'v': task['v'], 'accel': task['accel'], 'seed': task['seed'], 'completed': row['completed'], 'stop': row['stop'], 'stop_t': row.get('stop_t'),
            'v_ss': v_ss, 'dist': row['dist_m'], 'above13': row['above_s']['adj_13'], 'pmax': row['pitch_adj']['max']}


def main():
    zp = sys.argv[1] if len(sys.argv) > 1 else L.TILT_FINAL + '.zip'
    vs = [float(v) for v in (sys.argv[2].split(',') if len(sys.argv) > 2 else ['0.025', '0.10', '0.15', '0.20', '0.25'])]
    acc = float(sys.argv[3]) if len(sys.argv) > 3 else 0.02
    T = [{'label': 'p', 'zip': zp, 'family': 'v13', 'seed': L.SEEDS['DEV'] + i, 'surface': 'parquet', 'placement': 'v7_cad', 'cond': 'nominal', 'set': 'X',
          'mass': '1.839', 'v': v, 'accel': acc} for v in vs for i in range(4)]
    with mp.get_context('spawn').Pool(4, maxtasksperchild=10) as p:
        R = list(p.imap_unordered(walk, T, chunksize=1))
    for v in vs:
        rr = [r for r in R if r['v'] == v]
        print(f"cmd {v:.3f} accel {acc}: completed {sum(r['completed'] for r in rr)}/{len(rr)} stops {[ (r['stop'], r['stop_t']) for r in rr if r['stop']]} "
              f"v_ss {np.nanmedian([r['v_ss'] if r['v_ss'] is not None else np.nan for r in rr]):.3f} dist {np.median([r['dist'] for r in rr]):.2f} "
              f">13 {np.mean([r['above13'] for r in rr]):.2f} s pmax {np.median([r['pmax'] for r in rr]):.1f}", flush=True)


if __name__ == '__main__':
    main()
