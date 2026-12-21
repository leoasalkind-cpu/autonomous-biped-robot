#!/usr/bin/env python3
"""V50 evaluation (SIMULATION ONLY): the friction-study harness (dual_controller_20261211 eval_dual + friction_study levels: bus config A =
today's Pi bus, 1.839 kg, nominal robot, Pi protections, cmd 0.025, 30 s walks) on any checkpoint zip.
Per walk adds tilt_max = max over the walk of hypot(sim pitch + 3.2, roll) (the v50 training limit).
SCORE (natural selection, user 12-12: "stay as close as possible to the line and walk as far as possible", tilt never above 13):
  good walk = no protective stop AND tilt_max <= 13 deg AND >= 1.0 m in 30 s
  S = 100 x good share + 10 x mean distance (m) - 2 x median drift (cm sideways per m, completed walks) - 50 x share of walks above 13 deg
Library: run_tasks(tasks, workers) / summarize(rows) / score(summary)."""
import json
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
EXP = HERE.parent
DC = EXP / 'dual_controller_20261211'
for p in (str(DC), str(HERE)):
    if p not in sys.path:
        sys.path.insert(0, p)
import friction_study as FS  # noqa: E402  (installs the fricN / ramp surfaces into eval_dual)
import eval_dual as ED  # noqa: E402

LIMIT = 13.0
_orig_metrics = ED._metrics


def _metrics(E, DE, env, M, task, stop, t, track, push_ok):
    out = _orig_metrics(E, DE, env, M, task, stop, t, track, push_ok)
    pa = np.asarray(M.T['pitch']) + ED.OFFSET
    ro = np.asarray(M.T['roll'])
    out['tilt_max'] = float(np.max(np.hypot(pa, ro))) if len(pa) else None
    out['zip'] = task.get('zip')
    return out


ED._metrics = _metrics


def walk(task):
    ED.MODELS[task['model']] = ('v13', task['zip'])                       # zip relative to experiments/ (or absolute)
    try:
        return ED.walk(task)
    except Exception as ex:                                               # noqa: BLE001  (never kill a whole round for one walk)
        return {**task, 'error': repr(ex)[:300]}


def task(model, zipf, surface, seed):
    z = str(Path(zipf).resolve().relative_to(EXP.resolve())) if Path(zipf).is_absolute() else zipf
    if not z.endswith('.zip'):
        z += '.zip'
    return {'model': model, 'zip': z, 'family': 'v13', 'bus': 'A', 'surface': surface, 'robot': 'nominal', 'cmd': 0.025, 'walk_s': 30.0,
            'push': None, 'mass': 'base', 'seed': int(seed)}


def run_tasks(T, workers=10, out_jsonl=None):
    import multiprocessing as mp
    R = []
    fh = open(out_jsonl, 'a') if out_jsonl else None
    with mp.get_context('spawn').Pool(workers, maxtasksperchild=40) as p:
        for r in p.imap_unordered(walk, T, chunksize=1):
            R.append(r)
            if fh:
                fh.write(json.dumps(r, default=float) + '\n')
                fh.flush()
    if fh:
        fh.close()
    return R


def good(r):
    return bool(r.get('completed')) and (r.get('tilt_max') or 99.0) <= LIMIT and (r.get('dist_m') or 0.0) >= 1.0


def summarize(R):
    R = [r for r in R if 'error' not in r]
    if not R:
        return None
    comp = [r for r in R if r['completed']]
    lifts = [v for r in R for v in (r.get('lift_mm') or []) if v is not None]
    steps = [v for r in R for v in (r.get('step_mm') or []) if v is not None]
    return {'n': len(R), 'good': float(np.mean([good(r) for r in R])), 'completed': len(comp) / len(R),
            'tilt_viol': float(np.mean([(r.get('tilt_max') or 99.0) > LIMIT for r in R])),
            'tilt_max_med': float(np.median([r.get('tilt_max') or 99.0 for r in R])),
            'dist_m': float(np.mean([r['dist_m'] for r in R])),
            'drift_cm_per_m': float(np.median([abs(r['lat_end_cm']) / max(r['dist_m'], 0.1) for r in comp])) if comp else 30.0,
            'above13_s': float(np.mean([r['above13_s'] for r in R])), 'lift_mm': float(np.mean(lifts)) if lifts else None,
            'step_mm': float(np.mean(steps)) if steps else None, 'stops': dict(Counter(r['stop'] for r in R if r['stop']))}


def score(s):
    if s is None:
        return -1e9
    return 100 * s['good'] + 10 * s['dist_m'] - 2 * min(s['drift_cm_per_m'], 30.0) - 50 * s['tilt_viol']


def by_model(R):
    out = {}
    for m in sorted({r['model'] for r in R}):
        X = [r for r in R if r['model'] == m]
        s = summarize(X)
        out[m] = {'all': s, 'score': score(s), 'surfaces': {sf: summarize([r for r in X if r['surface'] == sf]) for sf in sorted({r['surface'] for r in X})}}
    return out


if __name__ == '__main__':                                                # quick check: python eval_v50.py <zip> [n]
    zipf = sys.argv[1]
    n = int(sys.argv[2]) if len(sys.argv) > 2 else 4
    T = [task('check', zipf, sf, 51900000 + i) for sf in ('parquet', 'fric10', 'rug') for i in range(n)]
    t0 = time.time()
    R = run_tasks(T)
    print(f'{len(R)} walks in {time.time() - t0:.0f} s; errors {sum("error" in r for r in R)}')
    print(json.dumps(by_model(R), indent=1, default=float))
