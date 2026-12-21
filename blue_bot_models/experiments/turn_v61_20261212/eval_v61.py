#!/usr/bin/env python3
"""V61 evaluation (SIMULATION ONLY): fixed LEFT 90 deg turns in the V61 env with the deployed structure of the V3 evaluation
(turn_90_v3/t3/eval3.py: the turn network walks and turns, the V17 hybrid stop network (S_hybrid_res 3500k) brakes after the stop request,
K3 finish, plan watchdog 20 deg), 1.839 kg, surface fixed per task (simulated rug or friction level), the 13 deg total-tilt stop.
Turn commanded at 4 s of walking, hold 4 s. Strict success = V17 success + strict quiet hold (the V3 rule).
Score = 100 x strict success - 50 x share stopped by / above 13 deg - 10 x deg below the pitch minimum (walking + turning)
        - 5 x (cycle-to-cycle pitch change - 1 deg)+ - 0.2 x (pitch-rate peak - 45 deg/s)+ - 0.5 x |final heading error| - 0.01 x drag mm."""
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
TURN_FEATS = list(range(121, 125))
_C = {}


def _pol(z):
    if z not in _C:
        from stable_baselines3 import PPO
        _C[z] = PPO.load(z, device='cpu')
    return _C[z]


def walk(task):
    try:
        import torch as th
        th.set_num_threads(1)
        import v61 as V
        import common132  # noqa: F401
        import common3 as C3
        key = ('env', task['surface'])
        if key not in _C:
            _C[key] = V.make_env(V.cfg_d(), 'v61_2_pitch_8_13', 0, 63999999, training=False, stop_kind='hybrid')()
        m = _C[key]
        env = m.env
        env.force_kind = task['surface'] if task['surface'] in ('rug', 'orig') else int(task['surface'][4:])
        env.srng = np.random.default_rng(int(task['seed']))
        c15 = C3.C17.cfg15()
        env.set_eval(task['placement'], c15['robot']['mass_kg'], 'pi', 0.8, trace=False)     # mu used only on 'orig' (V3 grips)
        env.set_cmd(0.025)
        env.set_push(None)
        env.set_turn({'t_cmd': 4.0, 'angle_deg': 90.0, 'hold': 4.0})
        pt = _pol(task['zip'])
        ps = _pol(str(C3.S_ZIP))
        obs, _ = m.reset(seed=int(task['seed']))
        while True:
            if env.req_t is not None:
                a = ps.predict(np.delete(obs, TURN_FEATS)[None], deterministic=True)[0][0]
            else:
                a = pt.predict(obs[None], deterministic=True)[0][0]
            obs, _, term, trunc, info = m.step(a)
            if term or trunc:
                break
        ln = info['line']
        v9 = info.get('v9') or {}
        T = v9.get('t17') or {}
        res = T.get('result') or {}
        ck = res.get('checks') or {}
        succ = bool(res.get('strict_hold_success')) and bool(ck.get('heading_within_tol'))
        return {**task, 'success': succ, 'stop': ln['stop'], 't': ln['t'], 'tilt_max': ln['v50']['tilt_max'], 'tilt13': bool(ln['v50']['tilt13']),
                'pitch_walk_mean': ln['v60']['pitch_walk_mean'], 'final_err_deg': T.get('final_err_deg'), 'yaw_rate_max': ln['turn']['yaw_rate_max'],
                'over_max_deg': ln['turn']['over_max_deg'], 'drag_mm': ln['turn']['drag_mm'], 'w_max': ln['v60']['stab']['w_max'],
                'a_max': ln['v60']['stab']['a_max'], 'dp_cyc': ln['v60']['stab']['dp_cyc'], 'dv_cyc': ln['v60']['stab']['dv_cyc'], 'phase_end': ln['turn']['phase_end']}
    except Exception as ex:                                              # noqa: BLE001
        return {**task, 'error': repr(ex)[:300]}


def task(model, zipf, surface, seed, robot='nominal'):
    return {'model': model, 'zip': str(zipf) if str(zipf).endswith('.zip') else str(zipf) + '.zip', 'surface': surface, 'seed': int(seed),
            'placement': 'v7_cad' if int(seed) % 2 == 0 else 'v7_shell', 'robot': robot}


def run_tasks(T, workers=10, out_jsonl=None):
    import multiprocessing as mp
    R = []
    fh = open(out_jsonl, 'a') if out_jsonl else None
    with mp.get_context('spawn').Pool(workers, maxtasksperchild=12) as p:
        for r in p.imap_unordered(walk, T, chunksize=1):
            R.append(r)
            if fh:
                fh.write(json.dumps(r, default=float) + '\n')
                fh.flush()
    if fh:
        fh.close()
    return R


def band_err(p, band):
    return max(0.0, band[0] - p) + max(0.0, p - band[1])


def summarize(R, band=None):
    R = [r for r in R if 'error' not in r]
    if not R:
        return None
    med = lambda k: float(np.median([r[k] for r in R if r.get(k) is not None])) if any(r.get(k) is not None for r in R) else None  # noqa: E731
    pm = [r['pitch_walk_mean'] for r in R if r.get('pitch_walk_mean') is not None]
    s = {'n': len(R), 'good': float(np.mean([r['success'] for r in R])), 'tilt_viol': float(np.mean([r['tilt13'] or (r['tilt_max'] or 0) > 13.0 for r in R])),
         'pitch_mean': float(np.mean(pm)) if pm else None, 'final_err_abs_med': float(np.median([abs(r['final_err_deg']) for r in R if r.get('final_err_deg') is not None] or [90.0])),
         'yaw_rate_max_med': med('yaw_rate_max'), 'drag_mm_med': med('drag_mm'), 'w_max_med': med('w_max'), 'a_max_med': med('a_max'),
         'dp_cyc_med': med('dp_cyc'), 'over_max_med': med('over_max_deg'), 'stops': dict(Counter(r['stop'] for r in R if r['stop']))}
    if band is not None:
        s['band'] = list(band)
        s['band_err'] = float(np.mean([band_err(p, band) for p in pm])) if pm else None
        s['in_band'] = float(np.mean([band_err(p, band) == 0.0 for p in pm])) if pm else None
    return s


def score(s):
    if s is None:
        return -1e9
    return (100 * s['good'] - 50 * s['tilt_viol'] - 10 * float(s.get('band_err') or 0.0) - 5 * max(0.0, (s.get('dp_cyc_med') or 0.0) - 1.0)
            - 0.2 * max(0.0, (s.get('w_max_med') or 0.0) - 45.0) - 0.5 * s['final_err_abs_med'] - 0.01 * (s.get('drag_mm_med') or 0.0))


def by_model(R, bands):
    out = {}
    for m in sorted({r['model'] for r in R}):
        X = [r for r in R if r['model'] == m]
        b = bands.get(m)
        s = summarize(X, b)
        out[m] = {'all': s, 'score': score(s), 'by': {f'{sf}|{rb}': summarize([r for r in X if r['surface'] == sf and r.get('robot', 'nominal') == rb], b)
                                                       for sf, rb in sorted({(r['surface'], r.get('robot', 'nominal')) for r in X})}}
    return out


if __name__ == '__main__':                                                # quick check: eval_v61.py <zip> [n]
    import time
    z = sys.argv[1]
    n = int(sys.argv[2]) if len(sys.argv) > 2 else 4
    T = [task('check', z, sf, 63900000 + i) for sf in ('rug', 'fric8') for i in range(n)]
    t0 = time.time()
    R = run_tasks(T, workers=8)
    print(f'{len(R)} turns in {time.time() - t0:.0f} s; errors {[r["error"] for r in R if "error" in r][:2]}')
    print(json.dumps(by_model(R, {'check': (8.0, 13.0)}), indent=1, default=float))
