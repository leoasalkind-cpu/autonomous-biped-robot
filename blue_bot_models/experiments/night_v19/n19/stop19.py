#!/usr/bin/env python3
"""Night V19 STOP lane (SIMULATION ONLY): live stop mode for the walker driving Blue Bot, frozen weights first.

Candidates (one continuous state per attempt: walk -> STOP at a controlled time -> hold 3 s -> RESTART on the same heading for 4 s -> STOP -> hold):
  A  V13 CL clearance gait (frozen) + V17 S_hybrid_res stop residual from the request on, V17 braking / fade / stand blend and the fixed 0.8 s handoff
     to k_post 0.15 (the Pi v17_stop_hres_3500k stop logic around the presentation walker; gait phase, observation history and current joint
     targets are preserved at the request - the same controller simply switches its residual input / network).
  B  V13 CL clearance gait + its OWN residual through the same scripted v1 stop and handoff (no stop network: the simplest controller).
  R  reference: V17 S_hybrid_res walking and stopping by itself (the controller that passed the physical stop test at 18:53).
STOP times: 16 offsets spread over one gait cycle after 5 s of walking (0.05 s apart) -> classified by the true contacts at the request
(left swing / right swing / double support); 0.025 and 0.05 m/s; parquet-like (low grip) and mat-like (normal grip); both cover placements.
Logged per stop: request -> first braking tick latency, request -> standing time, stopping distance, extra steps, peak pitch, the strict hold
checks, restart success (no protective stop, >= 30 mm along the heading, then a second stop that stands).
    .venv/bin/python experiments/night_v19/n19/stop19.py --block DEV --seeds 2 --workers 1
"""
import argparse
import json
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
PKG = HERE.parents[2]
sys.path.insert(0, str(PKG / 'experiments' / 'turn_models' / 'turn_90_v4' / 't4'))
import numpy as np  # noqa: E402

import common4 as C4  # noqa: E402
import seq4  # noqa: E402

RES = HERE.parent / 'results'
CANDS = {'A_clr_S17stop': {'walker': 'W', 'stop': 'S17'}, 'B_clr_ownstop': {'walker': 'W', 'stop': 'W'}, 'R_S17_alone': {'walker': 'S17', 'stop': 'S17'}}
SEEDS = {'DEV': 25200000, 'FINAL': 25800000}


def run(task):
    import copy
    seq4.drivers.__defaults__ = None
    orig = seq4.drivers

    def drv(cand, seg):
        return task['walker_key'], task['stop_key']
    seq4.drivers = drv
    try:
        r = seq4.run_sequence(task)
    finally:
        seq4.drivers = orig
    r['cand'], r['cmd'], r['offset'] = task['name'], task['cmd'], task['offset']
    del copy
    return r


def tasks(block, n_seeds, cands=CANDS, speeds=(0.025, 0.05), n_off=16):
    T = []
    for surf, grip in (('parquet', 'low'), ('mat', 'normal')):
        for v in speeds:
            for i in range(n_seeds):
                s = SEEDS[block] + i
                for pl in ('v7_shell', 'v7_cad'):
                    for k in range(n_off):
                        t_stop = 5.0 + 0.05 * k + (2.5 if v > 0.03 else 0.0)        # after the ramp (0.05 m/s needs 5 s)
                        seq = [{'kind': 'walkstop', 'v': v, 't_stop': t_stop, 'hold': 3.0},
                               {'kind': 'walkstop', 'v': v, 't_stop': 4.0 + (2.5 if v > 0.03 else 0.0), 'hold': 1.5, 'heading': 'keep'}]
                        for n, c in cands.items():
                            T.append({'name': n, 'walker_key': c['walker'], 'stop_key': c['stop'], 'turn': 'T17', 'profile': 'P50', 'v_turn': 0.025,
                                      'seed': s, 'placement': pl, 'grip': grip, 'surface': surf, 'cmd': v, 'offset': k, 'seq': seq})
    return T


def summarize(rows):
    out = {}
    for n in sorted({r['cand'] for r in rows}):
        for surf in ('parquet', 'mat'):
            for v in sorted({r['cmd'] for r in rows}):
                R = [r for r in rows if r['cand'] == n and r['surface'] == surf and r['cmd'] == v]
                if not R:
                    continue
                s1 = [r['segs'][0] for r in R]
                by = {}
                for cls in ('left swing', 'right swing', 'double support'):
                    X = [s for s in s1 if s.get('swing_at_req') == cls]
                    by[cls] = {'n': len(X), 'stand_hold_ok': sum(1 for s in X if seq4.seg_ok(dict(s, advance_m=1.0))),
                               'strict': sum(1 for s in X if seq4.seg_ok(dict(s, advance_m=1.0), True))}
                ok = [seq4.seg_ok(dict(s, advance_m=1.0)) for s in s1]
                strict = [seq4.seg_ok(dict(s, advance_m=1.0), True) for s in s1]
                rest = [r for r, o in zip(R, ok) if o]
                rs_ok = sum(1 for r in rest if len(r['segs']) > 1 and r['seg_ok'][1])
                med = lambda a: float(np.median([x for x in a if x is not None])) if any(x is not None for x in a) else None   # noqa: E731
                p90 = lambda a: float(np.percentile([x for x in a if x is not None], 90)) if any(x is not None for x in a) else None   # noqa: E731
                out[f'{n}|{surf}|{v}'] = {
                    'n': len(R), 'protective': sum(1 for s in s1 if s['protective']), 'stops': {k: sum(1 for s in s1 if s['stop'] == k) for k in {s['stop'] for s in s1 if s['stop']}},
                    'stand_hold_ok': sum(ok), 'strict_hold': sum(strict), 'strict_ci': C4.wilson(sum(strict), len(R)), 'by_phase': by,
                    'brake_latency_s_med': med([s['brake_latency_s'] for s in s1]), 'settle_s_med': med([s['settle_s'] for s in s1]), 'settle_s_p90': p90([s['settle_s'] for s in s1]),
                    'stop_dist_m_med': med([s['travel_req_to_standing_m'] for s in s1]), 'extra_steps_med': med([s['steps_after'] for s in s1]),
                    'peak_pitch_med': med([s['peak_pitch_deg'] for s in s1]), 'hold_slide_mm_med': med([s['hold_slide_mm'] for s in s1]),
                    'hold_tilt_change_med': med([s['hold_tilt_change_deg'] for s in s1]),
                    'restart_attempted': len(rest), 'restart_ok': rs_ok}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--block', default='DEV')
    ap.add_argument('--seeds', type=int, default=2)
    ap.add_argument('--workers', type=int, default=1)
    ap.add_argument('--cands', default=','.join(CANDS))
    ap.add_argument('--tag', default='')
    a = ap.parse_args()
    RES.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    C = {k: CANDS[k] for k in a.cands.split(',')}
    T = tasks(a.block, a.seeds, C)
    print(f'[stop19] {len(T)} attempts', flush=True)
    rows = seq4.pool(T, a.workers, run)
    for r in rows:
        r.pop('trace', None)
    name = f'stop19_{a.block}{a.tag}'
    (RES / f'{name}_rows.json').write_text(C4.dumps(rows))
    S = summarize(rows)
    (RES / f'{name}.json').write_text(C4.dumps({'summary': S, 'wall_s': round(time.time() - t0, 1), 'per_attempt_wall_s': round((time.time() - t0) * a.workers / max(len(T), 1), 2),
                                                'built': time.strftime('%Y-%m-%d %H:%M:%S')}))
    for k, v in S.items():
        print(k, {x: v[x] for x in ('n', 'protective', 'stand_hold_ok', 'strict_hold', 'settle_s_med', 'stop_dist_m_med', 'restart_ok', 'restart_attempted')}, flush=True)


if __name__ == '__main__':
    main()
