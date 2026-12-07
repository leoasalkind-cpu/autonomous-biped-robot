#!/usr/bin/env python3
"""turn_90_v4 checkpoint test on DEV seeds (SIMULATION ONLY): the presentation transition the turn policy must handle, one continuous state:
walk (V13 CL clearance) -> STOP (S_hybrid_res, 0.8 s handoff) -> hold -> TURN +-90 FROM REST (candidate; K1 stop for trained policies, K3 hybrid for
T17) -> hold -> walk on the new heading (V13 CL clearance) -> STOP -> hold. Both directions x 2 surfaces x 2 placements x n seeds.
Metrics: strict turn success per direction (+-5 deg the whole hold AND the strict quiet hold), protective stops, first failure class, turn time,
displacement from the turn point, overshoot, walk-away success (segment 3 completed: advance >= 30 mm, standing and hold), full completion.
    .venv/bin/python experiments/turn_models/turn_90_v4/t4/dev4.py --zip <ckpt.zip|V3|T17> --name <label> --profile P50 --v-turn 0.025 --out <json>
"""
import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np  # noqa: E402

import common4 as C4  # noqa: E402
import frozen4 as F4  # noqa: E402
import seq4  # noqa: E402


def tasks(turn, name, profile, v_turn, n_seeds, block='DEV', offset=0, walker='W'):
    T = []
    base = C4.SEEDS[block] + offset
    for grip in ('low', 'normal'):
        for i in range(n_seeds):
            s = base + i
            t_stop = float(np.random.default_rng([s, 404]).uniform(3.5, 7.0))
            for pl in ('v7_shell', 'v7_cad'):
                for sign in (1.0, -1.0):
                    seq = [{'kind': 'walkstop', 'v': C4.V_PRIMARY, 't_stop': t_stop, 'hold': 3.0},
                           {'kind': 'turn', 'angle': sign * 90.0, 't_cmd': 0.0, 'hold': 3.0},
                           {'kind': 'walkstop', 'v': C4.V_PRIMARY, 't_stop': 5.0, 'hold': 2.0, 'heading': 'final'}]
                    T.append({'name': name, 'turn': turn, 'walker': walker, 'profile': profile, 'v_turn': v_turn, 'seed': s, 'placement': pl, 'grip': grip,
                              'surface': 'parquet' if grip == 'low' else 'mat', 'seq': seq, 'dir': 'left' if sign > 0 else 'right', 'variant': name})
    return T


def summarize(rows):
    d = {'n': len(rows)}
    for dr in ('left', 'right'):
        X = [r for r in rows if r['dir'] == dr]
        tseg = [r['segs'][1] if len(r['segs']) > 1 else None for r in X]
        k = sum(1 for s in tseg if s is not None and s.get('turn_strict'))
        fails = {}
        for r, s in zip(X, tseg):
            c = ('before_turn:' + (r['first_fail'] or {}).get('why', '?')) if s is None else F4.classify_turn(s)
            if c:
                fails[c] = fails.get(c, 0) + 1
        ok = [s for s in tseg if s is not None]
        away = [r for r in X if len(r['segs']) > 2]
        away_ok = sum(1 for r in X if len(r['seg_ok']) > 2 and r['seg_ok'][2])
        d[dr] = {'n': len(X), 'strict': k, 'rate': k / max(len(X), 1), 'ci95': C4.wilson(k, len(X)), 'fails': fails,
                 'protective': sum(1 for s in ok if s['protective']), 'turn_s_med': F4._med([s.get('turn_s') for s in ok]),
                 'displacement_m_med': F4._med([s.get('radius_m') for s in ok]), 'overshoot_med': F4._med([s.get('overshoot_deg') for s in ok]),
                 'final_err_abs_med': F4._med([abs(s['final_err_deg']) for s in ok if s.get('final_err_deg') is not None]),
                 'hold_fail': sum(1 for s in ok if F4.classify_turn(s) in ('sole_slide', 'torso_sway', 'other_hold', 'no_standing')),
                 'walkaway_attempted': len(away), 'walkaway_ok': away_ok, 'completed': sum(1 for r in X if r['completed'])}
    for surf in ('parquet', 'mat'):
        X = [r for r in rows if r['surface'] == surf]
        d[surf] = {'n': len(X), 'turn_strict': sum(1 for r in X if len(r['segs']) > 1 and r['segs'][1].get('turn_strict')), 'completed': sum(1 for r in X if r['completed'])}
    d['weaker_rate'] = min(d['left']['rate'], d['right']['rate'])
    d['protective'] = d['left']['protective'] + d['right']['protective']
    d['completed'] = sum(1 for r in rows if r['completed'])
    return d


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--zip', required=True)
    ap.add_argument('--name', required=True)
    ap.add_argument('--profile', default='P50')
    ap.add_argument('--v-turn', type=float, default=0.025)
    ap.add_argument('--seeds', type=int, default=8)
    ap.add_argument('--workers', type=int, default=1)
    ap.add_argument('--block', default='DEV')
    ap.add_argument('--offset', type=int, default=0)
    ap.add_argument('--out', required=True)
    a = ap.parse_args()
    t0 = time.time()
    rows = seq4.pool(tasks(a.zip, a.name, a.profile, a.v_turn, a.seeds, a.block, offset=a.offset), a.workers, F4.run)
    for r in rows:
        r.pop('trace', None)
    Path(a.out[:-5] + '_rows.json').write_text(C4.dumps(rows))
    S = summarize(rows)
    S.update({'name': a.name, 'zip': a.zip, 'profile': a.profile, 'v_turn': a.v_turn, 'block': a.block, 'wall_s': round(time.time() - t0, 1),
              'built': time.strftime('%Y-%m-%d %H:%M:%S')})
    Path(a.out).write_text(C4.dumps(S))
    Path(a.out[:-5] + '_rows.json').write_text(C4.dumps(rows))
    print(f"[dev4] {a.name}: L {S['left']['strict']}/{S['left']['n']} R {S['right']['strict']}/{S['right']['n']} weaker {S['weaker_rate']:.3f} "
          f"prot {S['protective']} walk-away L {S['left']['walkaway_ok']} R {S['right']['walkaway_ok']} completed {S['completed']}/{S['n']} ({S['wall_s']:.0f} s)", flush=True)


if __name__ == '__main__':
    main()
