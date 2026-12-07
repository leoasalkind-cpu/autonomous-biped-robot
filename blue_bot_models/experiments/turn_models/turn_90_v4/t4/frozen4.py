#!/usr/bin/env python3
"""turn_90_v4 pre-training diagnostics (SIMULATION ONLY, DEV seeds, frozen weights):

1 FAILED-ENDING REPLAY: V3 held-out turns (turn_90_v3/results/final_heldout_rows.json, child_best) and the turns below, each failure classified by
  its FIRST failure: protective stop (incl. the plan watchdog) / heading miss (short) / overshoot / sole slide / torso sway / other hold.
2 FROZEN COMPARISON from REST after a real stop (walk V13 CL clearance -> S_hybrid_res stop -> hold -> turn from rest -> hold), speed and radius
  varied SEPARATELY: profiles P50 (12 s, current), P40 (15 s), LATE (slow over the last 25 deg) at the current radius; radius tighter / wider
  (turn forward speed 0.015 / 0.035 m/s vs 0.025) at P50. Policies: V3 best (training parent, K1 stop) and V17 T_signed half speed (K3 hybrid).
SELECTION (fixed, on the V3 policy = the training parent): highest weaker-direction strict turn success; ties -> fewer protective stops -> the
current setting. Speed and radius winners chosen separately; training uses both winners.
    .venv/bin/python experiments/turn_models/turn_90_v4/t4/frozen4.py --seeds 8 --workers 9
"""
import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common4 as C4  # noqa: E402
import seq4  # noqa: E402

VARIANTS = {'P50_R0': ('P50', 'R0'), 'P40_R0': ('P40', 'R0'), 'LATE_R0': ('LATE', 'R0'), 'P50_Rtight': ('P50', 'Rtight'), 'P50_Rwide': ('P50', 'Rwide')}


def classify_turn(s):
    """first failure of a turn segment row (env4) or None for a strict success."""
    if s.get('turn_strict'):
        return None
    if s.get('protective'):
        return 'protective:' + (s.get('stop') or '?')
    fe = s.get('final_err_deg')
    if not s.get('heading_ok'):
        if fe is not None and fe > 5.0:
            return 'overshoot'
        return 'heading_miss'
    sc = s.get('strict_checks') or {}
    if sc and not sc.get('foot_slide', True):
        return 'sole_slide'
    if sc and not (sc.get('low_body_speed', True) and sc.get('low_rotation', True) and sc.get('tilt_change', True)):
        return 'torso_sway'
    if not s.get('standing'):
        return 'no_standing'
    return 'other_hold'


def classify_v3row(r):
    if r['success']:
        return None
    if r['class'].startswith('protective') or r['class'] == 'fall':
        return r['class']
    if r['class'] in ('heading_miss', 'incomplete'):
        return 'overshoot' if (r.get('final_err_deg') or 0) > 5 else 'heading_miss'
    sc = r.get('strict_checks') or {}
    if not sc.get('foot_slide', True):
        return 'sole_slide'
    if not (sc.get('low_body_speed', True) and sc.get('low_rotation', True) and sc.get('tilt_change', True)):
        return 'torso_sway'
    return 'other_hold'


def tasks(seeds, block='DEV', variants=VARIANTS, policies=('V3', 'T17'), offset=0):
    import numpy as np
    T = []
    base = C4.SEEDS[block] + offset
    for grip in ('low', 'normal'):
        for i in range(seeds):
            s = base + i
            t_stop = float(np.random.default_rng([s, 404]).uniform(3.5, 7.0))
            for pl in ('v7_shell', 'v7_cad'):
                for sign in (1.0, -1.0):
                    seq = [{'kind': 'walkstop', 'v': C4.V_PRIMARY, 't_stop': t_stop, 'hold': 3.0},
                           {'kind': 'turn', 'angle': sign * 90.0, 't_cmd': 0.0, 'hold': 3.0}]
                    for vn, (pr, rad) in variants.items():
                        for p in policies:
                            T.append({'name': f'{p}_{vn}', 'variant': vn, 'turn': p, 'profile': pr, 'v_turn': C4.RADII[rad], 'seed': s, 'placement': pl,
                                      'grip': grip, 'surface': 'parquet' if grip == 'low' else 'mat', 'seq': seq, 'dir': 'left' if sign > 0 else 'right'})
    return T


def run(task):
    r = seq4.run_sequence(task)
    r['variant'], r['dir'] = task['variant'], task['dir']
    return r


def summarize_turns(rows):
    out = {}
    for name in sorted({r['name'] for r in rows}):
        R = [r for r in rows if r['name'] == name]
        d = {'n_attempts': len(R)}
        for dr in ('left', 'right'):
            X = [r for r in R if r['dir'] == dr]
            tseg = [next((s for s in r['segs'] if s['kind'] == 'turn'), None) for r in X]
            k = sum(1 for s in tseg if s is not None and s.get('turn_strict'))
            fails = {}
            for r, s in zip(X, tseg):
                c = 'before_turn:' + (r['first_fail'] or {}).get('why', '?') if s is None else classify_turn(s)
                if c:
                    fails[c] = fails.get(c, 0) + 1
            ok = [s for s in tseg if s is not None]
            d[dr] = {'n': len(X), 'strict': k, 'rate': k / max(len(X), 1), 'ci95': C4.wilson(k, len(X)), 'fails': fails,
                     'protective': sum(1 for s in ok if s['protective']), 'reached_turn': len(ok),
                     'turn_s_med': _med([s.get('turn_s') for s in ok]), 'radius_m_med': _med([s.get('radius_m') for s in ok]),
                     'overshoot_med': _med([s.get('overshoot_deg') for s in ok]), 'plan_err_max_med': _med([s.get('plan_err_max_deg') for s in ok])}
        d['weaker_rate'] = min(d['left']['rate'], d['right']['rate'])
        d['protective'] = d['left']['protective'] + d['right']['protective']
        out[name] = d
    return out


def _med(a):
    import numpy as np
    a = [x for x in a if x is not None]
    return float(np.median(a)) if a else None


def select(summ, policy='V3'):
    def key(vn):
        d = summ[f'{policy}_{vn}']
        return (d['weaker_rate'], -d['protective'], vn in ('P50_R0',))
    speed = max(['P50_R0', 'P40_R0', 'LATE_R0'], key=key)
    radius = max(['P50_R0', 'P50_Rtight', 'P50_Rwide'], key=key)
    return {'profile': VARIANTS[speed][0], 'radius': VARIANTS[radius][1], 'v_turn': C4.RADII[VARIANTS[radius][1]], 'speed_variant': speed,
            'radius_variant': radius, 'rule': 'V3 policy; highest weaker-direction strict turn success, ties -> fewer protective stops -> current setting'}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--seeds', type=int, default=8)
    ap.add_argument('--workers', type=int, default=9)
    a = ap.parse_args()
    C4.RESULTS.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    # 1 V3 held-out failure replay (existing rows)
    v3rows = json.loads((C4.PKG / 'experiments/turn_models/turn_90_v3/results/final_heldout_rows.json').read_text())
    rep = {}
    for r in v3rows:
        if not r['name'].startswith('child_best'):
            continue
        c = classify_v3row(r)
        if c:
            rep.setdefault(r['dir'], {}).setdefault(c, 0)
            rep[r['dir']][c] += 1
    # 2 frozen comparison
    T = tasks(a.seeds)
    print(f'[frozen4] {len(T)} sequences on {a.workers} workers', flush=True)
    rows = seq4.pool(T, a.workers, run)
    for r in rows:
        r.pop('trace', None)
    (C4.RESULTS / 'frozen_dev_rows.json').write_text(C4.dumps(rows))
    summ = summarize_turns(rows)
    sel = select(summ)
    out = {'v3_heldout_first_failure_while_walking': rep, 'frozen_rest_dev': summ, 'selection': sel, 'seeds': a.seeds, 'block': 'DEV',
           'wall_s': round(time.time() - t0, 1), 'per_sequence_wall_s': round((time.time() - t0) * a.workers / max(len(T), 1), 2)}
    (C4.RESULTS / 'frozen_dev_summary.json').write_text(C4.dumps(out))
    for n, d in summ.items():
        print(f"{n:16s} L {d['left']['strict']:2d}/{d['left']['n']} R {d['right']['strict']:2d}/{d['right']['n']} weaker {d['weaker_rate']:.2f} prot {d['protective']} "
              f"fails L {d['left']['fails']} R {d['right']['fails']}", flush=True)
    print('V3 held-out first failures:', rep)
    print('SELECTION', sel, f'wall {time.time() - t0:.0f} s', flush=True)


if __name__ == '__main__':
    main()
