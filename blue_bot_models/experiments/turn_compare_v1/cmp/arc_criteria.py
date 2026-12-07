"""Pass criteria for the ARC candidates B and C (frozen before any CMP_FINAL evaluation -> results/ARC_PASS_CRITERIA.json).
SIMULATION ONLY. Candidate A keeps turn_in_place_v1's own frozen criteria (T1-T8, turn_in_place_v1/results/PASS_CRITERIA.json).

Every criterion is evaluated SEPARATELY for left and right turns (matched conditions), on standable starts (V06 rule; excluded starts
are counted). A = |target angle| (deg), L = R x A (arc length of the intended path, mm). Simulator ground truth.
  H1 heading accuracy   final heading change minus the target: |mean| <= 1.0 deg and p95 |error| <= max(3.0, 0.05 A) deg (= T1)
  H2 overshoot          p95 <= 3.0 deg past the target (= T2)
  P1 follows the arc    largest distance of the torso path from the intended arc: p95 <= 15 mm + 0.10 L
                        (20 mm at B 15 deg, 23 mm at C 15 deg)
  P2 ends where planned distance from the final torso position to the intended endpoint: p95 <= 20 mm + 0.15 L
                        (28 mm at B 15 deg, 32 mm at C 15 deg)
  T5 protective stops   none in the nominal cell, <= 1 % overall (= turn_in_place_v1 T5)
  T6 stable afterwards  HOLD_HOME >= 99 %, turn time p95 <= 10 + 0.6 A s, 5 s hold: yaw drift p95 <= 0.5 deg, torso drift p95 <= 5 mm,
                        foot slide p95 <= 3 mm, both feet loaded >= 99 %, no lift-off, mean tilt change p95 <= 3 deg (= T6)
  T7 commands           duplicate / stop / invalid commands never move it; walking only on move_forward: 100 % (= T7)
  T8 left = right       |mean signed error left - mirrored right| <= 1.0 deg and both directions pass (= T8)
MASTERY (training gate): both directions pass H1, H2, P1, P2, T5, T6 on matched CMP_SELECT seeds at two consecutive checkpoints.
"""
import hashlib
import json
import math
import time
from pathlib import Path

import numpy as np

EXP = Path(__file__).resolve().parents[1]
FROZEN = EXP / 'results' / 'ARC_PASS_CRITERIA.json'

CRITERIA = dict(
    H1_mean_abs_bias_deg=1.0, H1_p95_base_deg=3.0, H1_p95_frac=0.05,
    H2_overshoot_p95_deg=3.0,
    P1_dev_base_mm=15.0, P1_dev_per_len=0.10,
    P2_end_base_mm=20.0, P2_end_per_len=0.15,
    T5_unsafe_nominal=0, T5_unsafe_rate=0.01,
    T6_hold_rate=0.99, T6_time_base_s=10.0, T6_time_per_deg_s=0.6, T6_yaw_drift_p95_deg=0.5, T6_drift_p95_mm=5.0,
    T6_foot_slide_p95_mm=3.0, T6_both_loaded=0.99, T6_liftoffs=0, T6_tilt_p95_deg=3.0,
    T7_rate=1.0, T8_bias_diff_deg=1.0,
)


def freeze():
    if FROZEN.exists():
        raise SystemExit(f'{FROZEN} exists: the criteria are frozen')
    txt = json.dumps(CRITERIA, sort_keys=True)
    FROZEN.write_text(json.dumps({'criteria': CRITERIA, 'frozen_at': time.strftime('%Y-%m-%dT%H:%M:%S'),
                                  'sha256': hashlib.sha256(txt.encode()).hexdigest(), 'doc': __doc__}, indent=1))
    print('frozen', FROZEN)


def check_frozen():
    d = json.loads(FROZEN.read_text())
    assert d['criteria'] == CRITERIA, 'criteria differ from the frozen record'
    return d


def _p(x, q):
    x = [v for v in x if v is not None and np.isfinite(v)]
    return float(np.percentile(x, q)) if x else float('nan')


def limits(A, R):
    C = CRITERIA
    L = 1000.0 * R * math.radians(A)
    return {'P1': C['P1_dev_base_mm'] + C['P1_dev_per_len'] * L, 'P2': C['P2_end_base_mm'] + C['P2_end_per_len'] * L, 'L_mm': L}


def evaluate_direction(rows, A, R):
    C = CRITERIA
    lim = limits(A, R)
    n = len(rows)
    held = [r for r in rows if r['reached_hold'] and not r['unsafe']]
    unsafe = [r for r in rows if r['unsafe']]
    err = [r['heading_err_deg'] for r in held]
    out = {
        'H1_bias': (abs(float(np.mean(err))) if err else float('nan'), C['H1_mean_abs_bias_deg']),
        'H1_p95_abs_err': (_p([abs(e) for e in err], 95), max(C['H1_p95_base_deg'], C['H1_p95_frac'] * A)),
        'H2_overshoot_p95': (_p([r['overshoot_deg'] for r in held], 95), C['H2_overshoot_p95_deg']),
        'P1_arc_dev_p95_mm': (_p([r['arc_dev_max_mm'] for r in held], 95), lim['P1']),
        'P2_end_err_p95_mm': (_p([r['end_err_mm'] for r in held], 95), lim['P2']),
        'T5_unsafe_nominal': (float(sum(r['cell'] == 'nominal' for r in unsafe)), float(C['T5_unsafe_nominal'])),
        'T5_unsafe_rate': (len(unsafe) / max(n, 1), C['T5_unsafe_rate']),
        'T6_hold_rate': (len(held) / max(n, 1), C['T6_hold_rate']),
        'T6_turn_time_p95_s': (_p([r['turn_s'] for r in held], 95), C['T6_time_base_s'] + C['T6_time_per_deg_s'] * A),
        'T6_yaw_drift_p95_deg': (_p([abs(r['hold_yaw_drift_deg']) for r in held], 95), C['T6_yaw_drift_p95_deg']),
        'T6_drift_p95_mm': (_p([r['hold_drift_mm'] for r in held], 95), C['T6_drift_p95_mm']),
        'T6_foot_slide_p95_mm': (_p([r['hold_foot_slide_mm'] for r in held], 95), C['T6_foot_slide_p95_mm']),
        'T6_both_loaded': (float(np.mean([r['hold_both_loaded'] for r in held])) if held else float('nan'), C['T6_both_loaded']),
        'T6_liftoffs': (float(sum(r['hold_liftoffs'] for r in held)), float(C['T6_liftoffs'])),
        'T6_tilt_p95_deg': (_p([r['hold_tilt_deg'] for r in held], 95), C['T6_tilt_p95_deg']),
    }
    higher = {'T6_hold_rate', 'T6_both_loaded'}
    res = {}
    for k, (v, l) in out.items():
        ok = (v >= l - 1e-12) if k in higher else (v <= l + 1e-12)
        res[k] = {'value': v, 'limit': l, 'pass': bool(ok and np.isfinite(v))}
    res['_n'] = n
    res['_pass_gate'] = all(v['pass'] for k, v in res.items() if not k.startswith('_'))
    return res


def evaluate(rows, A, R):
    scored = [r for r in rows if r.get('standable', True) and 'error' not in r]
    turn = [r for r in scored if r.get('scenario', 'turn') == 'turn']
    res = {'angle_deg': A, 'radius_m': R, 'arc_len_mm': limits(A, R)['L_mm'],
           'excluded_not_standable': sum(1 for r in rows if not r.get('standable', True)), 'errors': sum(1 for r in rows if 'error' in r)}
    for d in ('left', 'right'):
        res[d] = evaluate_direction([r for r in turn if r['direction'] == d], A, R)
    cmd = [r for r in scored if r.get('scenario') == 'turn_commands' and r['reached_hold'] and not r['unsafe']]
    if cmd:
        ok = [r['stayed_hold'] and r.get('forward_accepted') and r.get('forward_ok') and r['walk_starts'] == 1 for r in cmd]
        res['T7_commands'] = {'value': float(np.mean(ok)), 'limit': CRITERIA['T7_rate'], 'pass': bool(np.mean(ok) >= CRITERIA['T7_rate']), 'n': len(cmd)}
    bl = [r['heading_err_deg'] for r in turn if r['direction'] == 'left' and r['reached_hold'] and not r['unsafe']]
    br = [-r['heading_err_deg'] for r in turn if r['direction'] == 'right' and r['reached_hold'] and not r['unsafe']]
    diff = abs(float(np.mean(bl)) - float(np.mean(br))) if bl and br else float('nan')
    res['T8_symmetry'] = {'value': diff, 'limit': CRITERIA['T8_bias_diff_deg'],
                          'pass': bool(np.isfinite(diff) and diff <= CRITERIA['T8_bias_diff_deg'] and res['left']['_pass_gate'] and res['right']['_pass_gate'])}
    res['mastered'] = bool(res['left']['_pass_gate'] and res['right']['_pass_gate'])
    res['pass_all'] = bool(res['mastered'] and res['T8_symmetry']['pass'] and res.get('T7_commands', {'pass': True})['pass'])
    return res


if __name__ == '__main__':
    import sys
    if sys.argv[1:] == ['freeze']:
        freeze()
