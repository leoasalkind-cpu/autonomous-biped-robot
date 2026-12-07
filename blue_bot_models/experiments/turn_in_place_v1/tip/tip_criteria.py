"""turn_in_place_v1 pass criteria (frozen before any FINAL evaluation -> results/PASS_CRITERIA.json). SIMULATION ONLY.

Every criterion is evaluated SEPARATELY for left and right turns (matched conditions: the same cells and seeds), on the standable
starts (the robot can hold its home pose before any command: the V06 standable_only rule; excluded starts are counted).
A = |target angle| in degrees. Measurements are simulator ground truth.

  T1 heading accuracy   final heading change (true yaw, at HOLD_HOME) minus the target: |mean| <= 1.0 deg (no bias) and
                        p95 of |error| <= max(3.0, 0.05 A) deg.
  T2 overshoot          how far the turn swings past the target before settling: p95 <= 3.0 deg.
  T3 compact            largest torso distance from the start position during the turn: p95 <= 40 + 0.4 A mm (46 mm at 15 deg).
  T4 foot slide         loaded-foot slip during the turn, mean of both feet: p95 <= 2 x (the geometric minimum A x W/2) + 20 mm
                        (54 mm at 15 deg), and the feet end where a rigid rotation of the starting stance would put them:
                        footprint error p95 <= 25 mm.
  T5 protective stops   no fall / stop rule / stall-lag stop in the nominal cell; <= 1 % of all turns (every cell).
  T6 stable afterwards  reaches HOLD_HOME in >= 99 %, turn time p95 <= 10 + 0.6 A s; over the following 5 s hold: yaw drift p95
                        <= 0.5 deg, torso drift p95 <= 5 mm, foot slide p95 <= 3 mm, both feet loaded >= 99 % of the time, no
                        lift-off, mean tilt change p95 <= 3 deg.
  T7 commands           (turn_commands scenario) a re-delivered turn, a stop and an invalid turn never move it (stays in HOLD_HOME,
                        no motion start) and forward walking starts only on the explicit move_forward: 100 %.
  T8 left = right       |mean signed error (left) - mean signed error (right, mirrored)| <= 1.0 deg and both directions pass T1-T6.
MASTERY (training gate): both directions pass T1-T6 on the matched SELECT seeds at two consecutive checkpoint evaluations.
"""
import hashlib
import json
import math
import time
from pathlib import Path

import numpy as np

EXP = Path(__file__).resolve().parents[1]
FROZEN = EXP / 'results' / 'PASS_CRITERIA.json'

CRITERIA = dict(
    T1_mean_abs_bias_deg=1.0, T1_p95_base_deg=3.0, T1_p95_frac=0.05,
    T2_overshoot_p95_deg=3.0,
    T3_dist_base_mm=40.0, T3_dist_per_deg_mm=0.4,
    T4_slip_geom_mult=2.0, T4_slip_extra_mm=20.0, T4_footprint_p95_mm=25.0,
    T5_unsafe_nominal=0, T5_unsafe_rate=0.01,
    T6_hold_rate=0.99, T6_time_base_s=10.0, T6_time_per_deg_s=0.6, T6_yaw_drift_p95_deg=0.5, T6_drift_p95_mm=5.0,
    T6_foot_slide_p95_mm=3.0, T6_both_loaded=0.99, T6_liftoffs=0, T6_tilt_p95_deg=3.0,
    T7_rate=1.0,
    T8_bias_diff_deg=1.0,
)
TRACK_HALF_MM = 65.5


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


def evaluate_direction(rows, A):
    """rows: one direction, scenario 'turn', standable starts. -> {criterion: (value, limit, pass)}."""
    C = CRITERIA
    out = {}
    n = len(rows)
    held = [r for r in rows if r['reached_hold'] and not r['unsafe']]
    unsafe = [r for r in rows if r['unsafe']]
    err = [r['heading_err_deg'] for r in held]
    out['T1_bias'] = (abs(float(np.mean(err))) if err else float('nan'), C['T1_mean_abs_bias_deg'])
    out['T1_p95_abs_err'] = (_p([abs(e) for e in err], 95), max(C['T1_p95_base_deg'], C['T1_p95_frac'] * A))
    out['T2_overshoot_p95'] = (_p([r['overshoot_deg'] for r in held], 95), C['T2_overshoot_p95_deg'])
    out['T3_max_dist_p95_mm'] = (_p([r['max_dist_mm'] for r in held], 95), C['T3_dist_base_mm'] + C['T3_dist_per_deg_mm'] * A)
    geom = math.radians(A) * TRACK_HALF_MM
    out['T4_slip_p95_mm'] = (_p([r['slip_turn_mm'] for r in held], 95), C['T4_slip_geom_mult'] * geom + C['T4_slip_extra_mm'])
    out['T4_footprint_p95_mm'] = (_p([r['footprint_err_mm'] for r in held], 95), C['T4_footprint_p95_mm'])
    out['T5_unsafe_nominal'] = (float(sum(r['cell'] == 'nominal' for r in unsafe)), float(C['T5_unsafe_nominal']))
    out['T5_unsafe_rate'] = (len(unsafe) / max(n, 1), C['T5_unsafe_rate'])
    out['T6_hold_rate'] = (len(held) / max(n, 1), C['T6_hold_rate'])
    out['T6_turn_time_p95_s'] = (_p([r['turn_s'] for r in held], 95), C['T6_time_base_s'] + C['T6_time_per_deg_s'] * A)
    out['T6_yaw_drift_p95_deg'] = (_p([abs(r['hold_yaw_drift_deg']) for r in held], 95), C['T6_yaw_drift_p95_deg'])
    out['T6_drift_p95_mm'] = (_p([r['hold_drift_mm'] for r in held], 95), C['T6_drift_p95_mm'])
    out['T6_foot_slide_p95_mm'] = (_p([r['hold_foot_slide_mm'] for r in held], 95), C['T6_foot_slide_p95_mm'])
    out['T6_both_loaded'] = (float(np.mean([r['hold_both_loaded'] for r in held])) if held else float('nan'), C['T6_both_loaded'])
    out['T6_liftoffs'] = (float(sum(r['hold_liftoffs'] for r in held)), float(C['T6_liftoffs']))
    out['T6_tilt_p95_deg'] = (_p([r['hold_tilt_deg'] for r in held], 95), C['T6_tilt_p95_deg'])
    lower_better = {k for k in out if k not in ('T6_hold_rate', 'T6_both_loaded')}
    res = {}
    for k, (v, lim) in out.items():
        ok = (v <= lim + 1e-12) if k in lower_better else (v >= lim - 1e-12)
        res[k] = {'value': v, 'limit': lim, 'pass': bool(ok and np.isfinite(v))}
    res['_n'] = n
    res['_pass_T1_T6'] = all(v['pass'] for k, v in res.items() if not k.startswith('_'))
    return res


def evaluate(rows, A):
    """rows: all directions / scenarios at one |angle| A. -> per-direction results + T7 + T8."""
    scored = [r for r in rows if r.get('standable', True) and 'error' not in r]
    turn = [r for r in scored if r.get('scenario', 'turn') == 'turn']
    res = {'angle_deg': A, 'excluded_not_standable': sum(1 for r in rows if not r.get('standable', True)),
           'errors': sum(1 for r in rows if 'error' in r)}
    for d in ('left', 'right'):
        res[d] = evaluate_direction([r for r in turn if r['direction'] == d], A)
    cmd = [r for r in scored if r.get('scenario') == 'turn_commands' and r['reached_hold'] and not r['unsafe']]
    if cmd:
        ok = [r['stayed_hold'] and r.get('forward_accepted') and r.get('forward_ok') and r['walk_starts'] == 1 for r in cmd]
        res['T7_commands'] = {'value': float(np.mean(ok)), 'limit': CRITERIA['T7_rate'], 'pass': bool(np.mean(ok) >= CRITERIA['T7_rate']),
                              'n': len(cmd)}
    bl = [r['heading_err_deg'] for r in turn if r['direction'] == 'left' and r['reached_hold'] and not r['unsafe']]
    br = [-r['heading_err_deg'] for r in turn if r['direction'] == 'right' and r['reached_hold'] and not r['unsafe']]
    diff = abs(float(np.mean(bl)) - float(np.mean(br))) if bl and br else float('nan')
    res['T8_symmetry'] = {'value': diff, 'limit': CRITERIA['T8_bias_diff_deg'],
                          'pass': bool(np.isfinite(diff) and diff <= CRITERIA['T8_bias_diff_deg'] and res['left']['_pass_T1_T6'] and res['right']['_pass_T1_T6'])}
    res['mastered'] = bool(res['left']['_pass_T1_T6'] and res['right']['_pass_T1_T6'])
    res['pass_all'] = bool(res['mastered'] and res['T8_symmetry']['pass'] and res.get('T7_commands', {'pass': True})['pass'])
    return res


if __name__ == '__main__':
    import sys
    if sys.argv[1:] == ['freeze']:
        freeze()
