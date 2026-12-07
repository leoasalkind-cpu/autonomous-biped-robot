"""stop_and_stand_v1 PASS CRITERIA - fixed before any approach was evaluated or compared (written to results/PASS_CRITERIA.json with
its SHA-256 by `python sas_criteria.py --freeze`; the evaluator refuses to run if the file differs from this module).

All distances / tilts / loads below are SIMULATOR-ONLY measurements (true torso position along the walk's start heading, true
body tilt, foot contact loads); the controller never sees them. 'stop episode' = an episode in which a stop request was issued
(explicit stop_and_stand or a move_forward goal's own braking) while the robot was still upright.
"""
import json
import math

import numpy as np

CRITERIA = {
    'version': 'stop_and_stand_v1 criteria 1.0',
    # C1 stopping accuracy, interrupted walks: forward travel of the torso from the stop request to the 'standing' report
    'C1_travel_cruise_mean_m': 0.050,      # stop_left / stop_right / stop_steady (cruising at 0.070 m/s)
    'C1_travel_cruise_p95_m': 0.080,
    'C1_travel_startup_p95_m': 0.050,      # stop_startup (request within the first 2 s, command <= 0.028 m/s)
    # C2 distance goals: |forward position error| at the 'standing' report (after settling)
    'C2_goal_short_p95_m': 0.050,          # move_forward(0.25)
    'C2_goal_long_p95_m': 0.100,           # move_forward(1.0)
    'C2_goal_mean_abs_m': 0.050,           # each distance
    # C3 settling
    'C3_standing_reported_min': 0.99,      # share of safe stop episodes that report 'standing'
    'C3_settle_p95_s': 2.5,                # stop request -> 'standing'
    'C3_settle_max_s': 4.0,
    # C4 drift while standing (from the 'standing' report to the end of the hold)
    'C4_drift_5s_p95_m': 0.010, 'C4_drift_5s_max_m': 0.020,
    'C4_drift_long_p95_m': 0.020, 'C4_drift_long_max_m': 0.030,     # 60 s hold, no follow-up command
    'C4_foot_slide_max_m': 0.005,          # max horizontal movement of either foot while standing
    'C4_liftoffs_max': 0,                  # real steps (lift-off + touchdown) after 'standing' was reported, per episode
    # C5 stance posture while standing (mean over the hold)
    'C5_both_feet_loaded_min': 0.99,       # share of standing ticks with both feet carrying >= 10 % body weight
    'C5_tilt_change_max_deg': 3.0,         # |pitch|, |roll| vs the robot's own standing pose before the first walk
    'C5_knee_asym_max_deg': 2.0,           # |left knee - right knee|
    # C6 falls / protective stops after a stop request (incl. hold and restart walks)
    'C6_unsafe_nominal_max': 0,            # count, nominal cell
    'C6_unsafe_rate_max': 0.010,           # pooled over all stop episodes and cells
    # C7 explicit restart after a hold: new move_forward(0.25) completes (no unsafe, stands again, |err| <= 0.075 m)
    'C7_restart_success_min': 0.97,
    'C7_restart_err_m': 0.075,
    # C8 command semantics: silence, the cancelled goal's timers, repeated stops and re-delivered (duplicate) commands
    'C8_stayed_standing_min': 1.0,         # share of episodes with no motion resumed without a fresh command
}


def _p95(x):
    x = [v for v in x if v is not None and math.isfinite(v)]
    return float(np.percentile(x, 95)) if x else float('nan')


def _mean(x):
    x = [v for v in x if v is not None and math.isfinite(v)]
    return float(np.mean(x)) if x else float('nan')


def _max(x):
    x = [v for v in x if v is not None and math.isfinite(v)]
    return float(np.max(x)) if x else float('nan')


def evaluate(rows, K=CRITERIA):
    """rows: per-episode dicts from sas_scenarios.run_episode -> {criterion: {value, limit, pass}}, overall pass."""
    by = lambda *sc: [r for r in rows if r['scenario'] in sc]
    safe = lambda rs: [r for r in rs if r['stop_requested'] and not r['unsafe_after_stop']]
    out = {}

    def chk(name, value, limit, kind='<='):
        ok = (value <= limit) if kind == '<=' else (value >= limit)
        if isinstance(value, float) and not math.isfinite(value):
            ok = False
        out[name] = {'value': value, 'limit': limit, 'kind': kind, 'pass': bool(ok)}

    cruise = safe(by('stop_left', 'stop_right', 'stop_steady', 'hold_long', 'repeat_restart'))
    chk('C1_travel_cruise_mean_m', _mean([r['travel_after_stop_m'] for r in cruise]), K['C1_travel_cruise_mean_m'])
    chk('C1_travel_cruise_p95_m', _p95([r['travel_after_stop_m'] for r in cruise]), K['C1_travel_cruise_p95_m'])
    chk('C1_travel_startup_p95_m', _p95([r['travel_after_stop_m'] for r in safe(by('stop_startup'))]), K['C1_travel_startup_p95_m'])
    gs, gl = safe(by('goal_short')), safe(by('goal_long'))
    chk('C2_goal_short_p95_m', _p95([abs(r['goal_err_m']) for r in gs]), K['C2_goal_short_p95_m'])
    chk('C2_goal_long_p95_m', _p95([abs(r['goal_err_m']) for r in gl]), K['C2_goal_long_p95_m'])
    chk('C2_goal_short_mean_abs_m', _mean([abs(r['goal_err_m']) for r in gs]), K['C2_goal_mean_abs_m'])
    chk('C2_goal_long_mean_abs_m', _mean([abs(r['goal_err_m']) for r in gl]), K['C2_goal_mean_abs_m'])
    allsafe = safe(rows)
    chk('C3_standing_reported', _mean([float(r['settle_s'] is not None) for r in allsafe]), K['C3_standing_reported_min'], '>=')
    st = [r['settle_s'] for r in allsafe if r['settle_s'] is not None]
    chk('C3_settle_p95_s', _p95(st), K['C3_settle_p95_s'])
    chk('C3_settle_max_s', _max(st), K['C3_settle_max_s'])
    short_hold = [r for r in allsafe if r['scenario'] != 'hold_long' and r['settle_s'] is not None]
    chk('C4_drift_5s_p95_m', _p95([r['drift_m'] for r in short_hold]), K['C4_drift_5s_p95_m'])
    chk('C4_drift_5s_max_m', _max([r['drift_m'] for r in short_hold]), K['C4_drift_5s_max_m'])
    lh = [r for r in safe(by('hold_long')) if r['settle_s'] is not None]
    chk('C4_drift_long_p95_m', _p95([r['drift_m'] for r in lh]), K['C4_drift_long_p95_m'])
    chk('C4_drift_long_max_m', _max([r['drift_m'] for r in lh]), K['C4_drift_long_max_m'])
    stood = [r for r in allsafe if r['settle_s'] is not None]
    chk('C4_foot_slide_max_m', _max([r['foot_slide_m'] for r in stood]), K['C4_foot_slide_max_m'])
    chk('C4_liftoffs_max', _max([float(r['liftoffs_standing']) for r in stood]), K['C4_liftoffs_max'])
    chk('C5_both_feet_loaded_min', min([r['both_loaded_frac'] for r in stood] or [float('nan')]), K['C5_both_feet_loaded_min'], '>=')
    chk('C5_tilt_change_max_deg', _max([max(abs(r['pitch_change_deg']), abs(r['roll_change_deg'])) for r in stood]), K['C5_tilt_change_max_deg'])
    chk('C5_knee_asym_max_deg', _max([r['knee_asym_deg'] for r in stood]), K['C5_knee_asym_max_deg'])
    req = [r for r in rows if r['stop_requested']]
    nom = [r for r in req if r['cell'] == 'nominal']
    chk('C6_unsafe_nominal', float(sum(r['unsafe_after_stop'] for r in nom)), K['C6_unsafe_nominal_max'])
    chk('C6_unsafe_rate', _mean([float(r['unsafe_after_stop']) for r in req]), K['C6_unsafe_rate_max'])
    rr = [r for r in by('repeat_restart') if r['stop_requested'] and not r['unsafe_before_stop']]
    chk('C7_restart_success', _mean([float(r['restart_ok']) for r in rr]), K['C7_restart_success_min'], '>=')
    sem = [r for r in by('hold_long', 'repeat_restart') if r['stop_requested'] and not r['unsafe_after_stop']]
    chk('C8_stayed_standing', _mean([float(r['stayed_standing']) for r in sem]), K['C8_stayed_standing_min'], '>=')
    return out, all(v['pass'] for v in out.values())


if __name__ == '__main__':
    import argparse
    import datetime
    import hashlib
    from pathlib import Path
    ap = argparse.ArgumentParser()
    ap.add_argument('--freeze', action='store_true')
    a = ap.parse_args()
    p = Path(__file__).resolve().parents[1] / 'results' / 'PASS_CRITERIA.json'
    if a.freeze:
        if p.exists():
            raise SystemExit(f'{p} already frozen')
        p.parent.mkdir(parents=True, exist_ok=True)
        src = Path(__file__).read_bytes()
        p.write_text(json.dumps({'criteria': CRITERIA, 'frozen_at': datetime.datetime.now().isoformat(timespec='seconds'),
                                 'module_sha256': hashlib.sha256(src).hexdigest(),
                                 'note': 'fixed before the baseline or any candidate was evaluated'}, indent=1))
        print('frozen ->', p)
    else:
        print(json.dumps(CRITERIA, indent=1))
