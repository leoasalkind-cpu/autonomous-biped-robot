#!/usr/bin/env python3
"""Calibrate the Pi odometry of move_forward on SAS_DEV goal walks (SIMULATION ONLY; DEV seeds only).
odo_gain    = true forward distance at the brake point / integral of the commanded speed   (the walker's speed bias)
stop_time_s = true travel from the brake point to 'standing' / commanded speed at the brake point
Writes results/baseline_params.json = the tuned DEV parameters + this calibration (= Stop and Stand V1 candidate parameters)."""
import json, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent))
import sas_scenarios as SC
EXP = Path(__file__).resolve().parents[1]
BASE = {"brake_decel": 0.5, "fade_s": 0.45, "fade_align": False, "stand_kd_pitch": 0.02}
def calib(params, n, tag):
    rows = SC.run_many(SC.tasks_for('SAS_DEV', n, scenarios=['goal_short', 'goal_long', 'stop_steady', 'stop_left', 'stop_right'], params=params), 7, label=tag)
    ok = [r for r in rows if r.get('standable') and r['stop_requested'] and not r['unsafe_after_stop'] and r['settle_s'] is not None]
    g = [r for r in ok if r['scenario'].startswith('goal')]
    raw_est = np.array([r['est_at_stop_m'] / params.get('odo_gain', 1.0) for r in g]); true = np.array([r['fwd_at_stop_m'] for r in g])
    cr = [r for r in ok if not r['scenario'].startswith('goal')]
    t_stop = np.array([r['travel_after_stop_m'] / r['v_cmd_at_stop'] for r in ok if r['v_cmd_at_stop'] and r['v_cmd_at_stop'] > 0.03])
    err = {d: [r['goal_err_m'] for r in g if r['distance_m'] == d] for d in (0.25, 1.0)}
    return rows, dict(odo_gain=float(np.sum(true * raw_est) / np.sum(raw_est ** 2)), stop_time_s=float(np.median(t_stop)),
                      goal_err={str(d): dict(mean=float(np.mean(e)), p95_abs=float(np.percentile(np.abs(e), 95)), n=len(e)) for d, e in err.items()},
                      lateral_1m_p95=float(np.percentile([abs(r['lateral_err_m']) for r in g if r['distance_m'] == 1.0], 95)))
if __name__ == '__main__':
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 6
    _, c1 = calib({**BASE, 'odo_gain': 1.0, 'stop_time_s': 0.5}, n, 'calib_pass1')
    print('pass 1 (uncalibrated):', json.dumps(c1), flush=True)
    p2 = {**BASE, 'odo_gain': round(c1['odo_gain'], 4), 'stop_time_s': round(c1['stop_time_s'], 3)}
    _, c2 = calib(p2, n, 'calib_pass2')
    print('pass 2 (calibrated):', json.dumps(c2), flush=True)
    out = {'name': 'stop_and_stand_v1 baseline (scripted braking + fade + stand damping)', 'params': p2,
           'tuning': 'DEV rounds r1-r3 (results/dev_tuning/*.json): variant L', 'calibration_pass1': c1, 'calibration_pass2_check': c2,
           'seed_set': 'SAS_DEV'}
    (EXP / 'results' / 'baseline_params.json').write_text(json.dumps(out, indent=1))
    print('-> results/baseline_params.json', p2)
