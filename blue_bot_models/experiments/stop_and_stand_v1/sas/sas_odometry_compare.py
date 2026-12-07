#!/usr/bin/env python3
"""DEV comparison of the two Pi-available distance estimates at the brake point (SIMULATION ONLY; truth = sim-only torso position).
    .venv/bin/python sas_odometry_compare.py"""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import sas_scenarios as SC  # noqa: E402
import sas_sim as SIM  # noqa: E402
from sas_controller import StopAndStandV1  # noqa: E402

if __name__ == '__main__':
    EXP = Path(__file__).resolve().parents[1]
    p = SIM.SimPlant('nominal', 0)
    c = StopAndStandV1()
    print('home match', float(np.abs(p.env.home_joint - c.walker_home).max()), flush=True)
    P = json.loads((EXP / 'results' / 'baseline_params.json').read_text())['params']
    rows = SC.run_many(SC.tasks_for('SAS_DEV', 6, scenarios=['goal_long', 'goal_short', 'stop_steady'], params=P), 7, label='odo')
    bad = [r for r in rows if 'error' in r]
    if bad:
        print(bad[0]['tb'])
        sys.exit(1)
    ok = [r for r in rows if r.get('standable') and r['stop_requested'] and not r['unsafe_after_stop']]
    t = np.array([r['fwd_at_stop_m'] for r in ok])
    ec = np.array([r['est_cmd_at_stop_m'] for r in ok])
    ek = np.array([r['est_kin_at_stop_m'] for r in ok])
    out = {}
    for name, e in (('command', ec), ('kinematic', ek)):
        g = float(np.sum(t * e) / np.sum(e * e))
        res = t - g * e
        out[name] = dict(gain=g, mean_mm=1000 * float(res.mean()), p95_abs_mm=1000 * float(np.percentile(np.abs(res), 95)),
                         rel_sd_pct=100 * float(np.std(t / (g * e))))
        print(name, json.dumps(out[name]), flush=True)
    by = {}
    for r, a, b in zip(ok, t, ek):
        by.setdefault(r['cell'], []).append(a / max(b, 1e-3))
    out['true_over_kin_by_cell'] = {k: float(np.mean(v)) for k, v in by.items()}
    print(json.dumps(out['true_over_kin_by_cell']), flush=True)
    (EXP / 'results' / 'dev_tuning' / 'odometry_compare.json').write_text(json.dumps({'summary': out, 'rows': [
        {k: r[k] for k in ('scenario', 'cell', 'seed', 'fwd_at_stop_m', 'est_cmd_at_stop_m', 'est_kin_at_stop_m')} for r in ok]}, indent=1))
