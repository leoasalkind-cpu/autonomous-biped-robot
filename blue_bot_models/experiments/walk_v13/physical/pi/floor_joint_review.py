#!/usr/bin/env python3
"""Read-only review of a floor log: run facts + when given joints were last inside their limits.
    python3 floor_joint_review.py <log.json> [ids ...]    (run from ~/bluebot_walk_v13_ism330)"""
import json
import sys

import numpy as np

log, ids = sys.argv[1], [int(x) for x in sys.argv[2:]] or [5, 8]
d = json.load(open(log))
cfg = json.load(open('artifacts/deploy_config.json'))
S = {s['servo_id']: s for s in cfg['servos']}
order = [s['servo_id'] for s in cfg['servos']]                 # physical order = log column order
WIN = {}                                                        # homing windows (deg), from motor.MotionWindows via the plan
for p in (d.get('homing') or {}).get('plan', []):
    WIN[p['id']] = tuple(p['window_deg'])
T = d['ticks']
cs0 = T[0]['cmd_stamp']
qm = np.degrees(np.array([x['q_meas'] for x in T], float))
qc = np.degrees(np.array([x['q_cmd'] for x in T], float))
ms = np.array([x['meas_stamp'] for x in T], float) - cs0
print(f"walker {d['policy']['walker']} ({d['policy']['actor_sha256'][:12]}) | mode {d['mode']} | floor {d['args'].get('floor')} "
      f"| requested {d['args']['seconds']} s at {d['args']['command']} m/s | mass {d['args'].get('mass_kg')} cover {d['args'].get('cover')}")
print(f"ticks {len(T)} -> stepping {len(T) * 0.02:.2f} s (last tick t={T[-1]['t']:.2f} s) | stop: {d.get('stop_reason')}")
for e in d['events']:
    print('event', e.get('event'), '|', e.get('reason'), '|', e.get('torque_on'))
h = d.get('homing') or {}
print('homing passed', h.get('passed'), 'max error deg', h.get('max_error_deg'))
for sid in ids:
    j = order.index(sid)
    s = S[sid]
    deg = qm[:, j]
    cnt = s['neutral_counts'] + s['direction_sign'] * deg / 0.24
    lo, hi = s['raw_limit_counts']
    w = WIN.get(sid)
    inw = (deg >= w[0]) & (deg <= w[1]) if w else np.ones(len(deg), bool)
    inm = (cnt >= lo) & (cnt <= hi)
    fresh = np.r_[True, np.diff(ms[:, j]) != 0]
    print(f"\nID{sid} {s['physical_joint']}: measured {deg.min():+.2f}..{deg.max():+.2f} deg = {cnt.min():.0f}..{cnt.max():.0f} counts; "
          f"commanded {qc[:, j].min():+.2f}..{qc[:, j].max():+.2f} deg")
    print(f"  limits: homing window {w} deg; mechanical range {lo}..{hi} counts; permitted {s['permitted_counts']} counts")
    bad = np.where(~(inw & inm))[0]
    if len(bad):
        k = bad[0]
        print(f"  first sample OUTSIDE at t={ms[k, j]:.2f} s: {deg[k]:+.2f} deg / {cnt[k]:.0f} counts; last inside before it: "
              f"t={ms[k - 1, j]:.2f} s ({deg[k - 1]:+.2f} deg)" if k else '  outside from the first sample')
    else:
        print(f"  inside its limits for every sample of the log")
    k = np.where(fresh)[0][-1]
    print(f"  last valid (fresh) sample: t={ms[k, j]:.2f} s: {deg[k]:+.2f} deg / {cnt[k]:.0f} counts (inside: {bool(inw[k] and inm[k])})")
he = np.array([x['heading_err_deg'] for x in T], float)
print(f"\nheading error: last {he[-1]:+.1f} deg, max |{np.abs(he).max():.1f}| deg")
