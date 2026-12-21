#!/usr/bin/env python3
"""Was an IMU tilt event genuine movement or a sensor anomaly? READ-ONLY: reads a ppo_suspended_test.py log that has the
per-attempt IMU trace (imu_attempts with raw 'g' / 'w', from walk_v2_goal2_imu_fix_stage or later) and prints.

    python3 analyze_imu_event.py logs/ppo_rehearsal_YYYYMMDD_HHMMSS.json --t 9.86 [--window 0.4]

For every read attempt in [t - window, t + window] (t in seconds from the PPO start, as in the log's faults):
  tilt from the raw gravity reading, the rotation the GYRO measured since the window start (integrated, all valid
  readings), outcome, read time and scheduler delay. Verdict:
  GENUINE MOVEMENT   the gravity tilt change is matched by the integrated gyro rotation (within 35 % / 3 deg)
  GRAVITY ANOMALY    gravity changed by much more than the gyro measured (fusion step, corrupted reading, impact)
  GYRO ANOMALY       the gyro measured rotation that gravity does not show
Also lists the tick faults near t from the log.
"""
import argparse
import json
import math

import numpy as np


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('log')
    ap.add_argument('--t', type=float, required=True, help='event time, s from the PPO start')
    ap.add_argument('--window', type=float, default=0.4)
    a = ap.parse_args()
    d = json.load(open(a.log))
    att = [x for x in d.get('imu_attempts', []) if x.get('g') is not None]
    if not att:
        raise SystemExit('this log has no per-attempt raw IMU values (needs walk_v2_goal2_imu_fix_stage or later)')
    t0, t1 = 1000 * (a.t - a.window), 1000 * (a.t + a.window)
    W = [x for x in att if t0 <= x['t_end_ms'] <= t1]
    if not W:
        raise SystemExit(f'no attempts in {a.t - a.window:.2f}..{a.t + a.window:.2f} s')
    tilt = lambda g: math.degrees(math.acos(min(1.0, abs(g[2]) / max(np.linalg.norm(g), 1e-9))))
    down0 = None
    rot = np.zeros(3)
    prev_t, prev_w = None, None
    print(f'{"t s":>7s} {"tilt(g)":>8s} {"d tilt":>7s} {"gyro rot":>8s} {"|w| r/s":>7s} {"read ms":>7s} {"late ms":>7s}  outcome')
    rows = []
    for x in W:
        g, w = np.asarray(x['g'], float), np.asarray(x['w'], float)
        if prev_t is not None:
            rot += 0.5 * (w + prev_w) * (x['t_end_ms'] - prev_t) / 1000.0
        prev_t, prev_w = x['t_end_ms'], w
        if down0 is None:
            down0, tilt0 = g / np.linalg.norm(g), tilt(g)
        ang_g = math.degrees(math.acos(float(np.clip((g / np.linalg.norm(g)) @ down0, -1, 1))))
        # rotation that can tilt gravity: the component of the integrated rotation perpendicular to the start gravity
        rp = rot - float(rot @ down0) * down0
        ang_w = math.degrees(float(np.linalg.norm(rp)))
        rows.append((x['t_end_ms'] / 1000, ang_g, ang_w, x['outcome']))
        print(f"{x['t_end_ms'] / 1000:7.3f} {tilt(g):8.1f} {ang_g:7.1f} {ang_w:8.1f} {float(np.linalg.norm(w)):7.2f} {x['read_ms']:7.1f} "
              f"{(x.get('late_ms') or 0):7.1f}  {x['outcome']}")
    peak = max(rows, key=lambda r: r[1])
    gch, wch = peak[1], peak[2]
    if gch < 3 and wch < 3:
        v = 'NO SIGNIFICANT ORIENTATION CHANGE in this window'
    elif abs(gch - wch) <= max(3.0, 0.35 * max(gch, wch)):
        v = 'GENUINE MOVEMENT (gravity change matched by the gyro)'
    elif gch > wch:
        v = 'GRAVITY ANOMALY (gravity changed far more than the gyro measured)'
    else:
        v = 'GYRO ANOMALY (gyro rotation not seen in gravity)'
    print(f'\nlargest gravity change {gch:.1f} deg at t={peak[0]:.3f} s; gyro-measured rotation by then {wch:.1f} deg -> {v}')
    faults = [f for f in (d.get('ppo') or {}).get('faults', []) if abs(f['k'] * 0.02 - a.t) <= a.window]
    ft = d.get('fault_tick')
    if faults:
        print('tick faults near t:', faults[:5])
    if ft and abs(ft.get('t', -9) - a.t) <= a.window:
        print('faulting tick:', ft)


if __name__ == '__main__':
    main()
