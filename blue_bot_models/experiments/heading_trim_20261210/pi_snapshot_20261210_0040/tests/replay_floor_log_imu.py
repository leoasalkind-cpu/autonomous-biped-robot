#!/usr/bin/env python3
"""Replay the IMU samples a real floor log's control loop consumed (per-tick grav / gyro / imu_stamp, ~50 Hz) through
ImuFilterV1 and ImuFilter v2: rejected samples and the longest gap between accepted ones. Read-only.
    python3 tests/replay_floor_log_imu.py <floor log .json> [...]"""
import json, math, sys
from pathlib import Path
HERE = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(HERE))
import numpy as np
from bluebot_deploy.sensors import ImuFilter, ImuFilterV1
HW = {'imu': {'sensor_to_robot': np.eye(3).tolist(), 'gyro_units': 'rad/s', 'heading_units': 'deg', 'yaw_sign': -1}}
for path in sys.argv[1:]:
    T = json.load(open(path)).get('ticks') or []
    if not T or 'imu_stamp' not in T[0]:
        print(path, ': no per-tick IMU data'); continue
    seen, seq = set(), []
    for t in T:
        if t['imu_stamp'] not in seen:
            seen.add(t['imu_stamp']); seq.append(t)
    for name, cls in (('V1', ImuFilterV1), ('V2', ImuFilter)):
        f, last, gap, rej = cls(HW), None, 0.0, []
        for t in seq:
            r, why = f.accept((-9.81 * np.asarray(t['grav'])).tolist(), t['gyro'], 100.0, t['imu_stamp'])
            if r is None:
                rej.append(round(t['t'], 2))
            else:
                if last is not None:
                    gap = max(gap, t['imu_stamp'] - last)
                last = t['imu_stamp']
        print(f"{Path(path).name} {name}: {len(seq)} samples, rejected at t = {rej}, longest gap between accepted {1000 * gap:.0f} ms"
              + ('  -> would exceed the 50 ms stale limit' if gap > 0.05 else ''))
