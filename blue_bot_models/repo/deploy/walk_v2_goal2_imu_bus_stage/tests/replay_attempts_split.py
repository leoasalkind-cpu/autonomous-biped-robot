#!/usr/bin/env python3
"""Replay EVERY recorded IMU read attempt (raw gravity / gyro, imu_attempts of a hardware log) through this stage's
ImuFilter and compare the controller freshness policies: A_50 (hold last accepted, 50 ms) and D_split (gyro <= 50 ms,
trusted gravity <= 150 ms, <= 20 deg rotated, gyro-propagated orientation). Reports stops, ages, re-anchors (adopted
new levels) and readings classified as bit errors. READ-ONLY.
    python3 tests/replay_attempts_split.py <log.json> [...]"""
import json, math, sys
from pathlib import Path
HERE = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(HERE))
import numpy as np
from bluebot_deploy.sensors import ImuFilter
for path in sys.argv[1:]:
    d = json.load(open(path))
    hw = json.loads((HERE / 'hardware_config.json').read_text())
    A = [a for a in d.get('imu_attempts', []) if a.get('g') is not None and not a['outcome'].startswith('read_error')]
    if not A:
        print(Path(path).name, ': no raw attempts'); continue
    f = ImuFilter(hw)
    last_acc = last_w = None
    ages_g, ages_w, rot_max = [], [], 0.0
    stops = {'A_50': [], 'D_split': []}
    outc = {}
    k, tick = 0, A[0]['t_end_ms'] / 1000 + 0.02
    end = A[-1]['t_end_ms'] / 1000
    while tick < end:
        while k < len(A) and A[k]['t_end_ms'] / 1000 <= tick:
            a = A[k]; k += 1
            t = a['t_end_ms'] / 1000
            r, why = f.accept(a['g'], a['w'], a.get('hd') if a.get('hd') is not None else 100.0, t)
            outc[why] = outc.get(why, 0) + 1
            if r is not None:
                last_acc = t
            if f.gyro_stamp is not None:
                last_w = f.gyro_stamp
        if last_acc is not None and tick > 0:
            ag, aw = tick - last_acc, tick - last_w
            ages_g.append(ag); ages_w.append(aw); rot_max = max(rot_max, f.rot_deg)
            if ag > 0.05:
                stops['A_50'].append(round(tick, 2))
            if aw > 0.05 or ag > 0.15 or f.rot_deg > 20:
                stops['D_split'].append(round(tick, 2))
        tick += 0.02
    first = lambda v: v[:4]
    print(f"{Path(path).name}: {len(A)} reads; outcomes {outc}; re-anchors {f.rejects.get('reanchored', 0)}")
    print(f"   max trusted-gravity age {1000 * max(ages_g):.0f} ms, max gyro age {1000 * max(ages_w):.0f} ms, max rotation since gravity {rot_max:.1f} deg")
    print(f"   ticks that would STOP:  A_50 {len(stops['A_50'])} {first(stops['A_50'])}   D_split {len(stops['D_split'])} {first(stops['D_split'])}")
