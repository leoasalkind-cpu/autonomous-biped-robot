#!/usr/bin/env python3
"""Read-only: read all 8 servos once through ~/bluebot-peripherals/servo_read.py (read frames only, servo-bus lock) and
check each against its recorded encoder range (deploy_config raw_limit_counts) and its homing window (the launcher's
MotionWindows, the same windows plan_home uses). Exit 0 only if all 8 answer and pass.
    python3 ~/v13_imu/joint_check.py        (from anywhere on the Pi)"""
import json
import math
import re
import subprocess
import sys
from pathlib import Path

L = Path.home() / 'bluebot_walk_v13_ism330'
P = Path.home() / 'bluebot-peripherals'
sys.path.insert(0, str(L))
from bluebot_deploy.motor import MotionWindows  # noqa: E402
from bluebot_deploy.servo_map import ServoMap  # noqa: E402

cfg = json.loads((L / 'artifacts' / 'deploy_config.json').read_text())
sm = ServoMap(cfg)
win = MotionWindows(sm)
S = {s['servo_id']: s for s in cfg['servos']}
home = dict(zip(cfg['joint_order_physical'], cfg['home_rad']))
out = subprocess.run([str(P / '.venv/bin/python'), 'servo_read.py', *map(str, range(1, 9))], cwd=P, capture_output=True,
                     text=True, timeout=30)
raw, extra = {}, {}
for line in out.stdout.splitlines():
    m = re.match(r'\s*(\d)\s+(-?\d+)\s+\S+\s+(\d+)\s*°C\s+([\d.]+)\s*V', line)
    if m:
        raw[int(m.group(1))] = int(m.group(2))
        extra[int(m.group(1))] = (int(m.group(3)), float(m.group(4)))
if len(raw) != 8:
    print(out.stdout, out.stderr)
ok_all = len(raw) == 8
for sid in (8, 7, 6, 5, 4, 3, 2, 1):
    s = S[sid]
    c = raw.get(sid)
    if c is None:
        print(f'ID{sid} {s["physical_joint"]}: NO READING')
        ok_all = False
        continue
    deg = s['direction_sign'] * (c - s['neutral_counts']) * 0.24
    lo, hi = s['raw_limit_counts']
    wlo, whi = win.by_id[sid]
    # homing window in degrees from the window counts
    dlo = s['direction_sign'] * (wlo - s['neutral_counts']) * 0.24
    dhi = s['direction_sign'] * (whi - s['neutral_counts']) * 0.24
    dlo, dhi = min(dlo, dhi), max(dlo, dhi)
    enc, inw = lo <= c <= hi, dlo <= deg <= dhi
    ok_all &= enc and inw
    t, v = extra[sid]
    print(f'ID{sid} {s["physical_joint"]:15s} {c:4d} counts {deg:+7.2f} deg (home {math.degrees(home[s["physical_joint"]]):+.0f}) | '
          f'encoder {lo}..{hi} {"ok" if enc else "OUT"} | homing window {dlo:+.2f}..{dhi:+.2f} deg {"ok" if inw else "OUT"} | {t} C {v:.2f} V')
print('ALL EIGHT PASS' if ok_all else 'CHECK FAILED')
sys.exit(0 if ok_all else 1)
