#!/usr/bin/env python3
"""V14 progress heartbeat (SIMULATION ONLY, read-only towards training). The V14 supervisor treats 25 min without log output as a stall, but
Lane A only logs at its 2M-step monitors (~40 min apart). Every 5 min this appends one heartbeat line to a lane's log ONLY IF that lane's
episodes_train.csv grew since the previous check (real training progress), so a genuinely hung run still goes silent and is still caught.
Exits when the V14 supervisor is gone.   nohup .venv/bin/python experiments/walk_v14/v14/heartbeat14.py --run v14_20261204 &"""
import argparse
import os
import time
from pathlib import Path

ap = argparse.ArgumentParser()
ap.add_argument('--run', default='v14_20261204')
ap.add_argument('--every', type=int, default=300)
a = ap.parse_args()
root = Path(__file__).resolve().parents[1] / 'runs' / a.run
last = {}
while True:
    try:
        os.kill(int((root / 'supervisor.pid').read_text().strip()), 0)
    except Exception:
        break
    for lane in ('A_straight', 'B_clearance'):
        f = root / lane / 'episodes_train.csv'
        sz = f.stat().st_size if f.exists() else 0
        if lane in last and sz > last[lane]:
            try:
                with open(f, 'rb') as fh:
                    fh.seek(max(0, sz - 3000))
                    step = [x for x in fh.read().decode(errors='ignore').splitlines() if x[:1].isdigit()][-1].split(',')[0]
            except Exception:
                step = '?'
            with open(root / 'logs' / f'{lane}.log', 'a') as lf:
                lf.write(f"[heartbeat {time.strftime('%H:%M:%S')}] {lane} training progressing: episodes_train.csv grew to {sz:,} bytes (step {step})\n")
        last[lane] = sz
    time.sleep(a.every)
