#!/usr/bin/env python3
"""imu_bus_check.py must FAIL when exact single-bit errors are injected into the (fake) IMU stream."""
import sys, subprocess, json, glob, os
from pathlib import Path
HERE = Path(__file__).resolve().parents[1]
code = r'''
import sys; sys.path.insert(0, %r)
import bluebot_deploy.fakes as F
orig = F.FakeIMUReader.read
n = [0]
def read(self, with_calibration=True):
    g, w, e, c = orig(self, with_calibration)
    n[0] += 1
    if n[0] %% 40 == 0: g = (g[0] + 1.28, g[1], g[2])          # bit 7 on x
    if n[0] %% 97 == 0: g = (g[0], g[1], g[2] - 327.68)        # bit 15 on z
    if n[0] == 150: w = (w[0] + 128 / 900.0, w[1], w[2])       # bit 7 on gyro x
    return g, w, e, c
F.FakeIMUReader.read = read
sys.argv = ['imu_bus_check.py', '--fake', '--seconds', '3', '--label', 'injected']
import runpy; runpy.run_path(%r, run_name='__main__')
''' % (str(HERE), str(HERE / 'imu_bus_check.py'))
p = subprocess.run([sys.executable, '-c', code], capture_output=True, text=True, cwd=HERE)
out = p.stdout + p.stderr
f = sorted(glob.glob(str(HERE / 'logs' / 'imu_bus_check_injected_*.json')))[-1]
r = json.load(open(f)); os.remove(f)
ok = (not r['pass']) and r['counts']['bit_g'] >= 8 and r['counts']['bit_w'] >= 1
print(out.strip().splitlines()[-9:][0]); print(out.strip().splitlines()[-1])
print(f"[{'PASS' if ok else 'FAIL'}] injected bit errors detected: gravity {r['counts']['bit_g']}, gyro {r['counts']['bit_w']}, invalid {r['counts']['invalid']} -> verdict FAIL as required")
sys.exit(0 if ok else 1)
