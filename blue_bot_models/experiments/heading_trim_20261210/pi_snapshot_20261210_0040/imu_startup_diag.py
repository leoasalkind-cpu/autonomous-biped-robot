#!/usr/bin/env python3
"""Reproduce ISM330Reader's start-up movement check WITHOUT changing it, and report every criterion per axis.
No servo port is opened and no motor code is imported. Thresholds are read from ism330.py's own check (unchanged):
    gyro:  max over samples of |w - mean(w)| (vector norm, deg/s)          must be <= 4.0
    accel: per-axis standard deviation (g)                                 must be <= 0.02
    accel: | |mean(a)| - 1 g |                                             must be <= 0.08
    python3 imu_startup_diag.py [--trials 5] [--seconds 1.0]
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np

import sys
sys.path.insert(0, str(Path(__file__).resolve().parent))
from bluebot_deploy import ism330  # noqa: E402

GYRO_MAX_DEV_DPS, ACC_STD_MAX_G, ACC_NORM_TOL_G = 4.0, 0.02, 0.08     # copied from ISM330Reader._startup (unchanged)


class Diag(ism330.ISM330Reader):
    def _startup(self, seconds):                       # record instead of raising; the real reader is untouched
        self.diag = []
        self.bias, self.up, self.heading_cw_deg, self.t = np.zeros(3), np.array([0, 0, 1.0]), 0.0, time.monotonic()


def trial(r, seconds):
    S, t_end = [], time.monotonic() + seconds
    while time.monotonic() < t_end:
        S.append(r._sample())
    w = np.degrees(np.array([s[1] for s in S]))
    a = np.array([s[2] for s in S])
    dev = w - w.mean(0)
    norm_dev = np.linalg.norm(dev, axis=1)
    k = int(np.argmax(norm_dev))
    gyro_axis = 'xyz'[int(np.argmax(np.abs(dev[k])))]
    res = {'samples': len(S),
           'gyro_max_dev_dps': round(float(norm_dev.max()), 3), 'gyro_threshold_dps': GYRO_MAX_DEV_DPS,
           'gyro_max_dev_per_axis_dps': np.abs(dev).max(0).round(3).tolist(), 'gyro_std_per_axis_dps': w.std(0).round(3).tolist(),
           'gyro_peak_axis_sensor': gyro_axis, 'gyro_peak_t_s': round(S[k][0] - S[0][0], 3),
           'accel_std_per_axis_g': a.std(0).round(4).tolist(), 'accel_std_threshold_g': ACC_STD_MAX_G,
           'accel_norm_g': round(float(np.linalg.norm(a.mean(0))), 4), 'accel_norm_tolerance_g': ACC_NORM_TOL_G}
    fails = []
    if norm_dev.max() > GYRO_MAX_DEV_DPS:
        fails.append(f'gyro deviation {norm_dev.max():.2f} dps > {GYRO_MAX_DEV_DPS} (largest on sensor {gyro_axis})')
    for i, ax in enumerate('xyz'):
        if a[:, i].std() > ACC_STD_MAX_G:
            fails.append(f'accel std {ax} {a[:, i].std():.4f} g > {ACC_STD_MAX_G}')
    if abs(np.linalg.norm(a.mean(0)) - 1) > ACC_NORM_TOL_G:
        fails.append(f'accel norm {np.linalg.norm(a.mean(0)):.3f} g outside 1 +- {ACC_NORM_TOL_G}')
    res['would_reject'] = fails
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--trials', type=int, default=5)
    ap.add_argument('--seconds', type=float, default=1.0)
    a = ap.parse_args()
    r = Diag()
    try:
        out = [trial(r, a.seconds) for _ in range(a.trials)]
    finally:
        r.close()
    rep = {'time': time.strftime('%Y-%m-%d %H:%M:%S'), 'trials': out,
           'rejected': sum(bool(o['would_reject']) for o in out), 'of': len(out)}
    (Path(__file__).resolve().parent / 'logs').mkdir(exist_ok=True)
    (Path(__file__).resolve().parent / 'logs' / f"imu_startup_diag_{time.strftime('%Y%m%d_%H%M%S')}.json").write_text(json.dumps(rep, indent=1))
    print(json.dumps(rep, indent=1))


if __name__ == '__main__':
    main()
