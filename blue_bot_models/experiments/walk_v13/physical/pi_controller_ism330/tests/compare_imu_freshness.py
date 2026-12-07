#!/usr/bin/env python3
"""IMU freshness strategies on IDENTICAL simulated BNO055 streams (numpy only, no hardware, no training).

All strategies use the SAME filter (sensors.ImuFilter v2, as deployed in walk_v2_goal2_imu_fix_stage); only the
controller's freshness policy differs:
  A_50   hold the last accepted gravity sample; stale stop if it is > 50 ms old            (current)
  B_75   same, 75 ms
  C_100  same, 100 ms (diagnostic only)
  D_split  orientation = last TRUSTED gravity propagated with every valid gyro reading since (the filter's gyro-tracked
         reference); stop if the newest valid GYRO is > 50 ms old, OR the last trusted gravity is > 150 ms old, OR the
         rotation integrated since it exceeds 20 deg (low confidence). Measurement stamps are never refreshed.
Every strategy keeps the 15 deg tilt stop (on the orientation it uses) and the 3 rad/s body-rotation stop (on the newest
gyro it has: A-C only see gyro with ACCEPTED samples, D sees every valid gyro).

Stream: reads every 13 ms (+-1 ms; ~77 Hz as measured on the Pi), walking-like motion, gravity noise 0.2 deg, gyro noise
0.01 rad/s; consumer ticks at 50 Hz. 150 seeded runs per scenario. Metrics:
  false stop     any stop in a scenario where the robot is fine and data recovers (glitches, steps, delays)
  missed / late  fall scenarios: no stop before the TRUE tilt reaches 20 deg (missed), detection delay after the true
                 tilt crosses 15 deg
  fault latency  sustained failure / frozen sensor: stop time after the fault
  max error      largest angle between the orientation a strategy uses and the truth, while still running

    python3 tests/compare_imu_freshness.py
"""
import math
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE))
import numpy as np  # noqa: E402

from bluebot_deploy.sensors import ImuFilter  # noqa: E402

HW = {'imu': {'sensor_to_robot': np.eye(3).tolist(), 'gyro_units': 'rad/s', 'heading_units': 'deg', 'yaw_sign': -1}}
TILT, GYRO_MAX, T = 15.0, 3.0, 2.4
STRATS = {'A_50': ('hold', 0.050), 'B_75': ('hold', 0.075), 'C_100': ('hold', 0.100), 'D_split': ('split', 0.050)}
SPLIT_G_MAX, SPLIT_ROT_MAX = 0.150, 20.0
N = 150


def down_of(roll, pitch):
    return np.array([math.sin(pitch), math.sin(roll) * math.cos(pitch), -math.cos(roll) * math.cos(pitch)])


def motion(t, sc):
    roll = math.radians(3.0) * math.sin(2 * math.pi * t / 0.514)
    pitch = math.radians(1.5) * math.sin(2 * math.pi * t / 0.257)
    rr = math.radians(3.0) * 2 * math.pi / 0.514 * math.cos(2 * math.pi * t / 0.514)
    pr = math.radians(1.5) * 2 * math.pi / 0.257 * math.cos(2 * math.pi * t / 0.257)
    yr = 1.4 * math.sin(2 * math.pi * t / 0.514)
    t0 = 1.0
    if sc in ('fall', 'fall_gravity_rejected', 'fall_slow_reads') and t > t0:     # falling forward, 12 rad/s^2
        dt = t - t0
        pitch += 0.5 * 12.0 * dt * dt
        pr += 12.0 * dt
    if sc == 'slow_tilt_past_15' and t > t0:                                       # leaning over at 15 deg/s
        dt = t - t0
        pitch += math.radians(15.0) * dt
        pr += math.radians(15.0)
    return roll, pitch, np.array([-rr, pr, yr])


def true_tilt(t, sc):
    r, p, _ = motion(t, sc)
    return math.degrees(math.acos(min(1.0, math.cos(r) * math.cos(p))))


def stream(rng, sc):
    """[(stamp, kind, gravity_sensor, gyro, true_down)] kind 'ok' | 'glitch' | 'fail'"""
    out, t, i = [], 0.0, 0
    period = 0.016 if sc in ('slow_reads', 'fall_slow_reads') else 0.013
    fault_t = rng.uniform(0.7, 1.3)
    fault_i = None
    frozen = None
    while t < T:
        t += period + rng.uniform(-0.001, 0.001)
        if sc == 'sched_delays' and rng.uniform() < 0.03:                         # thread starts late (GIL / CPU)
            t += rng.uniform(0.010, 0.030)
        roll, pitch, w = motion(t, sc)
        d = down_of(roll, pitch)
        noise = rng.normal(0, math.radians(0.2), 3)
        dn = d + np.cross(noise, d)
        dn /= np.linalg.norm(dn)
        wm = w + rng.normal(0, 0.01, 3)
        if fault_i is None and t >= fault_t:
            fault_i = i
        j = i - fault_i if fault_i is not None else -1
        kind = 'ok'

        def corrupt(v, lo=8, hi=40):
            ax = rng.normal(size=3)
            ax -= (ax @ v) * v
            ax /= np.linalg.norm(ax)
            a = math.radians(rng.uniform(lo, hi))
            return v * math.cos(a) + np.cross(ax, v) * math.sin(a)
        if sc == 'glitch1' and j == 0 or sc == 'glitch3' and 0 <= j < 3:
            dn, kind = corrupt(dn), 'glitch'
        elif sc in ('fail3', 'fail6') and 0 <= j < int(sc[-1]):
            kind = 'fail'
        elif sc == 'sustained_fail' and j >= 0:
            kind = 'fail'
        elif sc == 'frozen' and j >= 0:
            if frozen is None:
                frozen = (dn.copy(), wm.copy())
            dn, wm = frozen
        elif sc == 'jump_8_5' and j >= 0:                                          # persistent unexplained 8.5 deg step
            ax = np.array([1.0, 0.0, 0.0])
            a = math.radians(8.5)
            dn = dn * math.cos(a) + np.cross(ax, dn) * math.sin(a) + ax * (ax @ dn) * (1 - math.cos(a))
        elif sc == 'fall_gravity_rejected' and t > 1.12 and t < 1.20:            # BNO gravity garbled DURING the fall
            dn, kind = corrupt(dn, 6, 12), 'glitch'
        out.append((t, kind, -9.81 * dn, wm, d))
        i += 1
    return out, fault_t


def run(strategy, seq, sc, fault_t):
    mode, tmax = STRATS[strategy]
    f = ImuFilter(HW)
    last_acc = last_gyro = None
    est, gyro_now = None, np.zeros(3)
    stop_t, stop_why, max_err = None, '', 0.0
    tick = 0.0045
    k = 0
    while tick < T and stop_t is None:
        while k < len(seq) and seq[k][0] <= tick:                                # samples that arrived before this tick
            stamp, kind, g, w, true_d = seq[k]
            k += 1
            if kind == 'fail':
                continue
            r, why = f.accept(g.tolist(), w.tolist(), 100.0, stamp)
            w_ok = f.gyro_ok(w.tolist())
            if r is not None:
                last_acc = stamp
                if mode == 'hold':
                    est, gyro_now = np.asarray(r['gravity_robot']), np.asarray(r['gyro_robot'])
            if mode == 'split' and w_ok is not None and why != 'repeat':
                last_gyro, gyro_now = stamp, w_ok
            if mode == 'split' and f.prop is not None:
                est = f.prop.copy()
        if est is not None:
            t_true = tick
            r_, p_, _ = motion(t_true, sc)
            max_err = max(max_err, math.degrees(math.acos(float(np.clip(est @ down_of(r_, p_), -1, 1)))))
            tilt = math.degrees(math.acos(float(np.clip(-est[2], -1, 1))))
            if mode == 'hold' and tick - last_acc > tmax:
                stop_t, stop_why = tick, 'stale'
            elif mode == 'split' and (last_gyro is None or tick - last_gyro > tmax):
                stop_t, stop_why = tick, 'gyro stale'
            elif mode == 'split' and tick - last_acc > SPLIT_G_MAX:
                stop_t, stop_why = tick, 'gravity stale'
            elif mode == 'split' and f.rot_deg > SPLIT_ROT_MAX:
                stop_t, stop_why = tick, 'low confidence'
            elif tilt > TILT:
                stop_t, stop_why = tick, 'tilt'
            elif float(np.linalg.norm(gyro_now)) > GYRO_MAX:
                stop_t, stop_why = tick, 'rotation'
        tick += 0.020
    return stop_t, stop_why, max_err


FINE = ['clean', 'glitch1', 'glitch3', 'jump_8_5', 'sched_delays', 'slow_reads', 'fail3']
FALLS = ['fall', 'fall_gravity_rejected', 'fall_slow_reads', 'slow_tilt_past_15']
FAULTS = ['fail6', 'sustained_fail', 'frozen']


def main():
    res = {}
    only = sys.argv[1:]
    global FINE, FALLS, FAULTS
    if only:
        FINE, FALLS, FAULTS = [x for x in FINE if x in only], [x for x in FALLS if x in only], [x for x in FAULTS if x in only]
    for sc in FINE + FALLS + FAULTS:
        for st in STRATS:
            rows = []
            for seed in range(N):
                seq, fault_t = stream(np.random.default_rng(seed), sc)
                rows.append(run(st, seq, sc, fault_t) + (fault_t,))
            res[(sc, st)] = rows
    print('FALSE STOPS where the robot is fine and data recovers (runs with any stop / 150) | max orientation error p95 (deg)')
    print(f"{'scenario':16s} " + ' '.join(f'{s:>18s}' for s in STRATS))
    for sc in FINE:
        cells = []
        for st in STRATS:
            R = res[(sc, st)]
            cells.append(f"{sum(r[0] is not None for r in R):3d} | {np.percentile([r[2] for r in R], 95):5.1f} deg")
        print(f'{sc:16s} ' + ' '.join(f'{c:>18s}' for c in cells))
    print('\nFALLS: missed (no stop before true tilt 20 deg) / detection delay after true 15 deg (mean, max ms) / stop reasons')
    for sc in FALLS:
        cells = []
        for st in STRATS:
            R = res[(sc, st)]
            dl, miss, why = [], 0, {}
            for stop_t, w, _, _ in R:
                cross = next((t for t in np.arange(1.0, T, 0.0005) if true_tilt(t, sc) > 15.0), None)
                at20 = next((t for t in np.arange(1.0, T, 0.0005) if true_tilt(t, sc) > 20.0), T)
                if stop_t is None or stop_t > at20:
                    miss += 1
                else:
                    dl.append(1000 * (stop_t - cross))
                why[w] = why.get(w, 0) + 1
            top = max(why, key=why.get)
            cells.append(f"miss {miss:2d} {np.mean(dl):4.0f}/{max(dl):4.0f}ms {top[:6]}" if dl else f'miss {miss}')
        print(f'{sc:22s} ' + ' '.join(f'{c:>24s}' for c in cells))
    print('\nSENSOR FAULTS: stopped runs / stop latency after the fault (mean, max ms)')
    for sc in FAULTS:
        cells = []
        for st in STRATS:
            R = res[(sc, st)]
            lat = [1000 * (s - ft) for s, _, _, ft in R if s is not None and s > ft]
            cells.append(f"{len(lat):3d}/150 {np.mean(lat):4.0f}/{max(lat):4.0f}" if lat else f'{0:3d}/150')
        print(f'{sc:16s} ' + ' '.join(f'{c:>18s}' for c in cells))
    return res


if __name__ == '__main__':
    main()
