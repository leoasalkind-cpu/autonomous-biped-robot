#!/usr/bin/env python3
"""ISM330DHCX (SPI0 CE0, /dev/spidev0.0) robot-frame check for the walking policy's inputs. READ-ONLY toward the robot: it never opens
the servo bus, never imports any motor code and sends nothing to a servo. It is the only SPI reader while it runs (takes the shared
bluebot 'IMU' device lock and refuses if any other process has /dev/spidev0.0 open). The IMU's own rate/range registers are set for the
capture and restored afterwards.

Policy convention (deploy_config.json): robot frame x forward, y left, z up; observation gravity_robot = UNIT GRAVITY DIRECTION
(upright = [0, 0, -1]); gyro_robot in rad/s (right-handed: +z = turning left). Stops: tilt = angle between gravity_robot and [0,0,-1],
heading = integrated gyro yaw, IMU freshness <= 50 ms.

    imu_frame_check.py identity                      # WHO_AM_I, sample timing (no pose needed)
    imu_frame_check.py still   [--seconds 3]         # robot UPRIGHT and still: defines 'up' (sensor axis), gyro bias
    imu_frame_check.py pitch                         # waits for a still pose tilted >= 12 deg, checks it is NOSE-DOWN (+x gravity)
    imu_frame_check.py roll                          # waits for a still pose tilted >= 12 deg, checks LEFT-SIDE-DOWN (+y gravity)
    imu_frame_check.py yaw                           # waits for a turn, then stillness; checks a LEFT turn integrates positive
    imu_frame_check.py tiltstop                      # streams tilt; reports when the 15.0 deg stop condition latches (no motors)
Results append to ~/v13_imu/imu_frame_check.jsonl; the mounting found by 'still' is kept in ~/v13_imu/frame.json.
"""
import argparse
import json
import math
import os
import struct
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path.home() / 'bluebot-peripherals'))
import devices  # noqa: E402  (shared one-owner-per-device locks used by the hub and MCP server)

DEV = '/dev/spidev0.0'
OUT = Path.home() / 'v13_imu'
FRAME = OUT / 'frame.json'
G_LSB = 0.0175            # dps/LSB at +-500 dps
A_LSB = 0.000122          # g/LSB at +-4 g
FRESH_S = 0.050
TILT_STOP_DEG = 15.0
FORWARD_AXIS = '+x'       # sensors.local.json forward_axis (verified here by 'pitch')


def rd(spi, reg, n=1):
    return bytes(spi.xfer2([reg | 0x80] + [0] * n)[1:])


class Imu:
    def __enter__(self):
        import spidev
        self.own = devices.acquire('IMU', DEV, 'V13 IMU frame check (no motors)')
        self.spi = spidev.SpiDev()
        self.spi.open(0, 0)
        self.spi.mode, self.spi.max_speed_hz = 0, 1_000_000
        who = rd(self.spi, 0x0F)[0]
        if who != 0x6B:
            raise SystemExit(f'WHO_AM_I {who:#04x}, expected 0x6b (ISM330DHCX)')
        self.saved = {r: rd(self.spi, r)[0] for r in (0x12, 0x10, 0x11)}
        for r, v in ((0x12, self.saved[0x12] | 0x44), (0x10, 0x48), (0x11, 0x44)):   # BDU+IF_INC; XL 104 Hz +-4 g; G 104 Hz +-500 dps
            self.spi.xfer2([r, v])
        time.sleep(0.15)
        return self

    def __exit__(self, *a):
        try:
            for r, v in self.saved.items():
                self.spi.xfer2([r, v])
        finally:
            self.spi.close()
            self.own.release()

    def sample(self):
        """(t, gyro_dps[3], accel_g[3]) in the SENSOR frame; raises if no fresh sample within the 50 ms freshness limit."""
        t0 = time.monotonic()
        while time.monotonic() - t0 < FRESH_S:
            if rd(self.spi, 0x1E)[0] & 3 == 3:
                raw = struct.unpack('<6h', rd(self.spi, 0x22, 12))
                if max(map(abs, raw)) >= 32760:
                    raise RuntimeError('IMU saturated')
                return time.monotonic(), np.array(raw[:3]) * G_LSB, np.array(raw[3:]) * A_LSB
            time.sleep(0.001)
        raise RuntimeError(f'no fresh IMU sample within {FRESH_S * 1000:.0f} ms (freshness check)')


def axis_vec(s):
    v = np.zeros(3)
    v['xyz'.index(s[1])] = 1.0 if s[0] == '+' else -1.0
    return v


def rot():
    """sensor -> robot rotation from frame.json (rows = robot x, y, z expressed in sensor axes)."""
    f = json.loads(FRAME.read_text())
    return np.array(f['R_sensor_to_robot'])


def log(rec):
    OUT.mkdir(exist_ok=True)
    rec['time'] = time.strftime('%Y-%m-%d %H:%M:%S')
    with open(OUT / 'imu_frame_check.jsonl', 'a') as f:
        f.write(json.dumps(rec) + '\n')
    print(json.dumps(rec, indent=1))


def capture(imu, seconds):
    S, last, gaps = [], None, []
    t_end = time.monotonic() + seconds
    while time.monotonic() < t_end:
        t, g, a = imu.sample()
        if last is not None:
            gaps.append(t - last)
        last = t
        S.append((t, g, a))
    return S, np.array(gaps)


def still_window(S, n=80):
    g = np.array([s[1] for s in S[-n:]])
    a = np.array([s[2] for s in S[-n:]])
    return g.std(0).max() < 1.5 and a.std(0).max() < 0.02 and np.linalg.norm(g.mean(0)) < 3.0, g.mean(0), a.mean(0)


def wait_pose(imu, R, bias, min_tilt, timeout=150):
    """stream until the robot has been tilted >= min_tilt and held still ~0.8 s; returns robot-frame gravity direction and tilt."""
    S, t0, peak = [], time.monotonic(), 0.0
    while time.monotonic() - t0 < timeout:
        S.append(imu.sample())
        a = S[-1][2]
        grav = -(R @ a) / np.linalg.norm(a)
        tilt = math.degrees(math.acos(np.clip(-grav[2], -1, 1)))
        peak = max(peak, tilt)
        if len(S) >= 80 and tilt >= min_tilt:
            ok, gm, am = still_window(S)
            if ok:
                gr = -(R @ am) / np.linalg.norm(am)
                return gr, math.degrees(math.acos(np.clip(-gr[2], -1, 1))), R @ (gm - bias)
    raise SystemExit(f'timed out: no still pose tilted >= {min_tilt} deg within {timeout} s (peak tilt seen {peak:.1f} deg)')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('step', choices=['identity', 'still', 'pitch', 'roll', 'yaw', 'tiltstop', 'record'])
    ap.add_argument('--seconds', type=float, default=3.0)
    ap.add_argument('--timeout', type=float, default=150.0)
    ap.add_argument('--expect', choices=['pitch', 'roll'], help='record: judge the steadiest strongly tilted 0.5 s window')
    a = ap.parse_args()
    if a.step == 'record':
        f = json.loads(FRAME.read_text())
        R, bias = np.array(f['R_sensor_to_robot']), np.array(f['gyro_bias_dps'])
        with Imu() as imu:
            S, gaps = capture(imu, a.seconds)
        t = np.array([s[0] for s in S]) - S[0][0]
        acc = np.array([s[2] for s in S])
        gyr = np.array([R @ (s[1] - bias) for s in S])
        grav = -(acc @ R.T) / np.linalg.norm(acc, axis=1)[:, None]
        tilt = np.degrees(np.arccos(np.clip(-grav[:, 2], -1, 1)))
        stamp = time.strftime('%H%M%S')
        np.savez(OUT / f'record_{a.expect or "raw"}_{stamp}.npz', t=t, acc=acc, gyro_robot_dps=gyr, gravity_robot=grav, tilt_deg=tilt)
        n = 50
        best = None
        for i in range(0, len(S) - n, 5):
            w = slice(i, i + n)
            rate = float(np.linalg.norm(gyr[w], axis=1).max())
            if tilt[w].min() >= 8 and rate < 15 and (best is None or tilt[w].mean() > best[1]):
                best = (i, float(tilt[w].mean()), rate)
        rec = {'step': f'record:{a.expect}', 'seconds': a.seconds, 'samples': len(S), 'gap_ms_max': round(gaps.max() * 1000, 2),
               'freshness_pass': bool(gaps.max() <= FRESH_S), 'max_tilt_deg': round(float(tilt.max()), 1),
               'heading_deg_end': round(float(np.sum(0.5 * (gyr[1:, 2] + gyr[:-1, 2]) * np.diff(t))), 1),
               'heading_deg_by_second': [round(float(np.sum((0.5 * (gyr[1:, 2] + gyr[:-1, 2]) * np.diff(t))[t[1:] < k + 1])), 1) for k in range(int(a.seconds))],
               'tilt_deg_by_second': [round(float(tilt[(t >= k) & (t < k + 1)].mean()), 1) for k in range(int(a.seconds)) if ((t >= k) & (t < k + 1)).any()]}
        if best:
            g = grav[best[0]:best[0] + n].mean(0)
            rec.update({'held_window_t_s': round(float(t[best[0]]), 2), 'held_tilt_deg': round(best[1], 1), 'held_max_rate_dps': round(best[2], 1),
                        'gravity_robot': g.round(4).tolist()})
            if a.expect:
                k = 0 if a.expect == 'pitch' else 1
                rec['expected'] = 'gravity_robot x > 0 (nose down)' if k == 0 else 'gravity_robot y > 0 (left side down)'
                rec['pass'] = bool(g[k] > 0.15 and abs(g[1 - k]) < 0.5 * g[k])
        else:
            rec['pass'] = False
            rec['why'] = 'no 0.5 s window tilted >= 8 deg with body rate < 15 dps'
        log(rec)
        return
    with Imu() as imu:
        if a.step == 'identity':
            S, gaps = capture(imu, 2.0)
            log({'step': 'identity', 'who_am_i': '0x6b', 'samples': len(S), 'rate_hz': round(len(S) / 2.0, 1),
                 'gap_ms_max': round(gaps.max() * 1000, 2), 'gap_ms_median': round(float(np.median(gaps)) * 1000, 2),
                 'fresh_limit_ms': FRESH_S * 1000, 'freshness_pass': bool(gaps.max() <= FRESH_S)})
            return
        if a.step == 'still':
            S, gaps = capture(imu, a.seconds)
            ok, gm, am = still_window(S, n=len(S))
            if not ok:
                raise SystemExit('movement detected - hold the robot upright and still, then rerun')
            up_s = am / np.linalg.norm(am)                       # accelerometer at rest points UP (specific force)
            k = int(np.argmax(np.abs(up_s)))
            fwd = axis_vec(FORWARD_AXIS)
            if abs(fwd @ up_s) > 0.5:
                raise SystemExit(f'forward_axis {FORWARD_AXIS} is vertical in this mounting (up = sensor {up_s.round(3)})')
            x = fwd - (fwd @ up_s) * up_s
            x /= np.linalg.norm(x)
            y = np.cross(up_s, x)
            R = np.stack([x, y, up_s])
            mis = math.degrees(math.acos(min(1.0, abs(up_s[k]))))
            FRAME.parent.mkdir(exist_ok=True)
            FRAME.write_text(json.dumps({'R_sensor_to_robot': R.tolist(), 'up_sensor': up_s.tolist(), 'gyro_bias_dps': gm.tolist(),
                                         'forward_axis': FORWARD_AXIS, 'up_axis_nearest': ('+' if up_s[k] > 0 else '-') + 'xyz'[k],
                                         'board_tilt_from_axis_deg': mis, 'time': time.strftime('%Y-%m-%d %H:%M:%S')}, indent=1))
            grav = -(R @ am) / np.linalg.norm(am)
            log({'step': 'still', 'pass': bool(np.allclose(grav, [0, 0, -1], atol=0.02)), 'gravity_robot': grav.round(4).tolist(),
                 'accel_norm_g': round(float(np.linalg.norm(am)), 4), 'up_axis_nearest': ('+' if up_s[k] > 0 else '-') + 'xyz'[k],
                 'board_tilt_from_that_axis_deg': round(mis, 2), 'gyro_bias_dps': gm.round(3).tolist(),
                 'gyro_noise_dps': np.array([s[1] for s in S]).std(0).round(3).tolist(), 'samples': len(S),
                 'gap_ms_max': round(gaps.max() * 1000, 2), 'freshness_pass': bool(gaps.max() <= FRESH_S)})
            return
        f = json.loads(FRAME.read_text())
        R, bias = np.array(f['R_sensor_to_robot']), np.array(f['gyro_bias_dps'])
        if a.step in ('pitch', 'roll'):
            gr, tilt, _ = wait_pose(imu, R, bias, 12.0)
            want = 0 if a.step == 'pitch' else 1
            other = 1 - want
            ok = gr[want] > 0.15 and abs(gr[other]) < 0.5 * gr[want]
            log({'step': a.step, 'expected': 'gravity_robot x > 0 (nose down)' if a.step == 'pitch' else 'gravity_robot y > 0 (left side down)',
                 'pass': bool(ok), 'gravity_robot': gr.round(4).tolist(), 'tilt_deg': round(tilt, 1)})
            return
        if a.step == 'yaw':
            S, t0, yaw, moving, still_n, peak = [], time.monotonic(), 0.0, False, 0, 0.0
            last = None
            while time.monotonic() - t0 < 150:
                t, g, acc = imu.sample()
                w = R @ (g - bias)
                if last is not None:
                    yaw += w[2] * (t - last)
                last = t
                peak = max(peak, abs(w[2]))
                if abs(w[2]) > 20:
                    moving = True
                still_n = still_n + 1 if np.linalg.norm(w) < 3 else 0
                if moving and still_n > 100:
                    break
                if not moving:
                    yaw = 0.0
            else:
                raise SystemExit(f'timed out: no complete turn seen (peak yaw rate {peak:.0f} dps)')
            log({'step': 'yaw', 'expected': 'left (counter-clockwise from above) quarter turn -> about +90 deg', 'yaw_deg': round(yaw, 1),
                 'peak_rate_dps': round(peak, 1), 'pass': bool(60 <= yaw <= 120)})
            return
        if a.step == 'tiltstop':
            t0, latched, maxt = time.monotonic(), None, 0.0
            while time.monotonic() - t0 < a.timeout:
                t, g, acc = imu.sample()
                gr = -(R @ acc) / np.linalg.norm(acc)
                tilt = math.degrees(math.acos(np.clip(-gr[2], -1, 1)))
                maxt = max(maxt, tilt)
                if tilt > TILT_STOP_DEG:
                    latched = {'tilt_deg': round(tilt, 2), 'gravity_robot': gr.round(4).tolist(), 't_s': round(t - t0, 2)}
                    break
            log({'step': 'tiltstop', 'threshold_deg': TILT_STOP_DEG, 'latched': latched, 'max_tilt_seen_deg': round(maxt, 2),
                 'pass': latched is not None, 'note': 'stand-in for the controller stop (the walking controller is not on this drive); raw accel tilt, no filter'})


if __name__ == '__main__':
    main()
