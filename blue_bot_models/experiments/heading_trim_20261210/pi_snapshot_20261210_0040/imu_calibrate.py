#!/usr/bin/env python3
"""BNO055 MOUNTING CALIBRATION, VERIFICATION AND 50 Hz STREAM TEST for the walking v2 policy.
IMU ONLY and READ-ONLY: never opens the servo serial port. Never sets frame_verified.

What the policy needs (blue_bot_rl/env.py + bluebot_deploy/controller.py, verified bit-exact against training):
  gravity  : unit gravity DIRECTION in the robot frame (x forward/toes, y toward the physical LEFT leg = servo
             IDs 5-8, z up). Upright = (0, 0, -1). 3 history frames.
  gyro     : body angular velocity in the robot frame, rad/s (then a 4 Hz low-pass, as in training).
  heading  : sin/cos of (yaw - yaw at start), counter-clockwise positive. RELATIVE only - no absolute heading,
             so magnetometer calibration is not required (the turn command is always 0).
  Training used no IMU noise or tilt bias, so the mounting must be calibrated to true upright.

    python3 imu_calibrate.py --calibrate          # 3 held poses -> imu_calibration.json (shows the result)
    python3 imu_calibrate.py --calibrate --save   # ... and write sensor_to_robot into hardware_config.json
    python3 imu_calibrate.py --verify             # corrected gravity/gyro for upright, forward, left, rotation
    python3 imu_calibrate.py --stream --seconds 20  # 50 Hz reliability: age, rejects, timing, jump diagnosis
    python3 imu_calibrate.py --mock               # all of the above with a synthetic sensor (no hardware)

Calibration math: robot z (up) = -mean gravity direction while held upright (phone level 0 deg); robot x =
gravity change of the forward tilt, made orthogonal to z; y = z x x (a PROPER rotation by construction). The
physical-left tilt must then lie along +y - otherwise the result is refused (a mirrored mapping or a tilt to
the robot's right). The rotation is fixed and saved; nothing is re-zeroed while walking.
"""
import argparse
import json
import math
import shutil
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import numpy as np  # noqa: E402

from bluebot_deploy.sensors import ImuFilter, imu_frame  # noqa: E402
from orientation_test import Recorder, ang, held, rot, unit  # noqa: E402  (reused, unchanged)

CAL_FILE = HERE / 'imu_calibration.json'
HW_FILE = HERE / 'hardware_config.json'
MIN_TILT_DEG, UPRIGHT_TOL_DEG, MAX_RETRY = 15.0, 3.0, 3
POSES = [('upright', 5.0, 'UPRIGHT: phone level on the torso top reads 0 deg in BOTH directions. Hold still.'),
         ('forward', 3.0, 'FORWARD: tilt the robot forward (toes down) ~30 deg and hold still.'),
         ('left', 3.0, "PHYSICAL LEFT: from upright, tilt toward the robot's own LEFT leg (servo IDs 5-8) ~30 deg, hold still.")]


def jsonable(o):
    """Recursively convert NumPy bools / integers / floats / arrays (and tuples) to native JSON types."""
    if isinstance(o, dict):
        return {str(k): jsonable(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [jsonable(v) for v in o]
    if isinstance(o, np.ndarray):
        return jsonable(o.tolist())
    if isinstance(o, np.bool_):
        return bool(o)
    if isinstance(o, np.integer):
        return int(o)
    if isinstance(o, np.floating):
        return float(o)
    return o


def dumps(o, **kw):
    return json.dumps(jsonable(o), **kw)


# ------------------------------------------------------------------------------------------- IMU sources
class LiveIMU:
    def __init__(self, hw):
        from bluebot_deploy.hardware_pi import IMUReader
        self.imu = IMUReader(int(hw['imu']['i2c_address'], 16))
        self.cal = None

    def read_raw(self):
        """(t, gravity, gyro, heading) or None; also refreshes the quaternion for the jump diagnosis."""
        try:
            g, w, e, self.cal = self.imu.read()
        except (OSError, RuntimeError, ValueError, TypeError):
            return None
        return time.monotonic(), g, w, (e[0] if e is not None and len(e) == 3 else None)

    def quaternion(self):
        try:
            return self.imu.sensor.quaternion
        except (OSError, RuntimeError, ValueError, TypeError):
            return None

    clock = staticmethod(time.monotonic)


class MockIMU:
    """Synthetic BNO055 (gravity reported UP, rad/s, clockwise compass) mounted with sensor->robot R_true.
    The 'operator' pose is set per prompt. Includes register spikes, heading glitches and fusion snaps."""

    def __init__(self, R_true, seed=0, left_is_right=False):
        self.R, self.rng, self.t = R_true, np.random.default_rng(seed), 1000.0
        self.pose, self.rate, self.yaw = np.eye(3), np.zeros(3), 0.0
        self.left_is_right, self.cal, self.snap = left_is_right, (3, 3, 0, 1), 0.0

    def set(self, key):
        tilts = {'upright': ([0, 0, 1], 0), 'forward': ([0, 1, 0], 30),
                 'left': ([1, 0, 0], 30 if self.left_is_right else -30)}
        axis, a = tilts.get(key, ([0, 0, 1], 0))
        self.pose, self.rate = rot(axis, math.radians(a)), np.zeros(3)

    def clock(self):
        return self.t

    def read_raw(self):
        self.t += 0.008
        if self.rng.uniform() < 0.002:                       # rare fusion correction: a 4 deg jump that settles back
            self.snap = math.radians(4 * self.rng.choice([-1, 1]))
        self.snap *= math.exp(-0.008 / 0.3)
        up_r = (rot([1, 0, 0], self.snap) @ self.pose).T @ np.array([0, 0, 1.0])
        g = self.R.T @ up_r * 9.81 + self.rng.normal(0, 0.03, 3)
        w = self.R.T @ self.rate + self.rng.normal(0, 0.004, 3)
        if self.rate[2]:
            self.yaw += self.rate[2] * 0.008
        heading = (-math.degrees(self.yaw)) % 360
        if self.rng.uniform() < 0.02:
            g = self.rng.normal(0, 30, 3)                    # register spike
        if self.rng.uniform() < 0.01:
            heading = 5759.9
        return self.t, g, w, heading

    def quaternion(self):
        return None


# ------------------------------------------------------------------------------------------- calibration
def fit(poses):
    """poses: {'upright','forward','left'} -> held() results. -> (R or None, report)."""
    z = -poses['upright']['down']
    dx = poses['forward']['down'] - poses['upright']['down']
    x = unit(dx - (dx @ z) * z)
    y = np.cross(z, x)
    R = np.array([x, y, z])
    dl = unit(poses['left']['down'] - poses['upright']['down'])
    a_y, a_x = float(dl @ y), float(dl @ x)
    rep = {'forward_tilt_deg': ang(poses['forward']['down'], poses['upright']['down']),
           'left_tilt_deg': ang(poses['left']['down'], poses['upright']['down']),
           'left_alignment': {'along_y': a_y, 'along_x': a_x}, 'det': float(np.linalg.det(R))}
    problems = []
    if rep['forward_tilt_deg'] < MIN_TILT_DEG or rep['left_tilt_deg'] < MIN_TILT_DEG:
        problems.append(f'tilts must be >= {MIN_TILT_DEG:.0f} deg (forward {rep["forward_tilt_deg"]:.0f}, left {rep["left_tilt_deg"]:.0f})')
    if a_y <= -0.8:
        problems.append("the LEFT tilt points to robot -y: either the tilt went to the robot's RIGHT (IDs 1-4) or the "
                        "data imply a mirrored mapping - refused (a mirrored frame is never valid for the BNO055)")
    elif a_y < 0.8 or abs(a_x) > 0.5:
        problems.append(f'LEFT tilt not sideways enough (along y {a_y:+.2f}, along x {a_x:+.2f}): tilt straight sideways')
    rep['problems'] = problems
    return (R if not problems and abs(rep['det'] - 1) < 1e-6 else None), rep


def capture(src, rec, key, seconds, text, prompt):
    for attempt in range(1, MAX_RETRY + 1):
        prompt(f'\n[{key}] {text}\n    Press Enter WHILE holding (recording {seconds:.0f} s)... ', key)
        r, why = held(rec.record(seconds, src.clock))
        if r is not None:
            print(f'    ok: {r["n"]} samples, spread {r["spread_deg"]:.1f} deg, gyro rms {r["gyro_rms_dps"]:.1f} deg/s')
            return r
        print(f'    REPEAT ({attempt}/{MAX_RETRY}): {why}')
    raise SystemExit(f'{key}: could not get a steady pose')


def calibrate(src, hw, prompt, save=False, out=CAL_FILE, hw_file=HW_FILE):
    rec = Recorder(hw, src.read_raw)
    for _ in range(50):
        src.read_raw()
    poses = {k: capture(src, rec, k, s, t, prompt) for k, s, t in POSES}
    R, rep = fit(poses)
    w = rep
    print('\nCALIBRATION ' + ('OK' if R is not None else 'REFUSED'))
    for p in rep['problems']:
        print('  ->', p)
    if R is None:
        return None, rep
    for k in ('upright', 'forward', 'left'):
        g = R @ poses[k]['down']
        print(f'  corrected gravity {k:8s} [{g[0]:+.3f} {g[1]:+.3f} {g[2]:+.3f}]')
    rep.update({'sensor_to_robot': np.round(R, 6).tolist(), 'created': time.strftime('%Y-%m-%dT%H:%M:%S'),
                'upright_down_sensor': poses['upright']['down'].round(6).tolist(),
                'upright_gyro_rms_dps': poses['upright']['gyro_rms_dps'], 'rejects': dict(rec.filter.rejects),
                'bno055_calibration_status': getattr(src, 'cal', None),
                'method': 'z from upright (phone level 0 deg), x from forward tilt, y = z x x; left tilt checked',
                'note': 'fixed mounting rotation; not re-zeroed during walking'})
    out.write_text(dumps(rep, indent=2) + '\n')
    print(f'  saved {out}')
    if save:
        shutil.copy(hw_file, hw_file.with_suffix('.json.bak'))
        cfg = json.loads(hw_file.read_text())
        cfg['imu']['sensor_to_robot'] = rep['sensor_to_robot']
        cfg['imu']['calibration_file'] = out.name
        cfg['imu']['calibrated'] = rep['created']
        cfg['imu']['frame_verified'] = False                   # only set by hand after --verify passes
        imu_frame(cfg)                                        # refuses anything that is not a proper rotation
        hw_file.write_text(dumps(cfg, indent=2) + '\n')
        print(f'  wrote sensor_to_robot into {hw_file.name} (backup {hw_file.with_suffix(".json.bak").name}); '
              'frame_verified stays false')
    deg = math.degrees(math.acos(float(np.clip((np.trace(R) - 1) / 2, -1, 1))))
    print(f'  rotation from identity: {deg:.1f} deg')
    return R, rep


# ------------------------------------------------------------------------------------------- verification
def verify(src, hw, prompt):
    """Corrected gravity/gyro vs ROBOT-FRAME expectations (no stored baseline)."""
    filt = ImuFilter(hw)
    R = filt.R
    for _ in range(50):
        src.read_raw()

    def grab(seconds):
        out, t_end = [], src.clock() + seconds
        while src.clock() < t_end:
            raw = src.read_raw()
            if raw is None:
                continue
            s, _ = filt.accept(raw[1], raw[2], raw[3], raw[0])
            if s is not None:
                out.append(s)
        return out

    results = {}
    for key, text in (('upright', 'UPRIGHT (phone level 0 deg), hold still'),
                      ('forward', 'FORWARD tilt ~30 deg, hold still'),
                      ('left', 'PHYSICAL LEFT tilt (toward the IDs 5-8 leg) ~30 deg, hold still')):
        prompt(f'\n[{key}] {text}. Press Enter while holding... ', key)
        s = grab(1.5)
        g = unit(np.mean([x['gravity_robot'] for x in s], 0))
        w = np.mean([x['gyro_robot'] for x in s], 0)
        if key == 'upright':
            err = ang(g, [0, 0, -1])
            ok = err <= UPRIGHT_TOL_DEG
            why = f'{err:.1f} deg from (0,0,-1), limit {UPRIGHT_TOL_DEG}'
        elif key == 'forward':
            ok = g[0] >= math.sin(math.radians(MIN_TILT_DEG)) and abs(g[1]) <= 0.5 * g[0]
            why = 'expects gravity x > 0.26 and |y| small'
        else:
            ok = g[1] >= math.sin(math.radians(MIN_TILT_DEG)) and abs(g[0]) <= 0.5 * g[1]
            why = 'expects gravity y > 0.26 and |x| small'
        print(f'    gravity [{g[0]:+.3f} {g[1]:+.3f} {g[2]:+.3f}]  gyro [{w[0]:+.3f} {w[1]:+.3f} {w[2]:+.3f}] rad/s  '
              f'-> {"PASS" if ok else "FAIL"} ({why})')
        results[key] = {'gravity_robot': g.round(4).tolist(), 'gyro_robot': w.round(4).tolist(), 'pass': ok}
    prompt('\n[rotation] From upright, press Enter, then within 3 s turn the robot COUNTER-CLOCKWISE (seen from above) '
           '~60-90 deg and stop. ', 'rotate')
    s = grab(3.0)
    t = np.array([x['stamp'] for x in s])
    w = np.array([x['gyro_robot'] for x in s])
    gint = np.degrees((0.5 * (w[1:] + w[:-1]) * np.diff(t)[:, None]).sum(0))
    yaw = np.degrees(np.unwrap([x['yaw'] for x in s]))
    dyaw = float(yaw[-10:].mean() - yaw[:10].mean())
    ok = gint[2] >= 20 and abs(gint[0]) + abs(gint[1]) <= 0.5 * gint[2] and dyaw >= 20 and 0.6 <= dyaw / gint[2] <= 1.5
    print(f'    gyro integral [{gint[0]:+.0f} {gint[1]:+.0f} {gint[2]:+.0f}] deg, yaw change {dyaw:+.0f} deg -> '
          f'{"PASS" if ok else "FAIL"} (expects +z rotation, yaw increasing by the same amount)')
    results['rotation'] = {'gyro_integral_deg': gint.round(1).tolist(), 'yaw_change_deg': dyaw, 'pass': bool(ok)}
    passed = all(r['pass'] for r in results.values())
    print(f'\nVERIFY: {"PASS" if passed else "FAIL"}  (rejections {filt.rejects})')
    return passed, results


# ------------------------------------------------------------------------------------------- 50 Hz stream
def stream(src, hw, seconds=20.0, hz=50.0, realtime=True, quat=True):
    """50 Hz loop exactly like dry_run: one IMU read per tick through ImuFilter. Records per tick: read time,
    sample age, accept/reject reason; classifies gravity_jump rejections; compares gravity with the quaternion."""
    filt = ImuFilter(hw)
    for _ in range(20):
        src.read_raw()
    dt, n = 1.0 / hz, int(seconds * hz)
    last_ok, ticks, reads, ages, periods = None, [], [], [], []
    jumps, prev_down, qdiff = [], None, []
    next_t = time.perf_counter()
    t_prev = None
    overruns = 0
    for k in range(n):
        t0 = time.perf_counter()
        if t_prev is not None:
            periods.append(t0 - t_prev)
        t_prev = t0
        raw = src.read_raw()
        t1 = time.perf_counter()
        reads.append(t1 - t0)
        why = 'read_error'
        if raw is not None:
            before = dict(filt.rejects)
            s, why = filt.accept(raw[1], raw[2], raw[3], raw[0])
            g = np.asarray(raw[1], float) if raw[1] is not None and None not in raw[1] else None
            if why == 'gravity_jump' and g is not None and prev_down is not None and np.isfinite(g).all():
                jumps.append({'k': k, 'step_deg': ang(-g, prev_down), 'norm': float(np.linalg.norm(g)),
                              'gyro_dps': float(np.degrees(np.linalg.norm(raw[2]))) if raw[2] is not None and None not in raw[2] else None})
            if s is not None:
                last_ok = s
                prev_down = s['down_sensor']
                if quat and k % 10 == 0:              # extra I2C read: only every 10th tick (outside read timing)
                    q = src.quaternion()
                    if q is not None and None not in q:
                        w_, x_, y_, z_ = q
                        # gravity direction (down) in the sensor frame from the fusion quaternion, both conventions
                        d1 = np.array([2 * (x_ * z_ - w_ * y_), 2 * (y_ * z_ + w_ * x_), 1 - 2 * (x_ * x_ + y_ * y_)])
                        qdiff.append(min(ang(d1, s['down_sensor']), ang(-d1, s['down_sensor'])))
            _ = before
        now = src.clock()
        age = (now - last_ok['stamp']) if last_ok is not None else float('inf')
        ages.append(age)
        ticks.append(why)
        if realtime:
            next_t += dt
            spare = next_t - time.perf_counter()
            if spare > 0:
                time.sleep(spare)
            else:
                overruns += 1
                next_t = time.perf_counter()
    ages_a = np.array(ages)
    stale = int((ages_a > 0.05).sum())
    # classify jump rejections: an isolated outlier (accepted again on the next tick) vs a sustained shift
    isolated = sum(1 for j in jumps if j['k'] + 1 < n and ticks[j['k'] + 1] == 'ok')
    pct = lambda a, p: float(np.percentile(a, p) * 1000) if len(a) else None
    rep = {'ticks': n, 'target_hz': hz, 'achieved_hz': (1 / float(np.mean(periods))) if periods and realtime else None,
           'overruns': overruns, 'read_ms': {'p50': pct(reads, 50), 'p95': pct(reads, 95), 'max': pct(reads, 100)},
           'sample_age_ms': {'p50': pct(ages_a[np.isfinite(ages_a)], 50), 'p95': pct(ages_a[np.isfinite(ages_a)], 95),
                             'max': float(np.max(ages_a) * 1000)},
           'stale_ticks_gt_50ms': stale, 'stale_pct': 100.0 * stale / n,
           'accepted_pct': 100.0 * ticks.count('ok') / n, 'rejects_by_reason': {r: ticks.count(r) for r in set(ticks) if r != 'ok'},
           'filter_counters': dict(filt.rejects),
           'gravity_jump_diagnosis': {
               'count': len(jumps), 'isolated_single_tick': isolated, 'sustained': len(jumps) - isolated,
               'median_step_deg': float(np.median([j['step_deg'] for j in jumps])) if jumps else None,
               'median_norm_ms2': float(np.median([j['norm'] for j in jumps])) if jumps else None,
               'median_gyro_dps': float(np.median([j['gyro_dps'] for j in jumps if j['gyro_dps'] is not None])) if jumps else None},
           'gravity_vs_quaternion_deg': {'median': float(np.median(qdiff)), 'p95': float(np.percentile(qdiff, 95))} if qdiff else None,
           'mean_corrected_gravity': unit(np.mean([last_ok['gravity_robot']], 0)).round(3).tolist() if last_ok else None,
           'bno055_calibration_status': getattr(src, 'cal', None)}
    jd = rep['gravity_jump_diagnosis']
    if jd['count']:
        jd['interpretation'] = (
            'mostly isolated single-sample outliers with near-normal |g| - register/read glitches; rejection is correct'
            if jd['isolated_single_tick'] >= 0.7 * jd['count'] else
            'mostly sustained shifts - the fusion estimate re-converging (often low accel/gyro calibration status); '
            'let the sensor calibrate (keep still, then a few slow tilts) and re-run')
    rep['pass'] = bool((not realtime or rep['achieved_hz'] >= 49.0) and rep['stale_pct'] <= 1.0
                       and rep['sample_age_ms']['max'] <= 100.0 and rep['accepted_pct'] >= 95.0)
    return rep


# ------------------------------------------------------------------------------------------- main / mock
def run_mock():
    tmp = Path('/tmp') if Path('/tmp').exists() else HERE
    import tempfile
    d = Path(tempfile.mkdtemp(dir=tmp))
    base = json.loads(HW_FILE.read_text())
    ok_all = True
    R_true = rot([0, 1, 0], math.radians(6)) @ rot([0, 0, 1], math.radians(90))      # rotated + tilted mounting
    for name, left_is_right, expect in (('A rotated 90 deg + tilted 6 deg mounting', False, True),
                                        ('B "left" tilt actually to the robot RIGHT', True, False)):
        src = MockIMU(R_true, left_is_right=left_is_right)
        hwf = d / 'hw.json'
        hwf.write_text(json.dumps(base))
        print(f'--- mock {name}')
        R, rep = calibrate(src, base, lambda msg, key: src.set(key), save=True, out=d / 'cal.json', hw_file=hwf)
        good = (R is not None) == expect
        if expect and R is not None:
            err = math.degrees(math.acos(float(np.clip((np.trace(R @ R_true.T) - 1) / 2, -1, 1))))
            good &= err < 1.0
            print(f'    recovered mounting within {err:.2f} deg')
            hw2 = json.loads(hwf.read_text())
            good &= hw2['imu']['frame_verified'] is False

            def prompt(msg, key, s=src):
                s.set(key)
                if key == 'rotate':
                    s.rate = np.array([0, 0, math.radians(30)])              # 30 deg/s CCW for the window
            passed, vres = verify(src, hw2, prompt)
            good &= passed
            # the files written by --verify / --stream must round-trip with native types (the Pi crash)
            vj = json.loads(dumps({'pass': passed, 'results': vres}))
            good &= vj['pass'] is True and all(isinstance(r['pass'], bool) for r in vj['results'].values())
            src.set('upright')
            st = stream(src, hw2, seconds=4.0, realtime=False, quat=False)
            print(f'    stream: accepted {st["accepted_pct"]:.1f}%, stale {st["stale_pct"]:.1f}%, jumps {st["gravity_jump_diagnosis"]}')
            good &= st['pass']
            sj = json.loads(dumps(st))
            good &= isinstance(sj['pass'], bool) and isinstance(sj['stale_pct'], float) and '"True"' not in dumps(st)
            cj = json.loads((d / 'cal.json').read_text())
            good &= isinstance(cj['det'], float) and isinstance(cj['sensor_to_robot'][0][0], float)
            print(f'    JSON round-trip (verify/stream/calibration files): {"ok" if good else "PROBLEM"}')
        ok_all &= good
        print(f'[{"OK" if good else "UNEXPECTED"}] {name}: calibration {"accepted" if R is not None else "refused"} '
              f'(expected {"accepted" if expect else "refused"})')
    try:
        imu_frame({'imu': {'sensor_to_robot': [[1, 0, 0], [0, -1, 0], [0, 0, 1]]}})
        ok_all = False
        print('[UNEXPECTED] mirrored mapping accepted')
    except ValueError:
        print('[OK] C mirrored (det -1) mapping refused by the config loader')
    print('MOCK IMU CALIBRATION:', 'ALL AS EXPECTED' if ok_all else 'PROBLEM')
    return ok_all


def main():
    ap = argparse.ArgumentParser()
    g = ap.add_mutually_exclusive_group(required=True)
    for m in ('calibrate', 'verify', 'stream', 'mock'):
        g.add_argument(f'--{m}', action='store_true')
    ap.add_argument('--save', action='store_true', help='with --calibrate: write sensor_to_robot into hardware_config.json')
    ap.add_argument('--seconds', type=float, default=20.0)
    args = ap.parse_args()
    if args.mock:
        sys.exit(0 if run_mock() else 1)
    hw = json.loads(HW_FILE.read_text())
    src = LiveIMU(hw)
    prompt = lambda msg, key: input(msg)
    print('IMU-only, read-only: the servo bus is not opened.')
    if args.calibrate:
        calibrate(src, hw, prompt, save=args.save)
    elif args.verify:
        passed, res = verify(src, hw, prompt)
        out = HERE / 'logs' / f'imu_verify_{time.strftime("%Y%m%d_%H%M%S")}.json'
        out.parent.mkdir(exist_ok=True)
        out.write_text(dumps({'pass': passed, 'results': res, 'sensor_to_robot': hw['imu']['sensor_to_robot'],
                                   'frame_verified_in_config': hw['imu']['frame_verified']}, indent=2) + '\n')
        print(f'saved {out}' + ('  -> after a second PASS you may set "frame_verified": true by hand' if passed else ''))
    else:
        print(f'50 Hz IMU stream test, {args.seconds:.0f} s: keep the robot still or move it slowly')
        rep = stream(src, hw, args.seconds)
        out = HERE / 'logs' / f'imu_stream_{time.strftime("%Y%m%d_%H%M%S")}.json'
        out.parent.mkdir(exist_ok=True)
        out.write_text(dumps(rep, indent=2) + '\n')
        print(dumps(rep, indent=2))
        print(f'STREAM: {"PASS" if rep["pass"] else "FAIL"}  saved {out}')


if __name__ == '__main__':
    main()
