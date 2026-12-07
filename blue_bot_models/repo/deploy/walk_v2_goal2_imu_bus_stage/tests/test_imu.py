#!/usr/bin/env python3
"""IMU filter / frame / stale-handling unit tests (numpy only - runs on the Mac and the Pi).

    python3 tests/test_imu.py
"""
import json
import math
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE))

import numpy as np  # noqa: E402

from bluebot_deploy.safety import SafetyMonitor  # noqa: E402
from bluebot_deploy.sensors import ImuFilter, imu_frame, imu_to_robot  # noqa: E402
from bluebot_deploy.servo_map import ServoMap  # noqa: E402

HW = {'imu': {'sensor_to_robot': np.eye(3).tolist(), 'gyro_units': 'rad/s', 'heading_units': 'deg', 'yaw_sign': -1}}
OK = []


def check(name, cond):
    OK.append(bool(cond))
    print(f'[{"PASS" if cond else "FAIL"}] {name}')


def main():
    # frame: proper rotations accepted, reflections rejected, same rotation for gravity and gyro
    try:
        imu_frame({'imu': {'sensor_to_robot': [[1, 0, 0], [0, -1, 0], [0, 0, 1]]}})
        refl = False
    except ValueError:
        refl = True
    check('Y-only flip (det -1) rejected', refl)
    Rz = [[0, -1, 0], [1, 0, 0], [0, 0, 1]]
    hw = {'imu': {**HW['imu'], 'sensor_to_robot': Rz}}
    g, w, yaw = imu_to_robot(hw, [9.81, 0, 0], [0.5, 0, 0], 90.0)
    check('gravity and gyro use the same rotation', np.allclose(g, [0, -1, 0]) and np.allclose(w, [0, 0.5, 0]))
    check('BNO055 up-convention: level sensor -> gravity_robot [0,0,-1]', np.allclose(imu_to_robot(HW, [0, 0, 9.81], [0, 0, 0], 0)[0], [0, 0, -1]))
    check('compass heading 90 (clockwise) -> yaw -90 deg (counter-clockwise positive)', abs(math.degrees(yaw) + 90) < 1e-9)

    f = ImuFilter(HW)
    t = 0.0
    good = lambda: f.accept([0.1, 0.0, 9.8], [0.0, 0.0, 0.0], 10.0, t)
    s, r = good()
    check('normal sample accepted', s is not None and r == 'ok')
    bad_cases = {'missing_field': ([None, 0, 9.8], [0, 0, 0], 10.0), 'non_finite': ([np.nan, 0, 9.8], [0, 0, 0], 10.0),
                 'gravity_norm': ([0, 0, 0.0], [0, 0, 0], 10.0), 'gravity_norm ': ([0, 0, 25.0], [0, 0, 0], 10.0),
                 'gyro_range': ([0, 0, 9.8], [50, 0, 0], 10.0)}
    for why, (gv, wv, hd) in bad_cases.items():
        t += 0.02
        s, r = f.accept(gv, wv, hd, t)
        check(f'rejects {why.strip()}', s is None and r == why.strip())
    t += 0.02
    s, r = f.accept([0.1, 0.0, 9.8], [0, 0, 0], 5759.9, t)        # heading glitch seen on the Pi
    check('heading glitch keeps gravity/gyro and holds the last heading', s is not None and f.rejects.get('heading_held') == 1
          and abs(math.degrees(s['yaw']) + 10.0) < 1e-9)
    s, r = ImuFilter(HW).accept([0, 0, 9.8], [0, 0, 0], 400.0, 0.0)
    check('heading glitch on the very first sample is rejected', s is None and r == 'heading_range')
    check('gyro validity is separate from gravity', f.gyro_ok([0.1, 0, 0]) is not None and f.gyro_ok([60, 0, 0]) is None)
    t += 0.02
    s, r = f.accept([6.9, 0, 6.9], [0, 0, 0], 10.0, t)          # 45 deg jump in 20 ms with a still gyro
    check('rejects a gravity spike the gyro does not explain', s is None and r == 'gravity_jump')
    t += 0.02
    s, r = good()
    check('accepts again after the spike', s is not None)
    # a real, fast tilt seen by the gyro is accepted
    # a real, fast nose-down tilt (gyro y > 0 -> gravity x > 0 in the robot frame) at 8 rad/s, sampled every 10 ms:
    # every sample is accepted (ImuFilter v2 checks the DIRECTION too: V1's case used a gyro rotating the wrong way)
    acc = []
    for k in range(1, 4):
        t += 0.01
        a = 8.0 * 0.01 * k
        acc.append(f.accept([-9.8 * math.sin(a), 0, 9.8 * math.cos(a)], [0, 8.0, 0], 10.0, t)[0] is not None)
    check('accepts a fast real tilt that the gyro explains (14 deg in 30 ms)', all(acc))
    t += 0.01
    s, r = f.accept([9.8 * math.sin(0.30), 0, 9.8 * math.cos(0.30)], [0, 8.0, 0], 10.0, t)
    check('rejects a gravity step OPPOSITE to the measured rotation', s is None and r == 'gravity_jump')
    t += 0.3                                                       # pause > GAP_S: fresh reference for the next case
    f.accept([0, 0, 9.8], [0, 0, 0], 10.0, t)
    # a genuine re-orientation without gyro evidence: re-anchors after 3 consistent samples (v2; V1 needed 5)
    rs = []
    for k in range(6):                     # small sample-to-sample variation as a real sensor has (identical repeats = stuck)
        t += 0.02
        rs.append(f.accept([0, 9.8, 0.5 + 0.002 * k], [0, 0, 0.001 * k], 10.0, t)[1])
    check('re-anchors after 3 consistent jumps (v2)', rs[:2] == ['gravity_jump'] * 2 and rs[2] == 'ok')

    # after a sampling gap (between recordings) a new pose is accepted at once, not rejected as a jump
    f2 = ImuFilter(HW)
    f2.accept([0, 6.9, 6.9], [0, 0, 0], 10.0, 0.0)                  # tilted 45 deg
    s, r = f2.accept([0, 0, 9.8], [0, 0, 0], 10.0, 3.0)             # upright, 3 s later, no samples in between
    check('sampling gap resets the jump reference (stale anchor)', s is not None and f2.rejects.get('reanchored_gap') == 1)

    # stale IMU -> safety fault (the observation of that tick is invalid)
    cfg = json.loads((HERE / 'artifacts' / 'deploy_config.json').read_text())
    sm = ServoMap(cfg)
    mon = SafetyMonitor(cfg, sm)
    servos = [{'stamp': 10.0, 'counts': int(c), 'temp_c': 40.0, 'vin_v': 11.5} for c in sm.rad_to_counts(cfg['home_rad'])]
    imu = {'stamp': 10.0 - 0.08, 'gravity_robot': np.array([0, 0, -1.0]), 'gyro_robot': np.zeros(3), 'yaw': 0.0}
    faults, _ = mon.tick(10.0, imu, servos, np.zeros(8), np.array(cfg['home_rad']), None, [])
    check('IMU sample 80 ms old -> stale fault', any('stale IMU' in x for x in faults))
    faults, _ = mon.tick(10.0, None, servos, np.zeros(8), np.array(cfg['home_rad']), None, [])
    check('no IMU sample -> fault', any('stale IMU' in x for x in faults))

    # warm-up: first read raises (as observed on the Pi), then valid samples
    from bluebot_deploy import hardware_pi

    class FakeIMU:
        n = 0

        def read(self, **kw):
            FakeIMU.n += 1
            if FakeIMU.n == 1:
                raise OSError('first read fails')
            e = 0.01 * (FakeIMU.n % 3)                    # a real sensor varies by a few LSB (repeats = no new data)
            return (0.0, e, 9.8), (0.0, 0.0, 0.001 * (FakeIMU.n % 4)), (10.0, 0.0, 0.0), (3, 3, 3, 3)

    from bluebot_deploy.fakes import FakeHiwonderPort
    hw_full = json.loads((HERE / 'hardware_config.json').read_text())
    hw_full['imu'] = {**hw_full['imu'], **HW['imu']}
    port = FakeHiwonderPort({int(i): 500 for i in sm.ids}, txn_ms=0.5)
    p = hardware_pi.PiSensors(hw_full, sm, servo=hardware_pi.ServoReader(raw=port), imu=FakeIMU())
    ok, fails = p.warm_up(need=5, timeout_s=1.0)
    check('warm-up survives the first failed read and needs 5 valid samples', ok and fails == 1 and FakeIMU.n == 6)
    print('ALL IMU TESTS PASSED' if all(OK) else 'SOME IMU TESTS FAILED')
    sys.exit(0 if all(OK) else 1)


if __name__ == '__main__':
    main()
