#!/usr/bin/env python3
"""Gyro-integrated policy yaw (deploy_config yaw_source = 'gyro'): a constant turn rate integrates to the right angle,
the BNO055 heading is kept as yaw_mag, a frozen/jumping magnetometer heading does not move the policy yaw.
No hardware.     python3 tests/test_yaw_source.py"""
import json
import math
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE))

from bluebot_deploy.hardware_pi import _Base  # noqa: E402
from bluebot_deploy.servo_map import ServoMap  # noqa: E402

OK = []


def check(name, cond, detail=''):
    OK.append(bool(cond))
    print(f'[{"PASS" if cond else "FAIL"}] {name} {detail}')


class TurningIMU:
    """Upright, turning CCW at `rate` rad/s about the vertical; the compass heading is FROZEN, then jumps 30 deg."""
    def __init__(self, hw, rate):
        self.rate, self.deg = rate, hw['imu']['gyro_units'] == 'deg/s'
        self.n = 0

    def read(self, with_calibration=True):
        self.n += 1
        w = math.degrees(self.rate) if self.deg else self.rate
        heading = 10.0 if self.n < 30 else 40.0          # magnetometer heading: stuck, then a 30 deg glitch
        return (0.0, 0.0, 9.81), (0.0, 0.0, w), (heading, 0.0, 0.0), None


class NoServo:
    flush_after_write = False

    def close(self):
        pass


def main():
    hw = json.loads((HERE / 'hardware_config.json').read_text())
    sm = ServoMap(json.loads((HERE / 'artifacts' / 'deploy_config.json').read_text()))
    cfg = json.loads((HERE / 'artifacts' / 'deploy_config.json').read_text())
    check('robust deployment uses the gyro-integrated yaw', cfg.get('yaw_source') == 'gyro')
    for src in ('gyro', 'bno055'):
        imu = TurningIMU(hw, rate=0.5)
        b = _Base(hw, sm, servo=NoServo(), imu=imu)
        b.yaw_source = src
        first, last, t0 = None, None, time.monotonic()
        while time.monotonic() - t0 < 1.0:
            s = b.read_imu()
            if s is not None:
                first = first if first is not None else s
                last = s
            time.sleep(0.01)
        turned = math.degrees(last['yaw'] - first['yaw'])
        if src == 'gyro':
            check('gyro yaw follows the measured turn (0.5 rad/s for ~1 s -> ~28 deg), ignores the 30 deg compass glitch',
                  20 < abs(turned) < 32 and 'yaw_mag' in last, f'({turned:+.1f} deg; yaw_mag kept)')
        else:
            check('bno055 yaw = compass heading (stuck, then the 30 deg glitch) - the old behaviour', abs(abs(turned) - 30) < 1e-6,
                  f'({turned:+.1f} deg)')
    print('ALL YAW TESTS PASSED' if all(OK) else 'SOME YAW TESTS FAILED')
    sys.exit(0 if all(OK) else 1)


if __name__ == '__main__':
    main()
