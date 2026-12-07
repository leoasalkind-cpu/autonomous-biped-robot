#!/usr/bin/env python3
"""Pi only, NOTHING MOVES and the servo bus is never opened: the real ISM330 reader is created exactly as the launcher does it
(start-up calibration: hold still), its IMU thread is started, and the pickup-flow continuity monitor watches it for
--seconds. Reports the longest gap between successful IMU reads and confirms the monitor stays green, then closes the reader
(chip registers restored, IMU lock released).

    python3 tests/pi_imu_continuity_check.py --seconds 20
"""
import argparse
import json
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE))

from bluebot_deploy.pickup import ImuContinuity  # noqa: E402
from bluebot_deploy.servo_map import ServoMap  # noqa: E402
from bluebot_deploy.single_bus import SingleBusSensors  # noqa: E402


class _NoBus:                     # stands in for the motor bus: the IMU thread never touches it, and nothing else is called
    reader = object()
    lock = None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--seconds', type=float, default=20.0)
    a = ap.parse_args()
    hw = json.loads((HERE / 'hardware_config.json').read_text())
    cfg = json.loads((HERE / 'artifacts' / 'deploy_config.json').read_text())
    t = time.monotonic()
    s = SingleBusSensors(hw, ServoMap(cfg), _NoBus())        # creates the ISM330 reader: start-up calibration (still)
    try:
        print(f'reader {type(s.imu).__name__}, calibration {time.monotonic() - t:.2f} s: {getattr(s.imu, "startup", None)}')
        s.start()                                            # IMU thread only
        time.sleep(0.2)
        c = ImuContinuity(s)
        t0 = time.monotonic()
        while time.monotonic() - t0 < a.seconds:
            c.check('pi check')
            time.sleep(0.1)
        ok, why = c.status()
        rej = dict(s.filter.rejects)
        print(f'{a.seconds:.0f} s: continuity {"OK" if ok else "LOST: " + why}; longest gap between successful reads '
              f'{1000 * c.max_seen_gap:.1f} ms (limit {1000 * c.max_gap:.0f}); checks {c.checks}; reads {s.n_imu}; filter/read rejects {rej}')
        print('PI IMU CONTINUITY CHECK ' + ('PASS' if ok else 'FAIL'))
        return 0 if ok else 1
    finally:
        s._run = False
        for th in s._threads:
            th.join(timeout=0.5)
        s.imu.close()


if __name__ == '__main__':
    sys.exit(main())
