#!/usr/bin/env python3
"""Servo-bus acquisition tests with a SIMULATED bus (numpy only; Mac or Pi, no hardware).

    python3 tests/test_acquisition.py
"""
import json
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE))

import numpy as np  # noqa: E402

from bluebot_deploy.fakes import FakeHiwonderPort, FakeIMUReader  # noqa: E402
from bluebot_deploy.hardware_pi import ALLOWED_FRAMES, AsyncPiSensors, PiSensors, ServoReader  # noqa: E402
from bluebot_deploy.safety import SafetyMonitor  # noqa: E402
from bluebot_deploy.servo_map import ServoMap  # noqa: E402

OK = []


def check(name, cond, detail=''):
    OK.append(bool(cond))
    print(f'[{"PASS" if cond else "FAIL"}] {name} {detail}')


def main():
    cfg = json.loads((HERE / 'artifacts' / 'deploy_config.json').read_text())
    hw = json.loads((HERE / 'hardware_config.json').read_text())
    sm = ServoMap(cfg)
    counts = {int(i): int(c) for i, c in zip(sm.ids, np.rint(sm.rad_to_counts(cfg['home_rad'])))}

    # 1. reader: only verified read frames reach the port; replies validated; timing recorded; flush adds latency
    port = FakeHiwonderPort(counts, txn_ms=2.0, flush_ms=1.5)
    r = ServoReader(raw=port, flush=False)
    vals = [r.position_counts(i) for i in range(1, 9)]
    check('positions read back through the guard', vals == [counts[i] for i in range(1, 9)])
    check('only verified read frames written', all(f in ALLOWED_FRAMES for f in port.written), f'({len(port.written)} frames)')
    t_nf = np.median(r.txn_s[(1, 28)])
    rf = ServoReader(raw=FakeHiwonderPort(counts, txn_ms=2.0, flush_ms=1.5), flush=True)
    for _ in range(5):
        rf.position_counts(1)
    check('flush after write costs extra time per transaction', np.median(rf.txn_s[(1, 28)]) > t_nf + 0.001,
          f'({1000 * t_nf:.1f} vs {1000 * np.median(rf.txn_s[(1, 28)]):.1f} ms)')
    check('temperature and voltage parse', r.temperature_c(1) == 40 and abs(r.voltage_v(1) - 11.4) < 1e-9)

    # 2. sequential vs asynchronous acquisition time per control tick
    seq = PiSensors(hw, sm, servo=ServoReader(raw=FakeHiwonderPort(counts, txn_ms=3.0)), imu=FakeIMUReader(6.0))
    seq.warm_up()
    t0 = time.perf_counter()
    for _ in range(5):
        seq.read()
    t_seq = (time.perf_counter() - t0) / 5
    asy = AsyncPiSensors(hw, sm, servo=ServoReader(raw=FakeHiwonderPort(counts, txn_ms=3.0, dead_ids=(1,))),
                         imu=FakeIMUReader(6.0))
    ok, _ = asy.warm_up(timeout_s=1.0)
    check('async warm-up refuses when a servo never answers', not ok)
    asy.close()
    asy = AsyncPiSensors(hw, sm, servo=ServoReader(raw=FakeHiwonderPort(counts, txn_ms=3.0)), imu=FakeIMUReader(6.0))
    ok, _ = asy.warm_up(timeout_s=2.0)
    t0 = time.perf_counter()
    for _ in range(50):
        imu, servos = asy.read()
    t_async = (time.perf_counter() - t0) / 50
    check('sequential read blocks the tick (IMU + 8 positions)', t_seq > 0.025, f'({1000 * t_seq:.1f} ms)')
    check('async read returns the latest samples without waiting', ok and t_async < 0.002, f'({1000 * t_async:.3f} ms)')
    time.sleep(0.5)
    st = asy.stats()
    check('async measures the real position feedback rate', st['position_feedback_hz'] is not None and st['position_feedback_hz'] < 60,
          f'({st["position_feedback_hz"]:.1f} Hz for 3 ms transactions)')
    # 3. stale data stays stale: stop the servo thread, ages grow, safety faults; stamps are not refreshed
    imu, servos = asy.read()
    asy._run = False
    time.sleep(0.15)
    imu2, servos2 = asy.read()
    check('stamps are not refreshed when no new reading arrives', servos2[0]['stamp'] == asy.samples[int(sm.ids[0])]['stamp'])
    mon = SafetyMonitor(cfg, sm)
    now = time.monotonic()
    faults, _ = mon.tick(now, imu2, servos2, np.zeros(8), np.array(cfg['home_rad']), None, [])
    check('stale positions -> safety faults', any('stale servo' in f for f in faults))
    asy.close()
    # 4. temperature freshness
    sv = [{'stamp': now, 'counts': c, 'temp_c': 40.0, 'temp_stamp': now - 5.0, 'vin_v': 11.4, 'vin_stamp': now} for c in counts.values()]
    imu_ok = {'stamp': now, 'gravity_robot': np.array([0, 0, -1.0]), 'gyro_robot': np.zeros(3), 'yaw': 0.0}
    faults, _ = SafetyMonitor(cfg, sm).tick(now, imu_ok, sv, np.zeros(8), np.array(cfg['home_rad']), None, [])
    check('temperature older than 3 s -> fault', any('stale temperature' in f for f in faults))
    sv[0]['temp_c'] = None
    faults, _ = SafetyMonitor(cfg, sm).tick(now, imu_ok, sv, np.zeros(8), np.array(cfg['home_rad']), None, [])
    check('missing temperature -> fault', any('no temperature' in f for f in faults))
    print('ALL ACQUISITION TESTS PASSED' if all(OK) else 'SOME ACQUISITION TESTS FAILED')
    sys.exit(0 if all(OK) else 1)


if __name__ == '__main__':
    main()
