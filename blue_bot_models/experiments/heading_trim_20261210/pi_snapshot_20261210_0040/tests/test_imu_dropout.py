#!/usr/bin/env python3
"""IMU dropout / glitch tests after the 2026-11-21 floor stop (SAFETY STOP: stale IMU (54 ms)). Mac only, no hardware:
the filter on samples REPLAYED from the real log, mocked I2C failures in the acquisition thread, the unchanged stale
limit, and a full simulated floor trial (--fake) whose IMU dies 0.4 s into walking.

    python3 tests/test_imu_dropout.py
"""
import json
import math
import os
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE))

import numpy as np  # noqa: E402

from bluebot_deploy.safety import SafetyMonitor  # noqa: E402
from bluebot_deploy.sensors import ImuFilter  # noqa: E402
from bluebot_deploy.servo_map import ServoMap  # noqa: E402

HW = {'imu': {'sensor_to_robot': np.eye(3).tolist(), 'gyro_units': 'rad/s', 'heading_units': 'deg', 'yaw_sign': -1}}
CFG = json.loads((HERE / 'artifacts' / 'deploy_config.json').read_text())
OK = []
# ppo_floor_20261121_144606.json ticks 17, 18, 19 (robot frame; identity mounting): accepted gravity / gyro / stamp
REAL = [([0.035, -0.011, -0.999], [-0.132, 0.874, -0.228], 473.2225),
        ([0.043, -0.009, -0.999], [-0.251, 0.744, -0.763], 473.2391),
        ([-0.07, -0.008, -0.998], [-0.281, 0.476, -1.437], 473.2616)]


def check(name, cond, detail=''):
    OK.append(bool(cond))
    print(f'[{"PASS" if cond else "FAIL"}] {name} {detail}', flush=True)


def feed(f, grav_robot, gyro, stamp):
    g = -9.81 * np.asarray(grav_robot, float) / np.linalg.norm(grav_robot)    # BNO055 reports gravity pointing UP
    return f.accept(g.tolist(), list(gyro), 100.0, stamp)


def main():
    # 1. the real tick-19 step: 6.5 deg backward in 22 ms while the gyro pitched NOSE DOWN (and yawed at 1.4 rad/s)
    f = ImuFilter(HW)
    r = [feed(f, *s)[1] for s in REAL]
    w = np.array(REAL[2][1])
    old_allowed = 3 + 2 * math.degrees(np.linalg.norm(w)) * (REAL[2][2] - REAL[1][2])
    check('replayed real tick 19 gravity step is REJECTED (gravity_jump); ticks 17-18 accepted', r == ['ok', 'ok', 'gravity_jump'],
          f'{r}; error vs gyro-tracked reference {f.last_detail["err_deg"]} deg > tolerance {f.last_detail["tol_deg"]} deg '
          f'(old |w| rule allowed {old_allowed:.1f} deg)')

    # 2. no false rejections of real motion: fast yaw (cannot move gravity) and a fast pitch the gyro does see
    f = ImuFilter(HW)
    res = [feed(f, [0.001 * (k % 3), 0.0, -1.0], [0.0, 0.0, 6.0 + 0.001 * (k % 5)], 10.0 + 0.01 * k)[1] for k in range(100)]
    check('pure yaw at 6 rad/s, gravity constant: all 100 samples accepted', res.count('ok') == 100)
    f = ImuFilter(HW)
    rate, res = 2.0, []                          # 2 rad/s nose-down pitch, 100 Hz samples, gyro consistent
    for k in range(40):
        th = rate * 0.01 * k
        res.append(feed(f, [math.sin(th), 0.0, -math.cos(th)], [0.0, rate, 0.0], 20.0 + 0.01 * k)[1])
    check('pitch at 2 rad/s with a consistent gyro (46 deg in 0.4 s): all accepted', res.count('ok') == 40)
    f = ImuFilter(HW)
    res = [feed(f, [0.0, 0.0, -1.0], [0.0, 0.0, 0.0], 30.0 + 0.01 * k)[1] for k in range(5)]
    a = math.radians(8)
    res += [feed(f, [math.sin(a), 0.0005 * k, -math.cos(a)], [0.0, 0.0, 0.001 * k], 30.05 + 0.01 * k)[1] for k in range(6)]
    check('a sustained real 8 deg change is re-anchored after 3 consistent samples (ImuFilter v2; V1 needed 5)',
          res[5:7] == ['gravity_jump'] * 2 and res[7] == 'ok', f'{res[5:]}')

    # 3. mocked I2C failures in the real acquisition thread: every attempt is traced with its outcome
    from bluebot_deploy import fakes as F
    from bluebot_deploy.hardware_pi import AsyncPiSensors

    class FlakyIMU(F.FakeIMUReader):
        n = 0

        def read(self, with_calibration=True):
            FlakyIMU.n += 1
            if FlakyIMU.n > 20 and FlakyIMU.n % 2 == 0:
                time.sleep(self.read_s)
                raise OSError(121, 'Remote I/O error')
            return super().read(with_calibration)

    sm = ServoMap(CFG)
    port = F.FakeHiwonderPort({int(s): 500 for s in sm.ids}, txn_ms=2.0)
    from bluebot_deploy.hardware_pi import ServoReader
    s = AsyncPiSensors({**HW, 'servo_bus': {'port': 'x', 'baud': 115200, 'timeout_s': 0.02}}, sm,
                       servo=ServoReader(raw=port), imu=FlakyIMU(read_ms=6.0))
    ok, _ = s.warm_up()
    t0 = time.monotonic()
    time.sleep(1.0)
    att = s.imu_attempts(t0, time.monotonic())
    s.close()
    outs = [a['outcome'] for a in att]
    n_err = outs.count('read_error:OSError')
    check('alternating I2C failures: each attempt traced (read_error:OSError / ok), about half lost',
          ok and len(att) > 60 and 0.35 < n_err / len(att) < 0.65 and outs.count('ok') + n_err == len(att),
          f'({len(att)} attempts in 1 s, {n_err} read errors; s.errors={s.errors})')

    check('every attempt carries raw values, consecutive-failure count, scheduler delay and transaction times',
          all('g' in a and 'w' in a and 'consec' in a and 'late_ms' in a and 'parts_ms' in a for a in att if a['outcome'] == 'ok')
          and all('consec' in a and 'late_ms' in a for a in att)
          and max(a['consec'] for a in att) >= 1)

    # 3b. a PERSISTENT gravity step (fusion re-alignment) at 100 Hz: 4 rejections, re-anchor on the 5th consistent
    #     sample. The gap between accepted samples is ~5 periods = ~50 ms, i.e. AT the stale limit (documented risk).
    class StepIMU(F.FakeIMUReader):
        n = 0

        def read(self, with_calibration=True):
            StepIMU.n += 1
            out = super().read(with_calibration)
            if StepIMU.n > 30:
                a = math.radians(8.0)
                e = 0.002 * (StepIMU.n % 7)          # realistic sample-to-sample variation (not a stuck register)
                return (9.81 * math.sin(a), e, 9.81 * math.cos(a)), (0.0, 0.0, 0.0005 * (StepIMU.n % 5)), out[2], out[3]
            return out

    s2 = AsyncPiSensors({**HW, 'servo_bus': {'port': 'x', 'baud': 115200, 'timeout_s': 0.02}}, sm,
                        servo=ServoReader(raw=F.FakeHiwonderPort({int(x): 500 for x in sm.ids}, txn_ms=2.0)),
                        imu=StepIMU(read_ms=7.3))
    s2.warm_up()
    t0 = time.monotonic()
    time.sleep(0.6)
    att2 = s2.imu_attempts(t0 - 1.0, time.monotonic())
    s2.close()
    outs2 = [a['outcome'] for a in att2]
    i = outs2.index('gravity_jump') if 'gravity_jump' in outs2 else -1
    ok_before = max(a['t_end_ms'] for a in att2[:i] if a['outcome'] == 'ok') if i > 0 else None
    ok_after = att2[i + 2]['t_end_ms'] if i > 0 and len(att2) > i + 2 else None
    gap = (ok_after - ok_before) if ok_before is not None and ok_after is not None else float('nan')
    check('persistent 8 deg step: exactly 2 gravity_jump rejections (consec 1..2), re-anchored on the 3rd (v2)',
          i > 0 and outs2[i:i + 3] == ['gravity_jump'] * 2 + ['ok'] and [a['consec'] for a in att2[i:i + 2]] == [1, 2],
          f'(gap between accepted samples {gap:.1f} ms vs stale limit 50 ms)')

    # 4. the stale limit is NOT relaxed and still trips just above 50 ms
    check('deploy_config imu_max_age_s is still 0.05 s', CFG['safety']['imu_max_age_s'] == 0.05)
    mon = SafetyMonitor(CFG, sm)
    sv = [{'stamp': 100.0, 'counts': 500, 'temp_c': 30.0, 'temp_stamp': 100.0, 'vin_v': 11.3, 'vin_stamp': 100.0} for _ in range(8)]
    imu = {'stamp': 100.0, 'gravity_robot': np.array([0, 0, -1.0]), 'gyro_robot': np.zeros(3), 'yaw': 0.0}
    q = np.asarray(CFG['home_rad'], float)
    f49, _ = mon.tick(100.049, imu, sv, np.zeros(8), q, None, [])
    f51, _ = mon.tick(100.051, imu, sv, np.zeros(8), q, None, [])
    check('stale IMU: no fault at 49 ms, fault at 51 ms', not any('stale IMU' in x for x in f49) and any('stale IMU' in x for x in f51))

    # 5. full simulated floor trial: IMU reads fail 0.4 s into walking -> stale-IMU safety stop, torque off, and the
    #    log now explains it (faulting tick + every read attempt with its outcome)
    before = {p for p in (HERE / 'logs').glob('*.json')}
    p = subprocess.run([sys.executable, str(HERE / 'tests' / '_homing_scenario.py'), 'imu_dropout_walk', '--floor',
                        '--floor-seconds', '2', '--hold-for-lowering', '--enable-motion'], cwd=HERE, capture_output=True,
                       text=True, timeout=180, env={**os.environ, 'PYTHONWARNINGS': 'ignore'})
    out = p.stdout + p.stderr
    new = sorted({p for p in (HERE / 'logs').glob('*.json')} - before)
    log = json.loads(new[-1].read_text()) if new else {}
    for x in new:
        os.remove(x)
    ft = log.get('fault_tick', {})
    summ = log.get('imu_attempt_summary', {})
    errs = summ.get('outcomes', {}).get('read_error:OSError', 0)
    check('simulated floor trial: SAFETY STOP stale IMU, torque off read back',
          'SAFETY STOP: stale IMU' in out and 'read back: all torque OFF' in out, out.strip().splitlines()[-1][:120] if out else '')
    check('log has the faulting tick (age > 50 ms) and the per-attempt IMU trace with the read errors',
          any('stale IMU' in x for x in ft.get('faults', [])) and ft.get('imu_age_ms', 0) > 50 and errs >= 3
          and any(a['outcome'] == 'ok' and a['t_start_ms'] < 0 for a in log.get('imu_attempts', [])),
          f'(fault tick {ft.get("k")} age {ft.get("imu_age_ms")} ms; PPO attempts {summ.get("attempts")} {summ.get("outcomes")})')
    if new:
        a = subprocess.run([sys.executable, str(HERE / 'analyze_imu_trace.py'), '/dev/stdin'], input=json.dumps(log),
                           capture_output=True, text=True)
        check('analyze_imu_trace.py classifies it as I2C communication failures', 'I2C COMMUNICATION FAILURES' in a.stdout,
              a.stdout.strip().splitlines()[-1][:110] if a.stdout else a.stderr[-200:])

    print(f'\n{sum(OK)}/{len(OK)} passed')
    sys.exit(0 if all(OK) else 1)


if __name__ == '__main__':
    main()
