#!/usr/bin/env python3
"""V13: motion-disabled check of the CONTROLLER's IMU path on the ISM330DHCX. Nothing here can move a servo:
no servo port is opened (a stub stands in for the servo reader), no motor module is imported, the loop only reads.

It runs the controller's own pieces unchanged: hardware_config.json -> AsyncPiSensors (IMU thread at 100 Hz) ->
ISM330Reader -> ImuFilter -> gyro-integrated yaw ('gyro' yaw source, as every walker uses) -> read() at 50 Hz.
On every 50 Hz tick it applies the controller's stop rules to the sample the policy would see:
    stale IMU      now - stamp > safety.imu_max_age_s (SafetyMonitor.tick)
    floor tilt     bluebot_deploy/tilt_rule.py (the shared floor rule: 15.5 deg forward / 15 deg roll and back, cap 15.5)
    floor gyro     |gyro_robot| > floor_limits.max_gyro_rad_s
    floor heading  |yaw - first yaw| > floor_limits.max_heading_error_deg
    --fake         FakeIMUReader instead of the chip (Mac self-test)
    --seconds N    run length (default 20)
    --until-stop   end at the first stop and report which rule fired, when and with what values
    --stale-test   pause the IMU thread for 120 ms mid-run: the stale-IMU rule must fire
Writes logs/imu_controller_check_<time>.json.
"""
import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from bluebot_deploy.hardware_pi import AsyncPiSensors  # noqa: E402


class StubServo:
    """Stands in for the servo reader: no port, no frames. Positions stay None (servo checks are not part of this test)."""
    def position_counts(self, sid):
        raise OSError('servo reading disabled in the IMU check')
    temperature_c = voltage_v = position_counts

    def close(self):
        pass


class Map:
    ids = np.array([8, 7, 6, 5, 4, 3, 2, 1])


class ImuOnly(AsyncPiSensors):
    def start(self):                         # IMU thread only (as SingleBusSensors.start does)
        import threading
        self._run = True
        self._threads = [threading.Thread(target=self._imu_loop, daemon=True, name='imu')]
        self._threads[0].start()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--seconds', type=float, default=20.0)
    ap.add_argument('--until-stop', action='store_true')
    ap.add_argument('--stale-test', action='store_true')
    ap.add_argument('--fake', action='store_true')
    a = ap.parse_args()
    hw = json.loads((HERE / 'hardware_config.json').read_text())
    cfg = json.loads((HERE / 'artifacts' / 'deploy_config.json').read_text())
    floor = json.loads((HERE / 'floor_limits.json').read_text())
    from bluebot_deploy.tilt_rule import TiltRule
    tilt_rule = TiltRule.from_limits(floor)
    print(tilt_rule.text(), flush=True)
    imu = None
    if a.fake:
        from bluebot_deploy.fakes import FakeIMUReader
        imu = FakeIMUReader(read_ms=1.0)
        hw = json.loads(json.dumps(hw))
        hw['imu']['sensor_to_robot'] = np.eye(3).tolist()
    s = ImuOnly(hw, Map(), servo=StubServo(), imu=imu)
    s.yaw_source = cfg.get('yaw_source', 'gyro')
    rep = {'driver': getattr(s.imu, 'bus_info', 'fake'), 'startup': getattr(s.imu, 'startup', None), 'yaw_source': s.yaw_source,
           'limits': {'imu_max_age_s': cfg['safety']['imu_max_age_s'], 'floor_tilt_rule': tilt_rule.record(),
                      'floor_max_gyro_rad_s': floor['max_gyro_rad_s'], 'floor_max_heading_error_deg': floor['max_heading_error_deg']},
           'ticks': 0, 'stop': None}
    try:
        for _ in range(3):
            s.read_imu()
        s.start()
        t0 = time.monotonic()
        while time.monotonic() - t0 < 2.0 and s.imu_ok_streak < 5:
            time.sleep(0.01)
        if s.imu_ok_streak < 5:
            raise SystemExit(f'IMU warm-up failed (rejects {s.filter.rejects})')
        print(f"SAMPLING ACTIVE {time.strftime('%H:%M:%S')} (startup {getattr(s.imu, 'startup', None)})", flush=True)
        yaw0, ages, tilts, gyros, yaws, first = None, [], [], [], [], None
        prev_stamp, new_per_tick, n_imu0, t_imu0 = None, [], s.n_imu, time.monotonic()
        nxt = time.monotonic()
        paused = False
        while time.monotonic() - t0 < a.seconds:
            nxt += 0.02
            time.sleep(max(0.0, nxt - time.monotonic()))
            if a.stale_test and not paused and time.monotonic() - t0 > 3.0:
                paused = True
                s._run = False                               # IMU thread stops publishing
                s._threads[0].join(0.5)
                time.sleep(0.12)
            now = time.monotonic()
            imu_s, _ = s.read()
            rep['ticks'] += 1
            if imu_s is not None:
                new_per_tick.append(prev_stamp is None or imu_s['stamp'] != prev_stamp)
                prev_stamp = imu_s['stamp']
            faults = []
            if imu_s is None or now - imu_s['stamp'] > cfg['safety']['imu_max_age_s']:
                faults.append(f"stale IMU ({'none' if imu_s is None else f'{1000 * (now - imu_s['stamp']):.0f} ms'})")
            if imu_s is not None:
                g = np.asarray(imu_s['gravity_robot'])
                tilt = math.degrees(math.acos(float(np.clip(-g[2] / np.linalg.norm(g), -1, 1))))
                gyro = float(np.linalg.norm(imu_s['gyro_robot']))
                if yaw0 is None:
                    yaw0 = imu_s['yaw']
                yaw_err = abs(math.degrees((imu_s['yaw'] - yaw0 + math.pi) % (2 * math.pi) - math.pi))
                ages.append(1000 * (now - imu_s['stamp']))
                tilts.append(tilt)
                gyros.append(gyro)
                yaws.append(math.degrees(imu_s['yaw'] - yaw0))
                if first is None:
                    first = {'gravity_robot': np.round(g, 4).tolist(), 'gyro_robot_rad_s': np.round(imu_s['gyro_robot'], 4).tolist()}
                _, tilt_fault = tilt_rule.check(g)
                if tilt_fault:
                    faults.append(tilt_fault)
                if gyro > floor['max_gyro_rad_s']:
                    faults.append(f"floor: body rotation {gyro:.2f} rad/s > {floor['max_gyro_rad_s']}")
                if yaw_err > floor['max_heading_error_deg']:
                    faults.append(f"floor: heading off by {yaw_err:.0f} deg > {floor['max_heading_error_deg']}")
            if faults and rep['stop'] is None:
                rep['stop'] = {'t_s': round(now - t0, 3), 'faults': faults,
                               'gravity_robot': None if imu_s is None else np.round(imu_s['gravity_robot'], 4).tolist()}
                print('STOP', json.dumps(rep['stop']), flush=True)
                if a.until_stop or a.stale_test:
                    break
        rep.update({'first_sample': first, 'imu_age_ms': {'median': round(float(np.median(ages)), 2), 'max': round(float(np.max(ages)), 2)} if ages else None,
                    'tilt_deg': {'median': round(float(np.median(tilts)), 2), 'max': round(float(np.max(tilts)), 2)} if tilts else None,
                    'gyro_rad_s_max': round(float(np.max(gyros)), 3) if gyros else None,
                    'yaw_change_deg_end': round(yaws[-1], 2) if yaws else None,
                    'filter_rejects': dict(s.filter.rejects), 'imu_read_errors': s.errors['imu'],
                    'controller_new_samples_hz': round((s.n_imu - n_imu0) / (time.monotonic() - t_imu0), 1),
                    'policy_ticks_with_new_sample': f'{sum(new_per_tick)}/{len(new_per_tick)}',
                    'imu_age_ms_p95': round(float(np.percentile(ages, 95)), 2) if ages else None,
                    'policy_tick_hz': round(rep['ticks'] / a.seconds, 1)})
    finally:
        s._run = False
        for t in s._threads:
            t.join(0.5)
        s.close()
    (HERE / 'logs').mkdir(exist_ok=True)
    out = HERE / 'logs' / f"imu_controller_check_{time.strftime('%Y%m%d_%H%M%S')}.json"
    out.write_text(json.dumps(rep, indent=1, default=str) + '\n')
    print(json.dumps(rep, indent=1, default=str))
    print('LOG', out)


if __name__ == '__main__':
    main()
