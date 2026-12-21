#!/usr/bin/env python3
"""Split IMU freshness (candidate, imu_freshness.json): estimator, safety-rule boundaries and simulated floor trials.
    python3 tests/test_imu_split.py"""
import json, math, os, subprocess, sys
from pathlib import Path
HERE = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(HERE))
import numpy as np
from bluebot_deploy.safety import SafetyMonitor
from bluebot_deploy.sensors import ImuFilter
from bluebot_deploy.servo_map import ServoMap
HW = {'imu': {'sensor_to_robot': np.eye(3).tolist(), 'gyro_units': 'rad/s', 'heading_units': 'deg', 'yaw_sign': -1}}
CFG = json.loads((HERE / 'artifacts' / 'deploy_config.json').read_text())
SPLIT = json.loads((HERE / 'imu_freshness.json').read_text())
OK = []


def check(name, cond, detail=''):
    OK.append(bool(cond)); print(f'[{"PASS" if cond else "FAIL"}] {name} {detail}', flush=True)


def main():
    # 1. estimator follows a real rotation through rejected gravity readings; stamps honest
    f, rate, t = ImuFilter(HW), 1.0, 0.0
    for k in range(5):
        t += 0.013; a = rate * t
        f.accept([-9.81 * math.sin(a), 0.001 * k, 9.81 * math.cos(a)], [0, rate, 0.0001 * k], 100.0, t)
    stamp0 = f.accepted['stamp']
    rng = np.random.default_rng(3)
    for k in range(6):                                   # gravity garbled (random, 10-30 deg off) for 6 reads, gyro valid
        t += 0.013; a = rate * t + (1 if k % 2 else -1) * math.radians(rng.uniform(10, 30))
        f.accept([-9.81 * math.sin(a), 9.81 * math.sin(math.radians(rng.uniform(-15, 15))), 9.81 * math.cos(a)], [0, rate, 0.0002 * k], 100.0, t)
    e = f.estimate()
    true = np.array([math.sin(rate * t), 0, -math.cos(rate * t)])
    err = math.degrees(math.acos(float(np.clip(np.asarray(e['gravity_robot']) @ true, -1, 1))))
    check('gyro-propagated estimate follows a real 1 rad/s rotation through 6 rejected gravity readings',
          err < 1.0 and e['propagated'], f'(error {err:.2f} deg after {1000 * (t - stamp0):.0f} ms)')
    check('trusted-gravity stamp NOT refreshed; gyro stamp is the newest reading', e['stamp'] == stamp0 and e['gyro_stamp'] == t)
    # 1b. a persistent 25 deg gravity offset without gyro motion is never adopted (physically impossible)
    g = ImuFilter(HW)
    for k in range(4):
        g.accept([0.001 * k, 0.0, 9.81], [0.0, 0.0, 0.0001 * k], 100.0, 0.013 * (k + 1))
    a = math.radians(25)
    rs = [g.accept([9.81 * math.sin(a) + 0.002 * k, 0.0, 9.81 * math.cos(a)], [0.0, 0.0, 0.0003 * k], 100.0, 0.06 + 0.013 * k)[1] for k in range(8)]
    check('persistent 25 deg offset with a still gyro: never adopted (stays rejected -> gravity-stale stop)', 'ok' not in rs)
    # 1c. a bit-7 error (+1.28 m/s^2 on x, as recorded on the Pi) repeated 6 times on a still robot: never adopted
    b = ImuFilter(HW)
    for k in range(4):
        b.accept([0.30 + 0.001 * k, 0.10, 9.80], [0.0, 0.0, 0.0001 * k], 100.0, 0.013 * (k + 1))
    rb = [b.accept([1.58 + 0.001 * k, 0.10, 9.80], [0.0, 0.0, 0.0003 * k], 100.0, 0.06 + 0.013 * k)[1] for k in range(6)]
    check('repeated bit-7 error (+1.28 m/s^2 on one axis): rejected as bit_error every time, never re-anchored',
          rb == ['bit_error'] * 6, str(rb))
    # 2. frozen sensor: repeats advance neither the gyro stamp nor the reference
    last = e['gyro_stamp']
    for k in range(5):
        f.accept([9.81 * math.sin(0.5), 0.05, 9.81 * math.cos(0.5)], [0, rate, 0.0011], 100.0, t + 0.013 * (k + 1))
    gs_after_first = f.gyro_stamp
    f2 = [f.accept([9.81 * math.sin(0.5), 0.05, 9.81 * math.cos(0.5)], [0, rate, 0.0011], 100.0, t + 0.1 + 0.013 * k)[1] for k in range(4)]
    check('frozen sensor: identical readings are "repeat" and do not refresh the gyro stamp',
          all(x == 'repeat' for x in f2) and f.gyro_stamp == gs_after_first)
    # 3. safety-rule boundaries
    sm = ServoMap(CFG); c = json.loads(json.dumps(CFG)); c['safety']['imu_split'] = SPLIT
    mon = SafetyMonitor(c, sm)
    sv = [{'stamp': 10.0, 'counts': 500, 'temp_c': 30.0, 'temp_stamp': 10.0, 'vin_v': 11.3, 'vin_stamp': 10.0} for _ in range(8)]
    q = np.asarray(CFG['home_rad'], float)
    imu = lambda g_age, w_age, rot=0.0: {'stamp': 10.0 - g_age, 'gyro_stamp': 10.0 - w_age, 'gravity_robot': np.array([0, 0, -1.0]),
                                         'gyro_robot': np.zeros(3), 'yaw': 0.0, 'rot_since_gravity_deg': rot}
    f_ = lambda *a: [x for x in mon.tick(10.0, imu(*a), sv, np.zeros(8), q, None, [])[0] if 'IMU' in x]
    check('gyro fresh, gravity 120 ms old, 10 deg rotated -> NO fault', f_(0.120, 0.010, 10.0) == [])
    check('gyro 51 ms old -> fault (no data at all is still a 50 ms stop)', any('gyro' in x for x in f_(0.051, 0.051)))
    check('gravity 151 ms old with fresh gyro -> fault', any('gravity' in x for x in f_(0.151, 0.010)))
    check('21 deg rotated since trusted gravity -> fault', any('confidence' in x for x in f_(0.060, 0.010, 21.0)))
    legacy = SafetyMonitor(CFG, sm)
    lf = [x for x in legacy.tick(10.0, imu(0.051, 0.0), sv, np.zeros(8), q, None, [])[0] if 'IMU' in x]
    check('without imu_freshness.json the original single 50 ms rule applies unchanged', any('stale IMU (51 ms)' in x for x in lf))
    # 4. simulated floor trials (real code path, fake bus / IMU)
    def run(sc, split):
        before = set((HERE / 'logs').glob('*.json'))
        env = {**os.environ, 'PYTHONWARNINGS': 'ignore', **({} if split else {'BLUEBOT_IMU_SPLIT': 'off'})}
        p = subprocess.run([sys.executable, str(HERE / 'tests' / '_homing_scenario.py'), sc, '--floor', '--floor-seconds', '2',
                            '--hold-for-lowering', '--enable-motion'], cwd=HERE, capture_output=True, text=True, timeout=180, env=env)
        for x in set((HERE / 'logs').glob('*.json')) - before:
            os.remove(x)
        return p.stdout + p.stderr
    o_legacy, o_split = run('gravity_glitch_walk', False), run('gravity_glitch_walk', True)
    check('6 garbled gravity readings, gyro valid: original rule STOPS, split rule walks on (FLOOR TRIAL complete)',
          'SAFETY STOP: stale IMU' in o_legacy and 'FLOOR TRIAL complete' in o_split and 'SAFETY STOP' not in o_split)
    o = run('imu_dropout_walk', True)
    check('split rule: every I2C read failing -> SAFETY STOP on stale gyro, torque off',
          'SAFETY STOP: stale IMU gyro' in o and 'read back: all torque OFF' in o,
          next((l.strip()[:90] for l in o.splitlines() if 'SAFETY STOP' in l), ''))
    print(f'\n{sum(OK)}/{len(OK)} passed'); sys.exit(0 if all(OK) else 1)


if __name__ == '__main__':
    main()
