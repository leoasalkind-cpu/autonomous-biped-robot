"""Shared floor tilt rule (bluebot_deploy/tilt_rule.py, 2026-12-08): boundary tests. Pure math, nothing runs on hardware.

  1 the live floor_limits.json: base 15.0, forward 15.5; standing / start / static tilt limits and the other floor watchdogs
    unchanged (10 / 10 / 3.0 rad/s / 20 deg / 6 deg 0.6 s)
  2 pure forward pitch: 15.49 passes, 15.51 stops (boundary 15.5)
  3 pure roll, either side: 14.99 passes, 15.01 stops (boundary 15.0)
  4 backward pitch, and backward diagonals: 15.0
  5 diagonal forward lean: boundary 15 + 0.5 x forward share (45 deg: 15.25), monotonic in the roll part
  6 the total never passes 15.5 in any direction; never below 15.0
  7 invalid configurations are refused (forward > 15.5, forward < base, base > 15.5); an invalid gravity vector is a fault
  8 the 2026-12-08 19:53:22 tilt stop under the new rule

Run: python3 tests/test_tilt_rule.py"""
import json
import math
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE))
from bluebot_deploy.tilt_rule import TILT_CAP_DEG, TiltRule  # noqa: E402

R = []


def check(name, ok, detail=''):
    R.append(bool(ok))
    print(f"[{'PASS' if ok else 'FAIL'}] {name}" + (f': {detail}' if detail and not ok else ''), flush=True)


def grav(tilt_deg, az_deg):
    """unit DOWN vector in the robot frame (x forward, y left, z up) for a lean of tilt_deg toward azimuth az_deg
    (0 = nose down / forward, 90 = left side down, -90 = right side down, 180 = backward)."""
    t, a = math.radians(tilt_deg), math.radians(az_deg)
    return [math.sin(t) * math.cos(a), math.sin(t) * math.sin(a), -math.cos(t)]


def main():
    floor = json.loads((HERE / 'floor_limits.json').read_text())
    rule = TiltRule.from_limits(floor)
    check('1 floor_limits.json: max_tilt_deg 15.0, max_forward_tilt_deg 15.5', (rule.base, rule.forward) == (15.0, 15.5), (rule.base, rule.forward))
    keep = {'start_max_tilt_deg': 10.0, 'static_max_tilt_deg': 10.0, 'max_gyro_rad_s': 3.0, 'max_heading_error_deg': 20.0,
            'stall_lag_deg': 6.0, 'stall_time_s': 0.6, 'static_max_gyro_rad_s': 0.5, 'static_max_joint_error_deg': 4.0}
    check('1 standing / start / static checks and the other floor watchdogs unchanged', all(floor[k] == v for k, v in keep.items()),
          {k: floor[k] for k in keep})

    def stops(t, az):
        return rule.check(grav(t, az))[1] is not None

    check('2 pure forward: 15.49 passes, 15.51 stops, boundary 15.5', not stops(15.49, 0) and stops(15.51, 0)
          and abs(rule.evaluate(grav(15.4, 0))['boundary_deg'] - 15.5) < 1e-9)
    check('2 pure forward: 15.0 .. 15.5 no longer stops (old uniform rule stopped at 15.0)', not any(stops(t, 0) for t in (15.01, 15.2, 15.45)))
    for az, side in ((90, 'left'), (-90, 'right')):
        check(f'3 pure roll {side}: 14.99 passes, 15.01 stops', not stops(14.99, az) and stops(15.01, az))
    check('4 backward pitch: 14.99 passes, 15.01 stops', not stops(14.99, 180) and stops(15.01, 180))
    check('4 backward diagonals (+-135 deg): boundary 15.0', all(abs(rule.evaluate(grav(14, a))['boundary_deg'] - 15.0) < 1e-9 for a in (135, -135)))
    b45 = rule.evaluate(grav(15, 45))['boundary_deg']
    check('5 diagonal 45 deg forward: boundary 15.25 (15.24 passes, 15.26 stops)', abs(b45 - 15.25) < 1e-9 and not stops(15.24, 45)
          and stops(15.26, 45), b45)
    check('5 right-side diagonal mirrors the left (-45 deg)', abs(rule.evaluate(grav(15, -45))['boundary_deg'] - 15.25) < 1e-9)
    bs = [rule.evaluate(grav(15, a))['boundary_deg'] for a in np.linspace(0, 90, 91)]
    check('5 roll consumes the forward margin: boundary falls monotonically 15.5 -> 15.0 from forward to sideways',
          all(x >= y - 1e-12 for x, y in zip(bs, bs[1:])) and abs(bs[0] - 15.5) < 1e-9 and abs(bs[-1] - 15.0) < 1e-9)
    allb = [rule.evaluate(grav(t, a))['boundary_deg'] for t in (0.5, 5, 15, 15.5, 30) for a in np.linspace(-180, 180, 721)]
    check('6 boundary within [15.0, 15.5] in every direction (cap 15.5)', min(allb) >= 15.0 - 1e-12 and max(allb) <= TILT_CAP_DEG + 1e-12,
          (min(allb), max(allb)))
    check('6 nothing above 15.5 total passes, in any direction', all(stops(15.51, a) for a in np.linspace(-180, 180, 361)))
    check('6 upright: no fault, boundary 15.0', rule.check([0, 0, -1])[1] is None and rule.evaluate([0, 0, -1])['boundary_deg'] == 15.0)
    for args, why in (((15.0, 15.6), 'forward above the 15.5 cap'), ((15.0, 14.9), 'forward below base'), ((15.6, 15.6), 'base above cap')):
        try:
            TiltRule(*args)
            check(f'7 refused: {why}', False)
        except ValueError:
            check(f'7 refused: {why}', True)
    check('7 old floor_limits without max_forward_tilt_deg = the old uniform rule', TiltRule.from_limits({'max_tilt_deg': 15.0}).forward == 15.0)
    check('7 invalid gravity (zero / NaN) is a fault', rule.check([0, 0, 0])[1] is not None and rule.check([float('nan'), 0, -1])[1] is not None)
    check('7 pitch / roll signs: forward lean -> pitch +, right side down -> roll +',
          rule.evaluate(grav(10, 0))['pitch_deg'] > 9.9 and rule.evaluate(grav(10, -90))['roll_deg'] > 9.9)
    log = HERE / 'logs' / 'ppo_floor_v13_cl_str_4000k_20261208_195322.json'
    if log.exists():
        L = json.loads(log.read_text())
        a = [x for x in L['imu_attempts'] if x['outcome'] == 'ok'][-1]           # the sample the stop tick used
        Rm = np.array(json.loads((HERE / 'hardware_config.json').read_text())['imu']['sensor_to_robot'])
        g = -(Rm @ np.array(a['g'])) / np.linalg.norm(a['g'])
        e, f = rule.check(g)
        check(f"8 19:53:22 stop sample: tilt {e['tilt_deg']:.2f}, pitch {e['pitch_deg']:+.2f}, roll {e['roll_deg']:+.2f} -> new boundary "
              f"{e['boundary_deg']:.2f}: {'would stop' if f else 'would continue'}", e['tilt_deg'] > 15.0 and 15.0 < e['boundary_deg'] <= 15.5)
    n, ok = len(R), sum(R)
    print(f"\n{ok}/{n} passed: {'ALL TILT-RULE TESTS PASSED' if ok == n else 'FAILURES'}")
    sys.exit(0 if ok == n else 1)


if __name__ == '__main__':
    main()
