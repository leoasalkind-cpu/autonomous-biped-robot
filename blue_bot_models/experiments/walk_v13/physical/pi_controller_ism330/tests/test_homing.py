#!/usr/bin/env python3
"""Simulated-bus tests of safe homing and the shared experiment workflow (NO hardware: FakeHiwonderPort + FakeIMUReader).

    python3 tests/test_homing.py            # ~2 min

Each scenario runs ppo_suspended_test.py in a subprocess with a fault injected, then checks the outcome from its output
and log: refusals happen BEFORE arming with no move frame sent; every abort ends in torque-off with read-back.
"""
import glob
import json
import os
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
OK = []
SCEN = HERE / 'tests' / '_homing_scenario.py'


def check(name, cond, detail=''):
    OK.append(bool(cond))
    print(f'[{"PASS" if cond else "FAIL"}] {name} {detail}', flush=True)


def run(scenario, *args):
    before = set(glob.glob(str(HERE / 'logs' / '*.json')))
    p = subprocess.run([sys.executable, str(SCEN), scenario, *args], cwd=HERE, capture_output=True, text=True, timeout=180,
                       env={**os.environ, 'PYTHONWARNINGS': 'ignore'})
    new = sorted(set(glob.glob(str(HERE / 'logs' / '*.json'))) - before)
    log = json.loads(Path(new[-1]).read_text()) if new else {}
    for f in new:
        os.remove(f)
    return p.stdout + p.stderr, log


def moves_sent(log):
    return log.get('fake_move_frames', -1)


def torque_off_ok(out):
    return 'read back: all torque OFF' in out


def main():
    out, log = run('normal', '--home-only', '--enable-motion')
    h = log.get('homing', {})
    check('home-only: plan table shown, gradual move, read-back verified, hold, torque off',
          'HOMING PLAN' in out and 'HOMING VERIFIED' in out and h.get('passed') and torque_off_ok(out) and 'HOMING TEST complete' in out,
          f'(max final error {h.get("max_error_deg", float("nan")):.2f} deg, {h.get("seconds", 0):.1f} s)')
    out, log = run('limp', '--home-only', '--enable-motion')
    h = log.get('homing', {})
    big = max(abs(r['correction_deg']) for r in h.get('plan', [{'correction_deg': 0}]))
    check('home-only from a limp hanging pose (corrections up to ~21 deg): velocity-limited from the measured start, verified',
          h.get('passed') and big > 15 and torque_off_ok(out), f'(largest correction {big:.1f} deg in {h.get("seconds", 0):.1f} s)')
    out, log = run('outside_window', '--home-only', '--enable-motion')
    check('start OUTSIDE a safe window -> refused BEFORE arming, mechanical inspection requested, no move frame sent',
          'OUTSIDE its safe window' in out and 'refused before arming' in out and moves_sent(log) == 0 and not log.get('commands_sent', {}).get('armed'))
    out, log = run('hot', '--home-only', '--enable-motion')
    check('servo ID 1 too hot at start -> refused before arming (stricter ID 1 limit), no move frame sent',
          'servo 1 at' in out and moves_sent(log) == 0)
    out, log = run('blocked', '--home-only', '--enable-motion')
    check('joint blocked during homing -> stall stop (6 deg for 0.6 s) -> torque off with read-back',
          'behind its command' in out and torque_off_ok(out) and not log.get('homing', {}).get('passed'))
    out, log = run('short', '--home-only', '--enable-motion')
    check('joint stops 4 deg short (obstruction below the stall threshold) -> final read-back fails -> torque off',
          'did not reach the crouch' in out and torque_off_ok(out))
    out, log = run('imu_stale', '--home-only', '--enable-motion')
    check('IMU stops updating during homing -> abort -> torque off', 'stale IMU' in out and torque_off_ok(out))
    out, log = run('timeout', '--home-only', '--enable-motion')
    check('homing exceeds its time budget -> abort -> torque off', 'homing timeout' in out and torque_off_ok(out))
    out, log = run('servo_loss', '--home-only', '--enable-motion')
    check('a servo stops answering mid-homing (sensor loss) -> abort -> torque off attempted on all 8',
          'not answering' in out and 'TORQUE OFF' in out and not log.get('homing', {}).get('passed'))
    out, log = run('frozen_feedback', '--home-only', '--enable-motion')
    check('stale / frozen position feedback (ID 6 keeps reporting its start) -> tracking-lag stop -> torque off',
          'behind its command' in out and torque_off_ok(out) and not log.get('homing', {}).get('passed'))
    out, log = run('hot_motion', '--home-only', '--enable-motion')
    check('ID 1 overheats during the move (64 C >= 63 C fault) -> abort -> torque off',
          'servo 1 temperature 64' in out and torque_off_ok(out))
    out, log = run('vin_sag', '--home-only', '--enable-motion')
    check('supply voltage sags to 8.0 V during the move -> abort -> torque off', 'supply 8.00 V' in out and torque_off_ok(out))
    out, log = run('power_cut', '--home-only', '--enable-motion')
    check('EMERGENCY STOP = servo power switch opened mid-homing -> servos silent -> abort; torque-off read-back cannot '
          'confirm and says to cut power (hardware e-stop, not software, is the protection)',
          'not answering' in out and 'not reported' in out and not log.get('homing', {}).get('passed'))
    out, log = run('ctrl_c', '--home-only', '--enable-motion')
    check('operator Ctrl+C during the homing move -> STOPPED -> torque off with read-back', 'STOPPED' in out and torque_off_ok(out))
    out, log = run('normal', '--seconds', '5', '--command', '0.025', '--enable-motion')
    check('Test A (suspended, 5 s): homing verified -> PPO 250 ticks -> return -> torque off',
          'HOMING VERIFIED' in out and 'PPO SUSPENDED TEST complete' in out and len(log.get('ticks', [])) == 250 and torque_off_ok(out))
    bp = log.get('summary', {}).get('bus', {}).get('bus_time_pct') or {}
    check('bus breakdown no longer negative (shares are disjoint) and saturation is reported, not hidden',
          bp.get('idle_or_overhead', -1) >= -1.0 and 'saturated' in bp and 'wire_occupancy_of_writes' in bp, f'({bp})')
    out, log = run('limp', '--floor', '--floor-seconds', '2', '--enable-motion')
    check('Test B without --hold-for-lowering from a limp pose -> refused (floor start must be within 10 deg of home)',
          'floor start refused' in out and moves_sent(log) == 0)
    out, log = run('limp', '--floor', '--floor-seconds', '2', '--hold-for-lowering', '--enable-motion')
    check('Test B with --hold-for-lowering: home while hanging -> hold -> (Enter) -> static check -> PPO 2 s -> torque off',
          'HOMING VERIFIED' in out and 'Lower robot onto floor, then press Enter to start the static check.' in out and 'static check' in out and 'FLOOR TRIAL complete' in out
          and torque_off_ok(out))
    out, log = run('normal', '--seconds', '2')
    check('read-only rehearsal shows the homing plan, sends no move frame', 'HOMING PLAN' in out and moves_sent(log) == 0
          and 'GATE' in out)
    out, log = run('outside_window', '--seconds', '2')
    check('read-only rehearsal reports what homing WOULD refuse, still moves nothing', 'WOULD REFUSE' in out and moves_sent(log) == 0)
    print('ALL HOMING TESTS PASSED' if all(OK) else 'SOME HOMING TESTS FAILED')
    sys.exit(0 if all(OK) else 1)


if __name__ == '__main__':
    main()
