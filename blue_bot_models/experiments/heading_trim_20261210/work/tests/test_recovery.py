#!/usr/bin/env python3
"""Joint-recovery tests on the SIMULATED servo bus (never hardware): ppo_suspended_test.py --home-only --recover with
displaced start poses, invalid / unknown / unvalidated recovery envelopes and faults injected DURING the recovery move.

    python3 tests/test_recovery.py
"""
import json
import math
import os
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE))
SCEN = HERE / 'tests' / '_homing_scenario.py'
T = HERE / 'tests'
OK = []


def check(name, cond, detail=''):
    OK.append(bool(cond))
    print(f'[{"PASS" if cond else "FAIL"}] {name} {detail}', flush=True)


def run(scenario, start, limits=None, *extra):
    before = set((HERE / 'logs').glob('*.json'))
    env = {**os.environ, 'PYTHONWARNINGS': 'ignore', 'RECOVER_START': start}
    if limits:
        env['BLUEBOT_RECOVERY_LIMITS'] = str(T / limits)
    else:
        env.pop('BLUEBOT_RECOVERY_LIMITS', None)
    args = list(extra) or ['--home-only', '--recover', '--enable-motion']
    p = subprocess.run([sys.executable, str(SCEN), scenario, *args], cwd=HERE, capture_output=True, text=True, timeout=240, env=env)
    new = sorted(set((HERE / 'logs').glob('*.json')) - before)
    log = json.loads(new[-1].read_text()) if new else {}
    for f in new:
        os.remove(f)
    return p.stdout + p.stderr, log


def torque_off(out):
    return 'read back: all torque OFF' in out


def moves(log):
    return log.get('fake_move_frames', -1)


def aborted_in_recovery(out, log, why):
    return ('RECOVERY ABORTED' in out and why.lower() in out.lower() and 'HOMING VERIFIED' not in out
            and not log.get('recovery', {}).get('passed'))


def main():
    out, log = run('normal', 'id1')
    check('ID1 at -26.9 deg with the SHIPPED limits (ID1 envelope not validated) -> refused before arming, nothing moves',
          'NOT validated' in out and 'refused before arming' in out and moves(log) == 0)

    out, log = run('normal', 'id1', 'recovery_limits_id1_validated.json')
    st = log.get('recovery', {}).get('steps', [])
    h = log.get('homing', {})
    check('ID1 -26.9 -> -12 deg through a validated envelope, then normal homing verifies all 8, torque off',
          st and st[0]['id'] == 1 and abs(st[0]['final_error_deg']) <= 2.4 and h.get('passed') and torque_off(out)
          and '(after RECOVERY)' in out,
          f'(ID1 {st[0]["from_deg"] if st else "?"} -> error {st[0]["final_error_deg"] if st else "?"} deg in '
          f'{st[0]["seconds"] if st else "?"} s; homing max error {h.get("max_error_deg", float("nan")):.2f} deg)')

    out, log = run('normal', 'all', 'recovery_limits_all_validated.json')
    order = [s['id'] for s in log.get('recovery', {}).get('steps', [])]
    h = log.get('homing', {})
    check('all 8 displaced (4 outside their walking windows): one at a time, ID1 (dependent) last, all 8 verified',
          order == [5, 2, 8, 1] and h.get('passed') and torque_off(out), f'(order {order}, homing max error '
          f'{h.get("max_error_deg", float("nan")):.2f} deg)')

    out, log = run('normal', 'all', 'recovery_limits_id1_validated.json')
    check('joints outside their windows with NO recovery envelope (unknown path) -> refused before arming',
          'NO recovery envelope' in out and 'refused before arming' in out and moves(log) == 0)

    out, log = run('normal', 'id1', 'recovery_limits_beyond_mechanical.json')
    check('envelope beyond the calibrated mechanical range (-30 deg) -> invalid, refused before arming',
          'exceeds the calibrated mechanical range' in out and moves(log) == 0)

    out, log = run('normal', 'id1', 'recovery_limits_incomplete.json')
    check('validated=true but no validated_by -> refused before arming',
          'validation record incomplete' in out and moves(log) == 0)

    out, log = run('normal', 'id1', 'recovery_limits_id1_validated.json', '--floor', '--recover', '--enable-motion')
    check('--recover with walking (floor) -> refused', 'only allowed with --home-only' in out and moves(log) == 0)

    out, log = run('normal', 'id1', 'recovery_limits_id1_validated.json', '--home-only', '--recover')
    check('read-only rehearsal (no --enable-motion) shows the recovery plan and moves nothing',
          'RECOVERY PLAN' in out and moves(log) == 0)

    # ---- 2026-11-21 case: ID5 left ankle at -30.5 (past its calibrated end), ID4 right hip roll at -11.5 (inward)
    out, log = run('normal', 'id5_id4')
    check('ID5 -30.5 + ID4 -11.5 with the SHIPPED limits (not validated) -> refused before arming, nothing moves',
          'NOT validated' in out and 'refused before arming' in out and moves(log) == 0)
    out, log = run('normal', 'id5_id4', 'recovery_limits_id5_id4_validated.json')
    st = log.get('recovery', {}).get('steps', [])
    h = log.get('homing', {})
    check('validated envelopes: ID4 (independent) first, then ID5 (dependent), then normal homing verifies all 8',
          [x['id'] for x in st] == [4, 5] and all(abs(x['final_error_deg']) <= 2.4 for x in st) and h.get('passed') and torque_off(out),
          f"(steps {[(x['id'], x['from_deg'], x['final_error_deg']) for x in st]})")
    out, log = run('normal', 'id5_id4', 'recovery_limits_id5_id4_both_dependent.json')
    check('both envelopes validated only with the other joints at home -> refused (cannot order them safely)',
          'more than one joint' in out and moves(log) == 0)
    out, log = run('normal', 'id5_beyond', 'recovery_limits_id5_id4_validated.json')
    check('ID5 at -31.3 (past raw end - 6 counts) -> refused before arming as a mapping / calibration problem',
          'outside its measured mechanical range' in out and moves(log) == 0)
    out, log = run('normal', 'id5_id4', 'recovery_limits_id5_id4_validated.json', '--home-only', '--recover', '--enable-motion', '--fake-blocked', '5')
    check('ID5 blocked during its recovery -> abort, torque off, homing never runs',
          'RECOVERY ABORTED' in out and 'HOMING VERIFIED' not in out and torque_off(out),
          next((l.strip()[:110] for l in out.splitlines() if 'RECOVERY ABORTED' in l), ''))

    faults = [('normal', ['--fake-blocked', '1'], 'behind'),
              ('resist', [], 'unexpected resistance'),
              ('hot_motion', [], 'temperature'),
              ('vin_sag', [], 'supply'),
              ('imu_late', [], 'stale IMU'),
              ('servo_loss', [], 'not answering'),
              ('power_cut', [], 'not answering')]
    for sc, extra, why in faults:
        out, log = run(sc, 'id1', 'recovery_limits_id1_validated.json', '--home-only', '--recover', '--enable-motion', *extra)
        ok = aborted_in_recovery(out, log, why)
        if sc in ('power_cut', 'servo_loss'):           # a silent servo cannot confirm torque off: reported, not claimed
            ok = ok and 'TORQUE OFF' in out and 'not reported' in out
        else:
            ok = ok and torque_off(out)
        last = next((l for l in out.splitlines() if 'RECOVERY ABORTED' in l), out.strip().splitlines()[-1] if out else '')
        check(f'fault during recovery: {"blocked ID1" if extra else sc} -> abort + torque off', ok, f'({last.strip()[:120]})')

    out, log = run('ctrl_c_late', 'id1', 'recovery_limits_id1_validated.json')
    check('Ctrl+C during the recovery move -> stopped, torque off, homing never ran',
          'RECOVERY: ID 1' in out and 'STOPPED' in out and torque_off(out) and 'HOMING VERIFIED' not in out)

    # the recovery windows never leak into the walking guard
    from types import SimpleNamespace
    import numpy as np
    import motor_test
    from bluebot_deploy import recovery as R
    r = motor_test.Run(SimpleNamespace(fake=True, fake_limp=False, fake_blocked=None))
    q = np.array(r.home, float)
    q[r.sm.names.index('right_ankle')] = math.radians(-26.9)
    lim = R.load_limits(T / 'recovery_limits_id1_validated.json')
    rp = R.plan_recovery(r, q, lim)
    c1 = int(round(r.sm.rad_to_counts(q)[r.sm.names.index('right_ankle')]))
    walk_guard, walk_win = r.bus.reader.bus, r.win
    inside = None
    try:
        with R.recovery_guard(r, rp['windows']):
            inside = r.bus.windows.ok(1, c1)
            raise RuntimeError('simulated abort inside recovery')
    except RuntimeError:
        pass
    check('recovery windows allow ID1 at -26.9 only INSIDE recovery; walking guard/windows restored after an abort',
          inside is True and r.bus.reader.bus is walk_guard and r.win is walk_win and not r.win.ok(1, c1)
          and not r.bus.windows.ok(1, c1), f'(counts {c1}, walking window {walk_win.by_id[1]})')
    lim0 = R.load_limits(HERE / 'recovery_limits.json')
    check('shipped recovery_limits.json: ID1 entry present but NOT validated (no envelope usable before validation)',
          lim0['entries'][1]['validated'] is False)

    print(f'\n{sum(OK)}/{len(OK)} passed')
    sys.exit(0 if all(OK) else 1)


if __name__ == '__main__':
    main()
