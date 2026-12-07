#!/usr/bin/env python3
"""Heading watchdog for turn walkers vs straight walkers (Mac and Pi; NOTHING MOVES; the launcher runs use --fake).

    python3 tests/test_heading_watchdog.py

The real TurnWalkController (bundle v17_turn_k3_2500k) is fed synthetic IMU yaw traces (everything else at rest); the launcher's check
bluebot_deploy.heading_watchdog.heading_check(ctl, 20) runs every tick exactly as in the floor loop. Cases:
  correct LEFT / RIGHT 90 deg turns (yaw follows the steering target 0.4 s late with a +-3 deg step sway): cross 20 deg from the
  starting yaw, no fault, finish, final heading command yaw +-90; the same across the +-180 deg wrap; wrong-way rotation (both
  directions), overshoot past the final heading, a sudden 25 deg slip, excessive lag (slow or stalled turn) and drift while standing
  -> fault against the independently anchored plan / final heading;
  straight walkers: heading_check gives exactly the old inline value and decision on drifting / wrapping yaw traces;
  launcher --fake: turn rehearsal / 30 s fake floor run complete; option refusals.
  2026-12-06: the 30 s fake floor run pins the simulated bus timing (--fake-txn-ms FAKE_TXN_MS) and requires the HEADING fault to be
  the first and only fault with feedback age well inside the unchanged 120 ms servo limit. At the 4 ms default the fake bus was
  saturated on the Pi (8 ms per read, 1.8 reads/tick, same-joint gap up to 125 ms), so a random stale-servo stop could win the race
  against the heading crossing (~5.06 s). Separately, deliberately stale feedback (a simulated servo stops replying: servo 7 at
  3.5 s, servo 2 at 4.2 s) must still stop the launcher with 'stale servo' and torque off.
"""
import json
import math
import re
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE))

import numpy as np  # noqa: E402

from bluebot_deploy.controller import WalkController  # noqa: E402
from bluebot_deploy.composite import CompositeActor  # noqa: E402
from bluebot_deploy.heading_watchdog import heading_check  # noqa: E402
from bluebot_deploy.turn import TurnComposite, TurnWalkController  # noqa: E402

W = HERE / 'artifacts' / 'walkers'
TURN = 'v17_turn_k3_2500k'
LIMIT = 20.0
SERVO_LIMIT_MS = 120.0            # the launcher's SERVO_MAX_AGE_S (unchanged); asserted below
FAKE_TXN_MS = '0.5'               # simulated reply time; measured peak feedback age: Pi 52-62 ms at 1.0 ms (5/5 runs), Mac 63 ms at 0.5 ms
AGE_MARGIN_MS = 30.0              # heading case: peak feedback age must stay >= this far below the servo limit
R = []


def check(name, ok, detail=''):
    R.append(bool(ok))
    print(f"[{'PASS' if ok else 'FAIL'}] {name}" + (f': {detail}' if detail else ''))


def wrapd(x):
    return (x + 180.0) % 360.0 - 180.0


def run_turn(angle, yaw_fn, yaw0_deg=0.0, seconds=30.0, turn_at=3.0):
    """yaw_fn(t, hist) -> yaw deg (absolute); hist = list of (t, heading_target_deg). Returns the record of the run."""
    cfg = json.loads((W / TURN / 'deploy_config.json').read_text())
    home = np.array(cfg['home_rad'])
    grav, gyro, q, qd = np.array([0, 0, -1.0]), np.zeros(3), home.copy(), np.zeros(8)
    ctl = TurnWalkController(cfg, TurnComposite(W / TURN), angle, turn_at)
    yaw = math.radians(yaw0_deg)
    ctl.start(grav, gyro, q, qd, yaw, 0.0)
    hist, v, fault, max_err, max_from_start = [], 0.0, None, 0.0, 0.0
    prev = yaw0_deg
    for k in range(int(round(seconds / ctl.dt))):
        err, ref, f = heading_check(ctl, LIMIT)
        max_err = max(max_err, err)
        max_from_start = max(max_from_start, abs(wrapd(math.degrees(ctl.yaw) - yaw0_deg)))
        if f and fault is None:
            fault = {'t': round(ctl.t, 2), 'text': f, 'yaw_deg': round(math.degrees(ctl.yaw), 1), 'ref_deg': round(math.degrees(ctl.heading_target), 1),
                     'phase': ctl.phase_name}
            break
        ctl.act()
        hist.append((ctl.t, math.degrees(ctl.heading_target)))
        v = min(0.025, v + 0.01 * ctl.dt)
        ctl.set_command(v)
        y = yaw_fn(ctl.t + ctl.dt, hist)
        g = np.array([0.0, 0.0, math.radians(wrapd(y - prev)) / ctl.dt])      # IMU yaw rate consistent with the trace
        prev = y
        ctl.advance(grav, g, q, qd, math.radians(wrapd(y)))
    L = ctl.turn_log
    return {'fault': fault, 'max_err_deg': round(max_err, 2), 'log': L, 'max_from_start_deg': round(max_from_start, 1), 'final_target_deg': round(wrapd(math.degrees(ctl.heading_target)), 2),
            'yaw_end_deg': round(wrapd(math.degrees(ctl.yaw)), 2), 'phase': ctl.phase_name}


def follow(lag=0.4, sway=3.0, extra=None):
    """yaw = the commanded heading target `lag` s ago + a step-frequency sway (+ optional extra(t) deg)."""
    def fn(t, hist):
        past = [h for (tt, h) in hist if tt <= t - lag]
        base = past[-1] if past else hist[0][1]
        return base + sway * math.sin(2 * math.pi * t / 0.51) + (extra(t) if extra else 0.0)
    return fn


def main():
    for angle, y0, tag in ((90.0, 0.0, 'LEFT'), (-90.0, 0.0, 'RIGHT'), (90.0, 170.0, 'LEFT across +180'), (-90.0, -170.0, 'RIGHT across -180')):
        r = run_turn(angle, follow(), yaw0_deg=y0)
        L = r['log']
        want = wrapd(L['h_cmd_deg'] + angle) if L['h_cmd_deg'] is not None else None
        ok = (r['fault'] is None and L['brake_t'] is not None and want is not None and abs(wrapd(r['final_target_deg'] - want)) <= 8.0 + 1e-6
              and r['max_from_start_deg'] > 20.0 and r['phase'] == 'standing' and abs(wrapd(L['h_final_deg'] - L['h_cmd_deg'] - angle)) < 1e-6)
        check(f'correct {tag} 90 deg turn: crosses 20 deg from the starting yaw, no fault, finishes, final heading = command yaw {angle:+g}', ok,
              f"max {r['max_from_start_deg']} deg from start; command yaw {L['h_cmd_deg']} -> final {L['h_final_deg']}; max |tracking error| vs plan "
              f"{r['max_err_deg']} deg; profile done {L['profile_done_t']} s, brake {L['brake_t']} s, end phase {r['phase']}")
    for angle, tag in ((90.0, 'commanded LEFT, robot spins RIGHT'), (-90.0, 'commanded RIGHT, robot spins LEFT')):
        s = -math.copysign(15.0, angle)
        r = run_turn(angle, lambda t, h, s=s: s * max(0.0, t - 3.0))
        check(f'wrong-way rotation ({tag} at 15 deg/s) -> fault', r['fault'] is not None, json.dumps(r['fault']))
    def overshoot(t, hist):                                  # follows, then keeps rotating left past the final heading at 10 deg/s
        base = follow()(t, hist)
        return base + (10.0 * (t - 11.0) if t > 11.0 else 0.0)
    r = run_turn(90.0, overshoot)
    check('overshoot past the final heading (keeps rotating left at 10 deg/s) -> fault', r['fault'] is not None, json.dumps(r['fault']))
    r = run_turn(90.0, follow(extra=lambda t: 25.0 if t >= 6.0 else 0.0))
    check('sudden 25 deg slip away from the trajectory mid-turn -> fault', r['fault'] is not None and r['fault']['phase'] == 'turn', json.dumps(r['fault']))
    def slow(t, hist, st={'y': None}):                       # a robot that turns at most 8 deg/s toward the target (plan peaks at 28 deg/s)
        tgt = hist[-1][1]
        st['y'] = tgt if st['y'] is None else st['y'] + max(-8.0 * 0.02, min(8.0 * 0.02, tgt - st['y']))
        return st['y'] + 3.0 * math.sin(2 * math.pi * t / 0.51)
    r = run_turn(90.0, slow)
    check('excessive lag: robot turns at most 8 deg/s (plan peaks at 28 deg/s) -> fault against the planned trajectory',
          r['fault'] is not None and 'planned turn trajectory' in r['fault']['text'], json.dumps(r['fault']))
    r = run_turn(90.0, lambda t, h: 0.0)
    check('excessive lag: stalled turn (robot never rotates) -> fault (the plan does not wait for the robot)',
          r['fault'] is not None and r['fault']['t'] < 3.0 + 6.0, json.dumps(r['fault']))
    def drift(t, hist):                                      # completes the turn, then drifts left at 2 deg/s while standing
        return follow()(t, hist) + (2.0 * (t - 12.0) if t > 12.0 else 0.0)
    r = run_turn(90.0, drift)
    check('slow heading drift after the turn (2 deg/s while standing) -> fault against the commanded final heading',
          r['fault'] is not None and r['fault']['phase'] in ('stopping', 'standing') and 'commanded final heading' in r['fault']['text'], json.dumps(r['fault']))
    # ---- straight walkers: identical to the old inline expression
    cfg = json.loads((W / 'v13_cl_str_4000k' / 'deploy_config.json').read_text())
    ctl = WalkController(cfg, CompositeActor(W / 'v13_cl_str_4000k'))
    home = np.array(cfg['home_rad'])
    rng = np.random.default_rng(5)
    for y0 in (0.0, 175.0, -178.0):
        ctl.start(np.array([0, 0, -1.0]), np.zeros(3), home, np.zeros(8), math.radians(y0), 0.0)
        same, first_old, first_new = True, None, None
        for k in range(3000):
            y = y0 + 0.5 * k * 0.02 + rng.normal(0, 2.0)
            ctl.yaw = math.radians(wrapd(y))
            old = abs(math.degrees((ctl.yaw - ctl.heading_target + math.pi) % (2 * math.pi) - math.pi))
            new, ref, f = heading_check(ctl, LIMIT)
            same &= (old == new) and ((old > LIMIT) == (f is not None)) and ref == 'starting yaw'
            if old > LIMIT and first_old is None:
                first_old = k
            if f and first_new is None:
                first_new = k
                same &= f == f'floor: heading off by {old:.0f} deg > {LIMIT} (slip / spin)'
        check(f'straight walker (start yaw {y0:+g} deg, drift 0.5 deg/s + noise): identical value, decision, tick and text', same and first_old == first_new,
              f'first fault tick old {first_old} / new {first_new}')
    # ---- launcher (--fake: simulated bus + IMU, nothing real)
    py = sys.executable
    env = {**__import__('os').environ, 'PYTHONDONTWRITEBYTECODE': '1'}

    def launch(*args):
        p = subprocess.run([py, str(HERE / 'ppo_suspended_test.py'), '--fake', *args], capture_output=True, text=True, timeout=300, env=env)
        out = p.stdout + p.stderr
        logp = next((ln.split('log: ', 1)[1].strip() for ln in p.stdout.splitlines() if ln.startswith('log: ')), None)
        lg = json.loads(Path(logp).read_text()) if logp else {}
        if logp:
            Path(logp).unlink()
        return p.returncode, out, lg
    rc, out, lg = launch('--walker', TURN, '--seconds', '5', '--command', '0.025', '--turn', 'left', '--turn-at', '3')
    check('launcher --fake rehearsal, turn left at 3 s: turn commanded, reference = trajectory in the per-tick log', 'TURN LEFT 90 deg' in out
          and (lg.get('turn') or {}).get('command_t') == 3.0 and any((t.get('stop') or {}).get('heading_ref_deg') not in (None, 0.0) for t in lg.get('ticks', [])),
          out.strip().splitlines()[-1][:120] if out.strip() else '')
    import ppo_suspended_test as L
    check('servo staleness limit unchanged (120 ms) and heading limit 20 deg', abs(1000 * L.SERVO_MAX_AGE_S - SERVO_LIMIT_MS) < 1e-9 and LIMIT == 20.0,
          f'SERVO_MAX_AGE_S {L.SERVO_MAX_AGE_S}')
    floor30 = ('--walker', TURN, '--enable-motion', '--floor', '--floor-seconds', '30', '--hold-for-lowering', '--cover', 'both', '--mass-kg', '1.76',
               '--turn', 'right', '--turn-at', '3')
    rc, out, lg = launch('--fake-txn-ms', FAKE_TXN_MS, *floor30)
    TO = lg.get('turn_outcome') or {}
    tk = [t for t in lg.get('ticks', []) if (t.get('stop') or {}).get('turn_phase') == 'turn']
    fields = tk and all(k in tk[-1]['stop'] for k in ('turn_phase', 'planned_deg', 'measured_deg', 'track_err_deg', 'watchdog_ref'))
    ft = lg.get('fault_tick') or {}
    ff = ft.get('faults') or []
    earlier = [x['faults'] for x in lg.get('ticks', []) if x.get('faults')]
    peak = max((max(x['age_ms']) for x in lg.get('ticks', [])), default=None)
    yaws = [x['yaw'] for x in lg.get('ticks', [])]
    yaw_span = math.degrees(max(yaws) - min(yaws)) if yaws else None   # fake IMU: fixed yaw (filter noise only)
    torque = 'all torque OFF' in out
    check('launcher --fake 30 s floor run, turn right, fake yaw never rotates: FIRST and ONLY fault = heading against the planned turn '
          '(no stale / other fault before or with it), logged stop reason, torque off read back; per-tick phase / planned / measured / '
          'signed tracking error; feedback age inside the 120 ms servo limit with margin',
          rc != 0 and len(ff) == 1 and ff[0].startswith('floor: heading off by') and 'planned turn trajectory' in ff[0] and not earlier
          and 'heading off' in str(lg.get('stop_reason')) and 'planned turn trajectory' in str(lg.get('stop_reason'))
          and TO.get('success') is False and 'heading off' in str(TO.get('stop_reason')) and torque and yaw_span is not None and yaw_span < 0.5
          and fields and tk[-1]['stop']['planned_deg'] < 0 and peak is not None and peak <= SERVO_LIMIT_MS - AGE_MARGIN_MS,
          json.dumps({'fault_t': ft.get('t'), 'faults': ff, 'stop_reason': lg.get('stop_reason'), 'peak_feedback_age_ms': peak,
                      'yaw_span_deg': yaw_span, 'torque_off_read_back': torque, 'last_turn_tick': tk[-1]['stop'] if tk else None})[:400])
    # deliberately stale servo feedback still stops the launcher (stale servo -> TORQUE OFF), before the heading would
    rc, out, lg = launch('--fake-txn-ms', FAKE_TXN_MS, '--fake-dead-servo', '7', '--fake-dead-at', '3.5', *floor30)
    ft, dd = lg.get('fault_tick') or {}, lg.get('fake_dead_servo') or {}
    ff = ft.get('faults') or []
    lag = (ft.get('t', 0) - dd.get('t', 0)) * 1000 if dd and ft else None
    age7 = [float(m.group(1)) for f in ff for m in [re.match(r'stale servo 7 \(left_hip_pitch\) (\d+) ms', f)] if m]
    # the dead servo cannot answer the torque read-back: MOVE_STOP + release go to all 8, no servo reads back ON, 7 not reported
    torque_dead = 'MOVE_STOP + release sent to all 8' in out and ('STILL ON [] / not reported [7]' in out or 'all torque OFF' in out)
    check('launcher --fake, servo 7 (left_hip_pitch) stops replying at 3.5 s: SAFETY STOP stale servo 7 (age >= 120 ms) within 200 ms, logged '
          'stop reason, torque off sent to all 8 (none reads back ON; the dead servo cannot report), no heading fault',
          rc != 0 and age7 and age7[0] >= SERVO_LIMIT_MS and not any('heading' in f for f in ff)
          and 'stale servo 7' in str(lg.get('stop_reason')) and torque_dead and lag is not None and 0 < lag <= 200,
          json.dumps({'dead': dd, 'fault_t': ft.get('t'), 'faults': ff, 'lag_ms': lag, 'stop_reason': lg.get('stop_reason')})[:300])
    rc, out, lg = launch('--fake-txn-ms', FAKE_TXN_MS, '--fake-dead-servo', '2', '--fake-dead-at', '4.2', *floor30)
    ft, dd = lg.get('fault_tick') or {}, lg.get('fake_dead_servo') or {}
    ff = ft.get('faults') or []
    lag = (ft.get('t', 0) - dd.get('t', 0)) * 1000 if dd and ft else None
    check('launcher --fake, servo 2 (right_knee) stops replying at 4.2 s (mid-turn, other leg): SAFETY STOP stale servo 2 within 200 ms, '
          'torque off sent to all 8, no heading fault',
          rc != 0 and any(f.startswith('stale servo 2 ') for f in ff) and not any('heading' in f for f in ff)
          and 'stale servo 2' in str(lg.get('stop_reason')) and 'MOVE_STOP + release sent to all 8' in out and 'STILL ON [] ' in out
          and lag is not None and 0 < lag <= 200,
          json.dumps({'dead': dd, 'fault_t': ft.get('t'), 'faults': ff, 'lag_ms': lag, 'stop_reason': lg.get('stop_reason')})[:300])
    for args, want in ((['--walker', TURN, '--seconds', '5', '--command', '0.025'], 'give --turn left or --turn right'),
                       (['--walker', TURN, '--seconds', '5', '--command', '0.025', '--turn', 'left', '--turn-at', '4'], 'refused'),
                       (['--walker', TURN, '--enable-motion', '--floor', '--floor-seconds', '15', '--hold-for-lowering', '--cover', 'both', '--mass-kg', '1.76',
                         '--turn', 'left'], 'use --floor-seconds 30'),
                       (['--walker', TURN, '--enable-motion', '--floor', '--floor-seconds', '31', '--hold-for-lowering', '--cover', 'both', '--mass-kg', '1.76',
                         '--turn', 'left'], 'above the maximum 30'),
                       (['--walker', 'v13_cl_str_4000k', '--enable-motion', '--floor', '--floor-seconds', '30', '--hold-for-lowering', '--cover', 'both',
                         '--mass-kg', '1.76'], 'above the maximum 15'),
                       (['--walker', 'v13_cl_str_4000k', '--seconds', '5', '--command', '0.025', '--turn', 'left'], 'only for turn walkers')):
        rc, out, _ = launch(*args)
        check(f"launcher refuses {' '.join(a for a in args[2:] if a not in ('--hold-for-lowering', '--cover', 'both', '--mass-kg', '1.76'))}",
              rc != 0 and want in out, out.strip().splitlines()[-1][:140] if out.strip() else '')
    n = sum(R)
    print(f'\n{n}/{len(R)} passed: ' + ('ALL HEADING-WATCHDOG TESTS PASSED' if n == len(R) else 'FAILURES'))
    return 0 if n == len(R) else 1


if __name__ == '__main__':
    sys.exit(main())
