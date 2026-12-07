"""Joint RECOVERY after a fall: brings joints that are OUTSIDE their walking (PPO) motion windows back to the
calibrated home crouch, through separately validated recovery envelopes. Never used by PPO, never automatic.

Two limit sets:
  walking windows   motor.MotionWindows - unchanged; the only windows MotionGuard allows during PPO / normal homing.
  recovery envelope recovery_limits.json - per servo, an interval that EXTENDS a walking window and was validated by
                    hand (see RECOVERY_VALIDATION.md). An entry is usable only if "validated": true, it contains home,
                    and it lies inside the calibrated mechanical range (raw_limit_counts +- mapping_tolerance_counts).

plan_recovery(run, q0, limits)   READ-ONLY. For every joint outside its walking window: is it inside a validated
                                 envelope, is the whole path to home inside envelope + window, does the path not
                                 increase the combined inward hip roll beyond its collision cap? Joints whose
                                 envelope was validated only with the OTHER joints at home ("independent_of_other_joints":
                                 false) move last, and at most one such joint may be out. Anything else: refused.
execute_recovery(run, rplan)     POWERED (after arming). One joint at a time, all others HELD at their measured pose,
                                 velocity-limited (<= speed_dps, default 8 deg/s), through Run.stream (stall 6 deg/0.6 s,
                                 communication, temperature, supply voltage, watchdog) plus: IMU freshness / rotation /
                                 tilt / timeout (homing._imu_check) and a stricter resistance rule for the moving joint
                                 (> RESIST_LAG_DEG behind the command for RESIST_TIME_S). Each joint is read back at home.
                                 MotionGuard uses the recovery windows ONLY inside this function (restored in finally).
The caller then re-plans with fresh readings and runs the normal homing (execute_home) with the walking windows, which
verifies all 8 joints at home before anything else may run.
"""
import json
import math
import os
import time
from contextlib import contextmanager
from pathlib import Path

import numpy as np

from .homing import FINAL_TOL_DEG, MAX_CORRECTION_DEG, _imu_check
from .motor import MotionGuard

DEFAULT_PATH = Path(__file__).resolve().parents[1] / 'recovery_limits.json'
SPEED_DPS = 8.0
RESIST_LAG_DEG, RESIST_TIME_S = 4.0, 0.3     # stricter than the stall rule (6 deg / 0.6 s), moving joint only
SETTLE_S, MARGIN_S = 0.6, 3.0
REQUIRED = ('servo_id', 'lo_deg', 'hi_deg', 'validated', 'validated_by', 'validated_on', 'method',
            'independent_of_other_joints')


def load_limits(path=None):
    path = Path(path or os.environ.get('BLUEBOT_RECOVERY_LIMITS') or DEFAULT_PATH)
    if not path.exists():
        return {'path': str(path), 'entries': {}, 'order': [], 'missing': True}
    d = json.loads(path.read_text())
    return {'path': str(path), 'entries': {int(e['servo_id']): e for e in d.get('envelopes', [])},
            'order': [int(x) for x in d.get('order', [])], 'missing': False}


class RecoveryWindows:
    """Walking windows, widened ONLY for joints with a usable (validated) recovery envelope."""

    def __init__(self, walking, by_id_extra):
        self.by_id = dict(walking.by_id)
        for sid, (lo, hi) in by_id_extra.items():
            wl, wh = self.by_id[sid]
            self.by_id[sid] = (min(wl, lo), max(wh, hi))

    def ok(self, sid, counts):
        lo, hi = self.by_id.get(sid, (1, 0))
        return lo <= counts <= hi


def _deg(sm, i, c):
    return math.degrees(sm.counts_to_rad(np.full(8, float(c)))[i])


def _cnt(sm, i, deg):
    q = np.zeros(8)
    q[i] = math.radians(deg)
    return float(sm.rad_to_counts(q)[i])


def check_entry(run, i, e):
    """Problems with one envelope entry (empty list = usable). Returns (problems, (lo_counts, hi_counts))."""
    sm, sid, name = run.sm, int(run.sm.ids[i]), run.sm.names[i]
    probs = [f'servo {sid} ({name}): recovery entry lacks "{k}"' for k in REQUIRED if k not in e]
    if probs:
        return probs, None
    if e['validated'] is not True:
        return [f'servo {sid} ({name}): recovery envelope {e["lo_deg"]:+.1f}..{e["hi_deg"]:+.1f} deg is NOT validated '
                '(see RECOVERY_VALIDATION.md)'], None
    if not all(str(e[k]).strip() for k in ('validated_by', 'validated_on', 'method')):
        return [f'servo {sid} ({name}): validation record incomplete (validated_by / validated_on / method)'], None
    lo, hi = float(e['lo_deg']), float(e['hi_deg'])
    if not lo < hi:
        return [f'servo {sid} ({name}): recovery envelope lo >= hi'], None
    home = math.degrees(run.home[i])
    if not lo <= home <= hi:
        return [f'servo {sid} ({name}): recovery envelope does not contain home {home:+.1f} deg'], None
    c = sorted((_cnt(sm, i, lo), _cnt(sm, i, hi)))
    tol = run.cfg['safety']['mapping_tolerance_counts']
    rlo, rhi = sorted(sm.raw_counts[i])
    if c[0] < rlo - tol - 1e-6 or c[1] > rhi + tol + 1e-6:
        mech = sorted((_deg(sm, i, rlo - tol), _deg(sm, i, rhi + tol)))
        return [f'servo {sid} ({name}): recovery envelope {lo:+.1f}..{hi:+.1f} deg exceeds the calibrated mechanical '
                f'range {mech[0]:+.1f}..{mech[1]:+.1f} deg (raw limits +- tolerance): invalid'], None
    return [], (int(math.ceil(c[0])), int(math.floor(c[1])))


def _inward(run, q):
    """Combined inward hip roll (rad, + = legs toward each other), as in ServoMap.safe_targets."""
    inward = -run.sm.roll_out_sign[[0, 1]] * np.asarray(q)[[0, 4]]
    return float(np.clip(inward, 0, None).sum())


def plan_recovery(run, q0, limits=None):
    """READ-ONLY recovery plan from the measured pose q0 (rad). Returns {'steps', 'problems', 'rows', 'windows'}."""
    limits = limits or load_limits()
    sm, win = run.sm, run.win
    counts = np.rint(sm.rad_to_counts(q0))
    problems, extra, steps, rows = [], {}, [], []
    out_idx = [i for i, sid in enumerate(sm.ids) if not win.ok(int(sid), int(counts[i]))]
    for i in out_idx:
        sid, name = int(sm.ids[i]), sm.names[i]
        cur, home = math.degrees(q0[i]), math.degrees(run.home[i])
        e = limits['entries'].get(sid)
        row = {'id': sid, 'joint': name, 'current_deg': round(cur, 2), 'home_deg': round(home, 2),
               'correction_deg': round(home - cur, 2), 'envelope_deg': None, 'validated': False}
        rows.append(row)
        if e is None:
            problems.append(f'servo {sid} ({name}) at {cur:+.1f} deg is outside its walking window and has NO recovery '
                            f'envelope in {limits["path"]}: unknown path - inspect and reposition by hand (power off)')
            continue
        row['envelope_deg'] = [e.get('lo_deg'), e.get('hi_deg')]
        p, ec = check_entry(run, i, e)
        if p:
            problems += p
            continue
        row['validated'] = True
        if not ec[0] <= counts[i] <= ec[1]:
            problems.append(f'servo {sid} ({name}) at {cur:+.1f} deg is OUTSIDE its validated recovery envelope '
                            f'{e["lo_deg"]:+.1f}..{e["hi_deg"]:+.1f} deg: refused')
            continue
        if abs(home - cur) > MAX_CORRECTION_DEG:
            problems.append(f'servo {sid} ({name}) needs {home - cur:+.1f} deg (> {MAX_CORRECTION_DEG:.0f}): reposition by hand')
            continue
        extra[sid] = ec
        steps.append({'idx': i, 'id': sid, 'joint': name, 'from_deg': cur, 'to_deg': home,
                      'independent': bool(e['independent_of_other_joints'])})
    dependent = [s for s in steps if not s['independent']]
    if len(dependent) > 1:
        problems.append('more than one joint whose envelope was validated only with the others at home is out: '
                        + ', '.join(f'ID {s["id"]}' for s in dependent) + ' - reposition by hand')
    # order: independent joints first (configured order, then ID), dependent joint last
    rank = {sid: k for k, sid in enumerate(limits['order'])}
    steps.sort(key=lambda s: (not s['independent'], rank.get(s['id'], 100 + s['id'])))
    # a dependent joint may move only when every OTHER joint is (or will be, after the earlier steps) in its window;
    # joints already inside their windows are held where they are, so that holds by construction once earlier steps ran
    # hip-to-hip collision: no recovery step may increase the combined inward hip roll above its cap
    q = np.array(q0, float)
    for s in steps:
        q1 = q.copy()
        q1[s['idx']] = math.radians(s['to_deg'])
        cap = sm.max_inward
        if _inward(run, q1) > cap and _inward(run, q1) > _inward(run, q) + 1e-9:
            problems.append(f'recovery step of ID {s["id"]} would increase the combined inward hip roll to '
                            f'{math.degrees(_inward(run, q1)):.1f} deg (cap {math.degrees(cap):.1f}): hip collision risk')
        q = q1
    return {'steps': steps, 'problems': problems, 'rows': rows, 'windows': RecoveryWindows(win, extra),
            'limits_path': limits['path']}


def print_plan(rplan, refuse=True):
    if not rplan['rows']:
        return
    print('\nRECOVERY PLAN (read-only; joints outside their WALKING windows):')
    print(f'  {"ID":>3s} {"joint":16s} {"current":>8s} {"home":>7s} {"correction":>10s} {"recovery envelope":>20s} validated')
    for r in rplan['rows']:
        env = r['envelope_deg']
        env_s = f'{env[0]:+7.1f}..{env[1]:+6.1f}' if env and None not in env else '      none'
        print(f'  {r["id"]:3d} {r["joint"]:16s} {r["current_deg"]:+8.1f} {r["home_deg"]:+7.1f} {r["correction_deg"]:+10.1f} '
              f'{env_s:>20s} {"yes" if r["validated"] else "NO"}')
    if rplan['steps'] and not rplan['problems']:
        print('  order (one joint at a time, all others held): '
              + ' -> '.join(f'ID {s["id"]} {s["from_deg"]:+.1f}->{s["to_deg"]:+.1f}' for s in rplan['steps'])
              + f'  at <= {SPEED_DPS:.0f} deg/s; envelopes from {rplan["limits_path"]}')
    for p in rplan['problems']:
        print(('  RECOVERY REFUSED: ' if refuse else '  RECOVERY WOULD BE REFUSED: ') + p)


@contextmanager
def recovery_guard(run, rwin):
    """MotionGuard + clipping windows widened to the validated recovery windows, restored on exit (also on errors)."""
    bus = run.bus
    saved = (bus.reader.bus, bus.windows, run.win)
    bus.reader.bus = MotionGuard(bus.reader.raw, rwin)
    bus.windows, run.win = rwin, rwin
    try:
        yield
    finally:
        bus.reader.bus, bus.windows, run.win = saved


def execute_recovery(run, rplan, speed_dps=SPEED_DPS, max_tilt_deg=None):
    if not run.armed:
        raise RuntimeError('recovery needs explicit arming first')
    if rplan['problems']:
        raise RuntimeError('recovery refused: ' + '; '.join(rplan['problems']))
    max_tilt_deg = max_tilt_deg if max_tilt_deg is not None else run.cfg['safety']['max_tilt_deg']
    allj = list(range(8))
    log = run.log.setdefault('recovery', {'steps': [], 'passed': False})
    t_all = time.monotonic()
    try:
        with recovery_guard(run, rplan['windows']):
            q_hold, _ = run.q_now()                          # fresh read right before torque goes on
            for s in rplan['steps']:
                i = s['idx']
                start = float(q_hold[i])
                goal = math.radians(s['to_deg'])
                T = max(1.0, abs(math.degrees(goal - start)) / speed_dps)
                t0 = time.monotonic()
                imu_check, stats = _imu_check(run, t0, T + SETTLE_S + MARGIN_S, max_tilt_deg)
                lag_since = [None]

                def target(t, i=i, start=start, goal=goal, T=T):
                    q = q_hold.copy()
                    q[i] = start + (goal - start) * min(t / T, 1.0)
                    return q

                def check(t, q_meas, i=i, sid=s['id']):
                    imu_check(t, q_meas)
                    lag = abs(math.degrees(q_meas[i] - target(max(t - 0.1, 0.0))[i]))    # ~1 cycle of servo delay
                    now = time.monotonic()
                    if lag > RESIST_LAG_DEG:
                        lag_since[0] = lag_since[0] or now
                        if now - lag_since[0] >= RESIST_TIME_S:
                            raise RuntimeError(f'servo {sid} {lag:.1f} deg behind its recovery command for '
                                               f'{RESIST_TIME_S} s: unexpected resistance / obstruction')
                    else:
                        lag_since[0] = None
                print(f'RECOVERY: ID {s["id"]} ({s["joint"]}) {math.degrees(start):+.1f} -> {s["to_deg"]:+.1f} deg in {T:.1f} s '
                      '(others held)', flush=True)
                run.stream(allj, target, T, check=check, start_q=q_hold)
                run.stream(allj, lambda t: target(T), SETTLE_S, check=lambda t, q: check(T + 0.1 + t, q))
                q_now, _ = run.q_now()
                err = math.degrees(q_now[i] - goal)
                log['steps'].append({'id': s['id'], 'from_deg': round(math.degrees(start), 2), 'to_deg': s['to_deg'],
                                     'final_error_deg': round(err, 2), 'seconds': round(time.monotonic() - t0, 2), 'imu': stats})
                if abs(err) > FINAL_TOL_DEG:
                    raise RuntimeError(f'servo {s["id"]} stopped {err:+.1f} deg from home after recovery: blocked or not following')
                q_hold = q_now.copy()
                q_hold[i] = goal
    except RuntimeError as e:
        log['error'] = str(e)
        raise RuntimeError(f'RECOVERY ABORTED: {e}') from None
    log.update({'passed': True, 'seconds': round(time.monotonic() - t_all, 2)})
    print('RECOVERY moves done: every recovered joint read back at home; walking windows restored', flush=True)


def plan_after_recovery(run, speed_dps):
    """Fresh read (torque still on, watchdog fed) -> plan for the NORMAL homing; refuses unless every joint is now
    inside its walking window."""
    if run.wd is not None:
        run.wd.feed()
    q0, c = run.q_now()
    if run.wd is not None:
        run.wd.feed()
    out = [f'ID {int(sid)} ({n}) {math.degrees(q):+.1f} deg' for sid, n, q in zip(run.sm.ids, run.sm.names, q0)
           if not run.win.ok(int(sid), int(c[int(sid)]))]
    if out:
        raise RuntimeError('after recovery still outside the walking windows: ' + ', '.join(out))
    dist = float(np.degrees(np.abs(run.home - q0)).max())
    return {'q0': q0, 'duration_s': max(2.0, dist / speed_dps), 'speed_dps': speed_dps, 'largest_correction_deg': dist,
            'problems': []}
