"""Safe automatic homing, shared by every powered experiment (ppo_suspended_test.py suspended / floor / --home-only and
motor_test.py --home). It reuses the existing safe motor interface (motor_test.Run: MotorBus + MotionGuard + motion
windows + Run.stream with its stall / communication / temperature checks); there is no second motor path.

  plan_home(run)          READ-ONLY: reads all 8 servos (+ temperature / voltage via Run.precheck), compares each with
                          the calibrated home crouch, prints the correction per joint, and REFUSES before arming if a
                          joint is outside its measured mechanical range (mapping / calibration problem), outside its
                          safe motion window (mechanical inspection - never forced through), or further than
                          MAX_CORRECTION_DEG from home (move it closer by hand, servo power off).
  execute_home(run, plan) POWERED (after arming, watchdog running): gradual move at <= speed_dps, velocity-limited from
                          the MEASURED start (no initial jump); every cycle: positions read back, stall rule (6 deg
                          behind for 0.6 s), communication, temperature (Run.stream), plus IMU freshness, body rotation,
                          tilt and an overall timeout (check hook). Then settle and VERIFY: every joint within
                          FINAL_TOL_DEG of home (dashboard read-back rule, 10 counts) or abort.
  hold_until_enter(run)   POWERED: holds the verified crouch (still streaming, watchdog fed) while the operator lowers the
                          robot onto the floor; Enter continues, Ctrl+C / timeout / any fault -> torque off.
Every abort raises RuntimeError -> the caller's finally block releases torque on all 8 servos with read-back.
The right ankle (ID 1) keeps the -19.8 deg floor (motion windows) and its stricter temperature limits (Run.temp_lim).
"""
import math
import select
import sys
import time

import numpy as np

MAX_CORRECTION_DEG = 45.0     # larger corrections: reposition by hand with servo power off
FINAL_TOL_DEG = 10 * 0.24     # dashboard read-back rule: within 10 counts of the target after settling
SETTLE_S = 0.8
TIMEOUT_MARGIN_S = 4.0
MAX_GYRO_RAD_S = 3.0          # floor_limits.json max_gyro_rad_s (abrupt motion while homing = something is wrong)


def plan_home(run, speed_dps=15.0, refuse=True, recover=False):
    """recover=True: joints outside their walking window are judged by recovery.plan_recovery (validated recovery
    envelopes) instead of being refused outright; the plan then carries 'recovery'."""
    sm, win = run.sm, run.win
    q0 = run.precheck()                                  # reads all 8 (raises if one is silent) + temperature / voltage
    counts = np.rint(sm.rad_to_counts(q0))
    tol = run.cfg['safety']['mapping_tolerance_counts']
    rows, problems = [], []
    for i, (name, sid) in enumerate(zip(sm.names, sm.ids)):
        sid = int(sid)
        lo_c, hi_c = win.by_id[sid]
        wlo, whi = sorted(sm.counts_to_rad(np.full(8, c))[i] for c in (lo_c, hi_c))
        cur, home = math.degrees(q0[i]), math.degrees(run.home[i])
        rlo, rhi = sorted(sm.raw_counts[i])
        r = {'id': sid, 'joint': name, 'current_deg': round(cur, 2), 'home_deg': round(home, 2),
             'correction_deg': round(home - cur, 2), 'counts': int(counts[i]), 'window_deg': [round(math.degrees(wlo), 2), round(math.degrees(whi), 2)],
             'margin_to_window_deg': round(min(cur - math.degrees(wlo), math.degrees(whi) - cur), 2)}
        if not rlo - tol <= counts[i] <= rhi + tol:
            problems.append(f'servo {sid} ({name}) reads {int(counts[i])} counts, outside its measured mechanical range '
                            f'{rlo:.0f}..{rhi:.0f}: wrong ID / mapping / calibration - STOP and inspect')
        elif not lo_c <= counts[i] <= hi_c and not recover:
            problems.append(f'servo {sid} ({name}) at {cur:+.1f} deg is OUTSIDE its safe window {r["window_deg"]}: '
                            'mechanical inspection needed (it will not be forced through)')
        if abs(r['correction_deg']) > MAX_CORRECTION_DEG:
            problems.append(f'servo {sid} ({name}) needs {r["correction_deg"]:+.1f} deg (> {MAX_CORRECTION_DEG:.0f}): move it '
                            'closer to the crouch by hand with servo power OFF')
        if not lo_c <= round(sm.rad_to_counts(run.home)[i]) <= hi_c:
            problems.append(f'home of servo {sid} ({name}) is outside its window - configuration error')
        rows.append(r)
    dist = max(abs(r['correction_deg']) for r in rows)
    T = max(2.0, dist / speed_dps)
    print('\nHOMING PLAN (read-only; nothing has moved):')
    print(f'  {"ID":>3s} {"joint":16s} {"current":>8s} {"home":>7s} {"correction":>10s} {"safe window":>16s} {"margin":>7s}')
    for r in rows:
        print(f'  {r["id"]:3d} {r["joint"]:16s} {r["current_deg"]:+8.1f} {r["home_deg"]:+7.1f} {r["correction_deg"]:+10.1f} '
              f'{r["window_deg"][0]:+7.1f}..{r["window_deg"][1]:+6.1f} {r["margin_to_window_deg"]:7.1f}')
    print(f'  largest correction {dist:.1f} deg -> {T:.1f} s at <= {speed_dps:.0f} deg/s; final tolerance {FINAL_TOL_DEG:.1f} deg')
    rplan = None
    if recover:
        from .recovery import plan_recovery, print_plan
        rplan = plan_recovery(run, q0)
        print_plan(rplan, refuse)
        problems = problems + rplan['problems']
        if not rplan['steps'] and not rplan['problems']:
            print('  RECOVERY: every joint is inside its walking window - normal homing only')
    plan = {'rows': rows, 'q0': q0, 'duration_s': T, 'speed_dps': speed_dps, 'largest_correction_deg': dist, 'problems': problems,
            'recovery': rplan}
    run.log['homing'] = {'plan': rows, 'duration_s': T, 'problems': problems, 'passed': False}
    if rplan is not None:
        run.log['recovery'] = {'plan': rplan['rows'], 'order': [s['id'] for s in rplan['steps']], 'problems': rplan['problems'],
                               'limits': rplan['limits_path'], 'steps': [], 'passed': False}
    if problems:
        for p in problems:
            print(('  REFUSED: ' if refuse else '  WOULD REFUSE: ') + p)
        if refuse:
            raise RuntimeError('homing refused before arming: ' + '; '.join(problems))
    return plan


def _imu_check(run, start, timeout_s, max_tilt_deg):
    sens = getattr(run, 'sensors', None)
    lim_age = run.cfg['safety']['imu_max_age_s']
    stats = {'max_tilt_deg': 0.0, 'max_gyro': 0.0, 'max_imu_age_ms': 0.0}

    def check(t, q_meas):
        if time.monotonic() - start > timeout_s:
            raise RuntimeError(f'homing timeout ({timeout_s:.1f} s)')
        if sens is None:
            return
        imu, _ = sens.read()
        if imu is None:
            raise RuntimeError('homing: no IMU sample')
        age = time.monotonic() - imu['stamp']
        g = np.asarray(imu['gravity_robot'])
        tilt = math.degrees(math.acos(float(np.clip(-g[2] / np.linalg.norm(g), -1, 1))))
        gyro = float(np.linalg.norm(imu['gyro_robot']))
        stats['max_tilt_deg'], stats['max_gyro'] = max(stats['max_tilt_deg'], tilt), max(stats['max_gyro'], gyro)
        stats['max_imu_age_ms'] = max(stats['max_imu_age_ms'], 1000 * age)
        if age > 2 * lim_age:                        # 10 Hz homing loop: allow one missed 50 ms window
            raise RuntimeError(f'homing: stale IMU ({1000 * age:.0f} ms)')
        if gyro > MAX_GYRO_RAD_S:
            raise RuntimeError(f'homing: body rotating {gyro:.2f} rad/s (> {MAX_GYRO_RAD_S}) - swinging or falling')
        if tilt > max_tilt_deg:
            raise RuntimeError(f'homing: tilt {tilt:.1f} deg (> {max_tilt_deg})')
    return check, stats


def execute_home(run, plan, max_tilt_deg=None):
    if not run.armed:
        raise RuntimeError('homing needs explicit arming first')
    max_tilt_deg = max_tilt_deg if max_tilt_deg is not None else run.cfg['safety']['max_tilt_deg']
    T, q0, home = plan['duration_s'], np.array(plan['q0'], float), run.home
    allj = list(range(8))
    start = time.monotonic()
    check, stats = _imu_check(run, start, T + SETTLE_S + TIMEOUT_MARGIN_S, max_tilt_deg)
    print(f'HOMING: {T:.1f} s gradual move to the crouch, then {SETTLE_S:.1f} s settle and read-back')
    run.stream(allj, lambda t: q0 + (home - q0) * min(t / T, 1.0), T, check=check, start_q=q0)
    run.stream(allj, lambda t: home, SETTLE_S, check=check)
    q, _ = run.q_now()
    err = np.degrees(q - home)
    final = [{'id': int(sid), 'joint': n, 'final_deg': round(math.degrees(qq), 2), 'error_deg': round(float(e), 2)}
             for sid, n, qq, e in zip(run.sm.ids, run.sm.names, q, err)]
    bad = [f'{f["joint"]} (ID {f["id"]}) {f["error_deg"]:+.1f} deg' for f in final if abs(f['error_deg']) > FINAL_TOL_DEG]
    run.log['homing'].update({'final': final, 'max_error_deg': float(np.abs(err).max()), 'seconds': time.monotonic() - start,
                              'imu': stats, 'passed': not bad})
    print('HOMING read-back: ' + ', '.join(f'ID{f["id"]} {f["error_deg"]:+.1f}' for f in final)
          + f' deg (max {np.abs(err).max():.1f}, tolerance {FINAL_TOL_DEG:.1f})')
    if bad:
        raise RuntimeError('homing did not reach the crouch: ' + ', '.join(bad) + ' - blocked or not following')
    print('HOMING VERIFIED: all 8 joints at the calibrated crouch')
    return q


def hold(run, seconds, max_tilt_deg=None):
    """Hold the crouch for `seconds` with the same monitoring as homing (positions, stall, comms, temperature, IMU)."""
    max_tilt_deg = max_tilt_deg if max_tilt_deg is not None else run.cfg['safety']['max_tilt_deg']
    check, _ = _imu_check(run, time.monotonic(), seconds + TIMEOUT_MARGIN_S, max_tilt_deg)
    run.stream(list(range(8)), lambda t: run.home, seconds, check=check)


def hold_until_enter(run, max_s=90.0, fake=False, monitor=None, use_stdin=None, confirm=None):
    """Hold the crouch (streaming, watchdog fed) until the operator presses Enter after lowering the robot.
    monitor(): optional extra check after every 0.5 s of holding (raises to abort, e.g. IMU continuity).
    use_stdin: default = not fake (simulated hardware continues after 1 s unless a test asks for the keyboard path).
    confirm(): 2026-12-09 dashboard session - replaces the Enter: True once the dashboard's Stand click arrived (it raises
    on End Session / a closed link); the same hold, checks and time limit apply."""
    use_stdin = (not fake) if use_stdin is None else use_stdin
    if confirm is not None:
        use_stdin = False
    allj = list(range(8))
    start = time.monotonic()
    check, _ = _imu_check(run, start, max_s + 5.0, 90.0)       # tilt changes while lowering are expected; rotation / IMU still checked
    if use_stdin and sys.stdin.isatty():       # drop keys typed before this prompt: only an Enter pressed NOW starts the static check
        import termios
        termios.tcflush(sys.stdin, termios.TCIFLUSH)
    print(f'Lower robot onto floor, then ' + ('click Check stance in the dashboard' if confirm is not None else 'press Enter')
          + f' to start the static check. (holding the crouch; max {max_s:.0f} s, then abort; '
          + ('Abort in the dashboard' if confirm is not None else 'Ctrl+C') + ' or the power switch to abort)', flush=True)
    while True:
        run.stream(allj, lambda t: run.home, 0.5, check=check)
        if monitor is not None:
            monitor()
        if confirm is not None:
            if confirm():
                return
            if time.monotonic() - start > max_s:
                raise RuntimeError(f'not confirmed within {max_s:.0f} s while holding the crouch')
            continue
        if not use_stdin:                           # simulated hardware: no keyboard, continue after 1 s
            if time.monotonic() - start > 1.0:
                return
            continue
        if select.select([sys.stdin], [], [], 0)[0]:
            if sys.stdin.readline() == '':          # EOF (stdin closed / Ctrl+D) is NOT an Enter press: abort
                raise RuntimeError('input closed while holding the crouch (no Enter): not confirmed')
            return
        if time.monotonic() - start > max_s:
            raise RuntimeError(f'not confirmed within {max_s:.0f} s while holding the crouch')
