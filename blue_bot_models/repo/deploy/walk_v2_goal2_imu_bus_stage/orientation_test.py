#!/usr/bin/env python3
"""IMU ORIENTATION VERIFICATION TEST (v3 procedure) - BNO055 mounting vs the MuJoCo robot frame.
READ-ONLY: uses the IMU only, never opens the servo serial port, never edits hardware_config.json and never
sets frame_verified.

    python3 orientation_test.py --live      # on the Pi, guided, ~2 minutes, robot handled by hand
    python3 orientation_test.py --live --resume   # continue after a failed step (re-checks the baseline first)
    python3 orientation_test.py --check-still     # live upright/still diagnostic, PASS/FAIL (Ctrl+C to stop)
    python3 orientation_test.py --mock      # synthetic sensor scenarios (no hardware)

Robot frame (from the MuJoCo model): x forward (toes), y toward the robot's OWN LEFT leg = servo IDs 5-8, z up.

Procedure. Every step is checked immediately; a procedural problem (not still, moved too early, too little
tilt) asks you to repeat THAT step only.
  HELD POSES (static; each compared with the upright baseline)
    1 upright      hold the torso vertical and still -> press Enter -> keep still 2 s
    2 forward      tilt FORWARD ~30 deg and hold steady -> press Enter WHILE holding -> keep holding 2 s
    3 left         back to upright, then tilt toward the IDs 5-8 leg ~30 deg, hold -> Enter while holding -> 2 s
  MOVEMENTS (gyro sign checks). Each starts with a LIVE upright/still check (tilt vs the step-1 baseline and
  gyro, printed with thresholds); GO appears only after it passes for 0.5 s, and that window is the start pose.
    4 move_forward press Enter, hold upright until GO, then tilt forward ~30 deg and hold until DONE
    5 move_left    same, tilting toward the IDs 5-8 leg
    6 turn_left    same, rotating counter-clockwise (seen from above) ~45-90 deg
Evaluation: z = upright, x = forward pose (made orthogonal), y = z x x (right-handed by construction). The
left pose must then lie along +y. Gyro during the movements must be +y (forward), -x (left), +z (turn), and
match the measured tilt / yaw change. Writes logs/orientation_test_<time>.json.
"""
import argparse
import json
import math
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import numpy as np  # noqa: E402

from bluebot_deploy.sensors import EXPECTED_SIGNS, ImuFilter, imu_frame  # noqa: E402

HOLD_S, MOVE_S, MIN_TILT, MAX_RETRY = 2.0, 4.0, 15.0, 3
STEPS = [
    ('upright', 'hold', 'UPRIGHT: hold the torso vertical and STILL (spirit level on the torso top if possible).'),
    ('forward', 'hold', 'FORWARD POSE: tilt the robot FORWARD (toes side down) ~30 deg and HOLD it steady.'),
    ('left', 'hold', "LEFT POSE: return to upright, then tilt toward the robot's OWN LEFT leg (servo IDs 5-8) ~30 deg "
                     "and HOLD steady. (Not your left if you face the robot.)"),
    ('move_forward', 'move', 'FORWARD MOVEMENT: hold upright and still. After GO, tilt FORWARD ~30 deg and hold until DONE.'),
    ('move_left', 'move', 'LEFT MOVEMENT: hold upright and still. After GO, tilt toward the IDs 5-8 leg ~30 deg and hold until DONE.'),
    ('turn_left', 'move', 'TURN: hold upright and still. After GO, rotate COUNTER-CLOCKWISE (seen from above) ~45-90 deg, hold until DONE.'),
]


def unit(v):
    n = np.linalg.norm(v)
    return v / n if n > 1e-9 else v * np.nan


def ang(a, b):
    return math.degrees(math.acos(float(np.clip(unit(a) @ unit(b), -1, 1))))


# Acceptance thresholds (unchanged from v2; reported with every failure)
START_WINDOW_S = 0.4          # samples that define a movement's starting pose
START_MAX_TILT_DEG = 6.0      # "upright": start pose within this of the recorded upright baseline
START_MAX_GYRO_DPS = 15.0     # "still": |mean gyro| over the start window below this
GATE_PASS_S, GATE_TIMEOUT_S = 0.5, 30.0
PROGRESS = HERE / 'logs' / 'orientation_progress.json'


class Recorder:
    """Turns raw readings into samples. Gravity goes through ImuFilter (spikes rejected); the gyro is validated
    on its own so rotation is integrated even while a gravity sample is rejected."""

    def __init__(self, hw, read_raw):
        self.filter, self.read_raw = ImuFilter(hw), read_raw

    def read_one(self):
        raw = self.read_raw()
        if raw is None:
            self.filter.rejects['read_error'] = self.filter.rejects.get('read_error', 0) + 1
            return None
        t, g, w, heading = raw
        s, _ = self.filter.accept(g, w, heading, t)
        return {'t': t, 'down': None if s is None else s['down_sensor'], 'yaw': None if s is None else s['yaw'],
                'gyro': self.filter.gyro_ok(w)}

    def record(self, seconds, clock):
        out, t_end = [], clock() + seconds
        while clock() < t_end:
            s = self.read_one()
            if s is not None:
                out.append(s)
        return out


def held(samples):
    d = np.array([s['down'] for s in samples if s['down'] is not None])
    w = np.array([s['gyro'] for s in samples if s['gyro'] is not None])
    if len(d) < 30:
        return None, f'only {len(d)} valid gravity samples'
    mean = unit(d.mean(0))
    spread = max(ang(x, mean) for x in d)
    rate = float(np.degrees(np.sqrt((w ** 2).sum(1).mean()))) if len(w) else 0.0
    if spread > 4.0 or rate > 10.0:
        return None, f'not still (gravity spread {spread:.1f} deg [limit 4.0], gyro rms {rate:.0f} deg/s [limit 10]): hold steadier'
    return {'down': mean, 'spread_deg': spread, 'gyro_rms_dps': rate, 'n': len(d)}, 'ok'


def start_check(samples, baseline_down, R_cfg=None):
    """Upright-and-still verdict for a short window, with every number and threshold. Separate reasons."""
    d = [s['down'] for s in samples if s['down'] is not None]
    w = [s['gyro'] for s in samples if s['gyro'] is not None]
    diag = {'gravity_samples': len(d), 'gyro_samples': len(w), 'limit_tilt_deg': START_MAX_TILT_DEG,
            'limit_gyro_dps': START_MAX_GYRO_DPS}
    if len(d) < 5:
        diag.update({'upright': False, 'still': False, 'reasons': [f'TOO FEW SAMPLES ({len(d)} valid gravity)']})
        return diag
    start = unit(np.mean(d, 0))
    diag['start_down_sensor'] = np.round(start, 4).tolist()
    if R_cfg is not None:
        diag['start_gravity_config_frame'] = np.round(R_cfg @ start, 3).tolist()
    diag['tilt_vs_baseline_deg'] = ang(start, baseline_down)
    diag['gravity_spread_deg'] = max(ang(x, start) for x in d)
    diag['gyro_mean_dps'] = float(np.degrees(np.linalg.norm(np.mean(w, 0)))) if w else 0.0
    diag['gyro_max_dps'] = float(np.degrees(max(np.linalg.norm(x) for x in w))) if w else 0.0
    diag['upright'] = diag['tilt_vs_baseline_deg'] <= START_MAX_TILT_DEG
    diag['still'] = diag['gyro_mean_dps'] <= START_MAX_GYRO_DPS
    diag['reasons'] = ([] if diag['upright'] else [f'NOT UPRIGHT: {diag["tilt_vs_baseline_deg"]:.1f} deg from the upright '
                                                   f'baseline (limit {START_MAX_TILT_DEG:.1f})'])
    diag['reasons'] += ([] if diag['still'] else [f'NOT STILL: mean gyro {diag["gyro_mean_dps"]:.1f} deg/s '
                                                  f'(limit {START_MAX_GYRO_DPS:.0f})'])
    return diag


def status_line(diag):
    if diag.get('tilt_vs_baseline_deg') is None:
        return ' / '.join(diag['reasons'])
    return (f'tilt vs baseline {diag["tilt_vs_baseline_deg"]:4.1f} deg (<= {START_MAX_TILT_DEG:.0f}) '
            f'{"ok" if diag["upright"] else "NOT UPRIGHT"} | gyro {diag["gyro_mean_dps"]:4.1f} deg/s '
            f'(<= {START_MAX_GYRO_DPS:.0f}) {"ok" if diag["still"] else "NOT STILL"} | spread {diag["gravity_spread_deg"]:.1f} deg'
            f' -> {"PASS" if diag["upright"] and diag["still"] else "FAIL"}')


def gate(read_one, clock, baseline, say, R_cfg=None, timeout=GATE_TIMEOUT_S):
    """Live upright-and-still check before a movement: continuous sampling, sliding START_WINDOW_S window, must
    PASS continuously for GATE_PASS_S. Returns (window samples that passed = the movement's start reference,
    last diag) or (None, last diag) on timeout."""
    win, t0, ok_since, last_print, diag = [], clock(), None, -1.0, None
    while clock() - t0 < timeout:
        s = read_one()
        if s is None:
            continue
        win.append(s)
        win = [x for x in win if x['t'] >= s['t'] - START_WINDOW_S]
        if s['t'] - win[0]['t'] < 0.8 * START_WINDOW_S:
            continue
        diag = start_check(win, baseline, R_cfg)
        good = diag['upright'] and diag['still']
        ok_since = (ok_since or s['t']) if good else None
        if s['t'] - last_print >= 0.25:
            say('    check: ' + status_line(diag))
            last_print = s['t']
        if ok_since is not None and s['t'] - ok_since >= GATE_PASS_S:
            return list(win), diag
    return None, diag


def movement(samples, baseline_down, R_cfg=None):
    """-> (result or None, reason, start diag). The start window is the gate window that already passed."""
    t0, t1 = samples[0]['t'], samples[-1]['t']
    diag = start_check([s for s in samples if s['t'] <= t0 + START_WINDOW_S], baseline_down, R_cfg)
    if not (diag['upright'] and diag['still']):
        return None, '; '.join(diag['reasons']), diag
    d1 = [s['down'] for s in samples if s['t'] >= t1 - 0.6 and s['down'] is not None]
    if len(d1) < 5:
        return None, f'too few valid samples at the end of the window ({len(d1)})', diag
    start, end = unit(np.array(diag['start_down_sensor'])), unit(np.mean(d1, 0))
    g = [(s['t'], s['gyro']) for s in samples if s['gyro'] is not None]
    ts = np.array([x[0] for x in g])
    ws = np.array([x[1] for x in g])
    gint = (0.5 * (ws[1:] + ws[:-1]) * np.diff(ts)[:, None]).sum(0)        # trapezoid over valid gyro samples
    yaws = [(s['t'], s['yaw']) for s in samples if s['yaw'] is not None]
    yt, yv = np.array([y[0] for y in yaws]), np.unwrap(np.array([y[1] for y in yaws]))
    dyaw = float(yv[yt >= t1 - 0.6].mean() - yv[yt <= t0 + START_WINDOW_S].mean()) if len(yv) > 10 else float('nan')
    return {'start': start, 'end': end, 'tilt_deg': ang(start, end), 'gyro_int': gint, 'yaw_change': dyaw,
            'gyro_samples': len(g), 'gravity_samples': sum(s['down'] is not None for s in samples), 'start_diag': diag}, 'ok', diag


def to_json(o):
    if isinstance(o, dict):
        return {k: to_json(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [to_json(v) for v in o]
    return o.tolist() if hasattr(o, 'tolist') else o


def from_json(res):
    for r in res.values():
        for k in ('down', 'start', 'end', 'gyro_int'):
            if k in r:
                r[k] = np.array(r[k], float)
    return res


def run_steps(source, say=print, done=None, R_cfg=None, progress=None, attempts_log=None):
    """source(key, kind, attempt, text, baseline) -> samples (None = gate timed out). Completed steps in `done`
    are skipped. Progress is saved after every successful step."""
    res = dict(done or {})
    attempts_log = attempts_log if attempts_log is not None else []
    for key, kind, text in STEPS:
        if key in res:
            continue
        for attempt in range(1, MAX_RETRY + 1):
            baseline = res['upright']['down'] if 'upright' in res else None
            samples = source(key, kind, attempt, text, baseline)
            diag = None
            if isinstance(samples, dict):                       # the live upright/still check timed out
                diag = samples['gate_failed']
                r, why = None, (f'upright/still check did not pass within {GATE_TIMEOUT_S:.0f} s: '
                                + ('; '.join(diag['reasons']) if diag else 'no valid IMU samples'))
            elif kind == 'hold':
                r, why = held(samples)
                if r is not None and key != 'upright':
                    r['tilt_deg'] = ang(r['down'], baseline)
                    if r['tilt_deg'] < MIN_TILT:
                        r, why = None, f'only {r["tilt_deg"]:.0f} deg from upright (need >= {MIN_TILT:.0f}): tilt to ~30 deg'
            else:
                r, why, diag = movement(samples, baseline, R_cfg)
                if r is not None and key != 'turn_left' and r['tilt_deg'] < MIN_TILT:
                    r, why = None, f'only {r["tilt_deg"]:.0f} deg of tilt inside the window (need >= {MIN_TILT:.0f}): tilt further after GO'
                if r is not None and key == 'turn_left' and abs(np.degrees(np.linalg.norm(r['gyro_int']))) < 30:
                    r, why = None, 'rotated less than 30 deg inside the window'
            attempts_log.append({'step': key, 'attempt': attempt, 'ok': r is not None, 'reason': why, 'start_diag': diag})
            if r is not None:
                say(f'    ok ({key})')
                res[key] = r
                if progress is not None:
                    progress.parent.mkdir(exist_ok=True)
                    progress.write_text(json.dumps({'saved_unix': time.time(), 'config_sensor_to_robot': to_json(R_cfg),
                                                    'results': to_json(res)}, indent=1) + '\n')
                break
            say(f'    REPEAT {key} (attempt {attempt}/{MAX_RETRY}): {why}')
        else:
            say(f'step {key} failed {MAX_RETRY} times. Completed steps are saved in {progress}; fix the cause '
                f'(try --check-still) and continue with --resume.' if progress else f'step {key} failed {MAX_RETRY} times')
            return res, False
    return res, True


def samples_mean(samples):
    d = [s['down'] for s in samples if s['down'] is not None]
    return unit(np.mean(d, 0)) if d else np.array([0, 0, 1.0])


def evaluate(res, R_cfg):
    up = -res['upright']['down']
    z = unit(up)
    dx = res['forward']['down'] - res['upright']['down']
    x = unit(dx - (dx @ z) * z)
    y = np.cross(z, x)
    R = np.array([x, y, z])
    checks, msgs = {}, []
    dl = unit(res['left']['down'] - res['upright']['down'])
    a_y, a_x = float(dl @ y), float(dl @ x)
    checks['left_pose_along_plus_y'] = a_y >= 0.8
    if a_y <= -0.8:
        msgs.append("LEFT pose moved gravity toward robot -y. With the measured up and forward axes a right-handed BNO055 "
                    "gives +y for a tilt toward the IDs 5-8 leg, so the tilt was toward the robot's RIGHT (IDs 1-4). "
                    "Repeat; do NOT flip a single axis in hardware_config.json.")
    elif a_y < 0.8:
        msgs.append(f'LEFT pose not purely sideways (along y {a_y:+.2f}, along x {a_x:+.2f}): tilt straight sideways')
    gf = R @ res['move_forward']['gyro_int']
    gl = R @ res['move_left']['gyro_int']
    gt = R @ res['turn_left']['gyro_int']
    dom = lambda v, i, sgn: bool(sgn * v[i] > 0 and abs(v[i]) >= 0.7 * np.linalg.norm(v))
    checks['gyro_forward_movement_plus_y'] = dom(gf, 1, +1)
    checks['gyro_left_movement_minus_x'] = dom(gl, 0, -1)
    checks['gyro_turn_left_plus_z'] = dom(gt, 2, +1)
    for k, step, g in (('forward_gyro_angle_matches_tilt', 'move_forward', gf), ('left_gyro_angle_matches_tilt', 'move_left', gl)):
        ratio = math.degrees(np.linalg.norm(g)) / max(res[step]['tilt_deg'], 1e-6)
        checks[k] = 0.6 <= ratio <= 1.5
        if not checks[k]:
            msgs.append(f'{step}: gyro {math.degrees(np.linalg.norm(g)):.0f} deg vs gravity tilt {res[step]["tilt_deg"]:.0f} deg '
                        '(gyro scale/units or a gravity glitch)')
    dyaw = res['turn_left']['yaw_change']
    checks['yaw_increases_turning_left'] = bool(np.isfinite(dyaw) and dyaw > math.radians(20))
    checks['yaw_change_matches_gyro_z'] = bool(np.isfinite(dyaw) and 0.6 <= dyaw / max(gt[2], 1e-6) <= 1.5)
    # the movement windows' end poses must agree with the held poses (same motion, two recordings)
    mv = lambda st: unit(res[st]['end'] - res[st]['start'])
    checks['movement_forward_direction_matches_pose'] = float(mv('move_forward') @ unit(dx)) >= 0.8
    checks['movement_left_direction_matches_pose'] = float(mv('move_left') @ dl) >= 0.8
    for k, m in (('gyro_forward_movement_plus_y', 'gyro during the FORWARD movement is not dominated by +y'),
                 ('gyro_left_movement_minus_x', 'gyro during the LEFT movement is not dominated by -x'),
                 ('gyro_turn_left_plus_z', 'gyro during the TURN is not dominated by +z'),
                 ('yaw_increases_turning_left', 'yaw did not increase turning left (check imu.yaw_sign)'),
                 ('yaw_change_matches_gyro_z', 'yaw change and gyro z rotation disagree'),
                 ('movement_forward_direction_matches_pose', 'forward MOVEMENT went a different way than the forward POSE'),
                 ('movement_left_direction_matches_pose', 'left MOVEMENT went a different way than the left POSE')):
        if not checks[k]:
            msgs.append(m)
    checks['fitted_frame_is_proper_rotation'] = bool(abs(np.linalg.det(R) - 1) < 1e-6)
    diff = math.degrees(math.acos(float(np.clip((np.trace(R @ R_cfg.T) - 1) / 2, -1, 1))))
    up_cfg = R_cfg @ res['upright']['down']
    return all(checks.values()), {
        'passed': all(checks.values()), 'checks': checks, 'messages': msgs,
        'fitted_sensor_to_robot': np.round(R, 4).tolist(), 'config_sensor_to_robot': np.asarray(R_cfg).tolist(),
        'fitted_vs_config_deg': diff,
        'upright_gravity_with_config_frame': np.round(up_cfg, 3).tolist(),
        'upright_offset_from_vertical_deg': math.degrees(math.acos(float(np.clip(-up_cfg[2], -1, 1)))),
        'held_tilts_deg': {k: res[k]['tilt_deg'] for k in ('forward', 'left')},
        'left_pose_alignment': {'along_y': a_y, 'along_x': a_x},
        'movement_tilts_deg': {k: res[k]['tilt_deg'] for k in ('move_forward', 'move_left')},
        'gyro_integrals_robot_deg': {'move_forward': np.round(np.degrees(gf), 1).tolist(),
                                     'move_left': np.round(np.degrees(gl), 1).tolist(),
                                     'turn_left': np.round(np.degrees(gt), 1).tolist()},
        'yaw_change_deg': math.degrees(dyaw) if np.isfinite(dyaw) else None,
        'held_pose_gravity_with_config': {k: np.round(R_cfg @ res[k]['down'], 3).tolist() for k in ('upright', 'forward', 'left')}}


# ------------------------------------------------------------------------------------------- live (Pi)
def live_rec(hw):
    from bluebot_deploy.hardware_pi import IMUReader
    imu = IMUReader(int(hw['imu']['i2c_address'], 16))
    state = {'cal': None}

    def read_raw():
        try:
            g, w, e, state['cal'] = imu.read()
        except (OSError, RuntimeError, ValueError, TypeError):
            return None
        time.sleep(0.005)
        return time.monotonic(), g, w, (e[0] if e is not None and len(e) == 3 else None)

    rec = Recorder(hw, read_raw)
    for _ in range(50):                                   # warm-up: the first BNO055 read often fails
        read_raw()
    return rec, state


def live_source(hw, R_cfg):
    rec, state = live_rec(hw)

    def source(key, kind, attempt, text, baseline):
        print(f'\n[{key}] {text}')
        if kind == 'hold':
            input('    Press Enter WHILE holding the pose... ')
            print(f'    recording {HOLD_S:.0f} s - keep holding')
            s = rec.record(HOLD_S, time.monotonic)
        else:
            input('    Hold the robot upright and still, then press Enter to start the upright/still check... ')
            pre, diag = gate(rec.read_one, time.monotonic, baseline, print, R_cfg)
            if pre is None:
                print('    check FAILED: ' + status_line(diag) if diag else '    check FAILED: no valid samples')
                return {'gate_failed': diag}
            print('    GO - move now, then hold until DONE', flush=True)
            s = pre + rec.record(MOVE_S - START_WINDOW_S, time.monotonic)
            print('    DONE')
        print(f'    BNO055 calibration (sys, gyro, accel, mag): {state["cal"]}; rejections so far {rec.filter.rejects}')
        return s

    return source, rec, state


def check_still(hw, R_cfg, baseline_file=None):
    """Standalone live upright-and-still diagnostic (IMU only). Baseline: the saved upright pose of a progress
    file, else true vertical in the configured frame."""
    if baseline_file:
        base = np.array(json.loads(Path(baseline_file).read_text())['results']['upright']['down'], float)
        src = f'saved upright baseline ({baseline_file})'
    else:
        base = R_cfg.T @ np.array([0, 0, -1.0])
        src = 'vertical in the configured frame'
    rec, state = live_rec(hw)
    print(f'UPRIGHT/STILL CHECK vs {src}. Thresholds: tilt <= {START_MAX_TILT_DEG} deg, mean gyro <= '
          f'{START_MAX_GYRO_DPS} deg/s over {START_WINDOW_S} s. Ctrl+C to stop.')
    win = []
    try:
        while True:
            s = rec.read_one()
            if s is None:
                continue
            win = [x for x in win + [s] if x['t'] >= s['t'] - START_WINDOW_S]
            if len(win) > 3 and win[-1]['t'] - win[0]['t'] >= 0.8 * START_WINDOW_S and int(s['t'] * 4) != int(win[-2]['t'] * 4):
                d = start_check(win, base, R_cfg)
                g = d.get('start_gravity_config_frame')
                print(f'gravity {g} | {status_line(d)} | calib {state["cal"]} | rejects {rec.filter.rejects}', flush=True)
    except KeyboardInterrupt:
        pass


# ------------------------------------------------------------------------------------------- mock
def rot(axis, a):
    axis = unit(np.asarray(axis, float))
    K = np.array([[0, -axis[2], axis[1]], [axis[2], 0, -axis[0]], [-axis[1], axis[0], 0]])
    return np.eye(3) + math.sin(a) * K + (1 - math.cos(a)) * K @ K


def mock_source(R_true, scenario, seed=0, counter=None):
    """Synthetic BNO055 (gravity reported UP, rad/s, clockwise compass) with sensor->robot R_true, a SHARED filter
    across steps (as on the Pi), 5 s idle gaps between steps, gravity spikes and heading glitches, and operator
    behaviour per scenario. Runs the same gate / recording code as the live test."""
    rng = np.random.default_rng(seed)
    hw = {'imu': {'sensor_to_robot': np.eye(3).tolist(), 'gyro_units': 'rad/s', 'heading_units': 'deg', 'yaw_sign': -1}}
    T = {'forward': ([0, 1, 0], 30), 'left': ([1, 0, 0], -30), 'move_forward': ([0, 1, 0], 30),
         'move_left': ([1, 0, 0], -30), 'turn_left': ([0, 0, 1], 60)}
    if scenario == 'right_instead_of_left':
        T['left'], T['move_left'] = ([1, 0, 0], 30), ([1, 0, 0], 30)
    st = {'t': 1000.0, 'pose': (np.array([0, 0, 1.0]), 0.0), 'motion': None, 'go': None}
    counter = counter if counter is not None else {}

    def pose_at(t):
        """robot orientation (axis, angle) and body rate at time t from the current scripted motion."""
        m = st['motion']
        if m is None:
            return rot(*st['pose']), np.zeros(3), 0.0
        axis, a_tot, t_start, dur = m
        u = min(max((t - t_start) / dur, 0), 1)
        s, ds = u * u * (3 - 2 * u), (6 * u * (1 - u)) / dur
        return rot(axis, a_tot * s), np.asarray(axis, float) * a_tot * ds, (a_tot * s if list(axis) == [0, 0, 1] else 0.0)

    def read_raw():
        st['t'] += 0.012
        if st['go'] is not None and st['motion'] is None and st['t'] >= st['go'] + 0.3:
            axis, a = st['pending']
            st['motion'] = (axis, math.radians(a), st['t'], 0.8)
        Rwr, w_r, yaw = pose_at(st['t'])
        if st.get('wobble') and st['t'] < st['wobble']:            # operator not yet steady / tilted
            Rwr = rot([1, 0, 0], math.radians(9)) @ Rwr
        g = R_true.T @ (Rwr.T @ np.array([0, 0, 1.0])) * 9.81 + rng.normal(0, 0.03, 3)
        w = R_true.T @ w_r + rng.normal(0, 0.004, 3)
        heading = (-math.degrees(yaw)) % 360
        if rng.uniform() < 0.03:
            g = rng.normal(0, 30, 3)
        if rng.uniform() < 0.02:
            heading = 5759.9
        return st['t'], g, w, heading

    rec = Recorder(hw, read_raw)
    clock = lambda: st['t']

    def say(msg):
        if msg.strip().startswith('GO'):
            st['go'] = st['t']

    def source(key, kind, attempt, text, baseline):
        counter[key] = counter.get(key, 0) + 1
        st['t'] += 5.0                                           # operator handling time: no samples
        st['motion'], st['go'], st['wobble'] = None, None, None
        if key == 'upright':
            st['pose'] = ([0, 0, 1], 0.0)
            return rec.record(HOLD_S, clock)
        axis, a = T[key]
        if kind == 'hold':
            small = scenario == 'small_tilt_first' and key == 'forward' and attempt == 1
            st['pose'] = (axis, math.radians(5.0 if small else a))
            return rec.record(HOLD_S, clock)
        st['pose'] = ([0, 0, 1], 0.0)
        never = scenario == 'never_upright' and key == 'move_forward'
        if scenario == 'tilted_at_first' and key == 'move_forward':
            st['wobble'] = st['t'] + 2.0                          # 9 deg off for 2 s, then corrected
        if never:
            st['wobble'] = st['t'] + 1e9
        st['pending'] = (axis, a)
        pre, diag = gate(rec.read_one, clock, baseline, lambda m: None)
        if pre is None:
            return {'gate_failed': diag}
        say('GO')
        return pre + rec.record(MOVE_S - START_WINDOW_S, clock)

    return source


def run_mock():
    tilted = rot([0, 1, 0], math.radians(8)) @ rot([0, 0, 1], math.radians(90))
    cases = [('A identity mounting, correct procedure (spikes, heading glitches, shared filter, gaps)', np.eye(3), 'ok', True),
             ('B sensor rotated 90 deg about z and tilted 8 deg', tilted, 'ok', True),
             ('C operator tilts toward the robot RIGHT for "left"', np.eye(3), 'right_instead_of_left', False),
             ('D robot 9 deg off upright when the check starts, then corrected (gate waits)', np.eye(3), 'tilted_at_first', True),
             ('E first forward pose only 5 deg (retry recovers)', np.eye(3), 'small_tilt_first', True)]
    ok_all = True
    for name, R_true, scen, expect in cases:
        log = []
        res, completed = run_steps(mock_source(R_true, scen), say=log.append, R_cfg=np.eye(3))
        passed, rep = evaluate(res, np.eye(3)) if completed else (False, {'messages': ['incomplete']})
        err = math.degrees(math.acos(float(np.clip((np.trace(np.array(rep['fitted_sensor_to_robot']) @ R_true.T) - 1) / 2, -1, 1)))) if completed else 99
        good = passed == expect and (not expect or err < 2.0)
        ok_all &= good
        print(f'[{"OK" if good else "UNEXPECTED"}] {name}: {"PASS" if passed else "FAIL"} (expected {"PASS" if expect else "FAIL"})'
              + (f', frame error {err:.2f} deg' if expect else ''))
        for m in [m for m in log if 'REPEAT' in m] + rep['messages']:
            print('      ->', m.strip())
    # resume: move_forward can never start upright -> stop after the held poses; resume repeats none of them
    import tempfile
    prog = Path(tempfile.mkdtemp()) / 'progress.json'
    log, attempts = [], []
    res1, c1 = run_steps(mock_source(np.eye(3), 'never_upright'), say=log.append, R_cfg=np.eye(3), progress=prog,
                         attempts_log=attempts)
    reasons = {a['reason'] for a in attempts if not a['ok']}
    saved = json.loads(prog.read_text())
    done = from_json(saved['results'])
    calls = {}
    res2, c2 = run_steps(mock_source(np.eye(3), 'ok', counter=calls), say=log.append, done=done, R_cfg=np.eye(3))
    passed2, _ = evaluate(res2, np.eye(3)) if c2 else (False, None)
    good = (not c1 and set(done) == {'upright', 'forward', 'left'} and c2 and passed2
            and not any(k in calls for k in ('upright', 'forward', 'left')))
    ok_all &= good
    print(f'[{"OK" if good else "UNEXPECTED"}] G move_forward never upright -> stops with held poses saved; resume skips them '
          f'and PASSES (failure reason reported: {sorted(reasons)})')
    try:
        imu_frame({'imu': {'sensor_to_robot': [[1, 0, 0], [0, -1, 0], [0, 0, 1]]}})
        print('[UNEXPECTED] a Y-only flip was accepted')
        ok_all = False
    except ValueError:
        print('[OK] F Y-only flip (left-handed) rejected')
    print('MOCK ORIENTATION TESTS:', 'ALL AS EXPECTED' if ok_all else 'PROBLEM')
    return ok_all


def resume_baseline_ok(source, saved_res):
    """Before resuming, re-record the upright pose and require it to match the saved baseline (same thresholds)."""
    s = source('upright', 'hold', 1, 'UPRIGHT (baseline re-check before resuming): hold the torso vertical and STILL.', None)
    r, why = held(s)
    if r is None:
        return False, f'baseline re-check not still: {why}'
    d = ang(r['down'], saved_res['upright']['down'])
    return d <= START_MAX_TILT_DEG, f'baseline re-check: {d:.1f} deg from the saved upright baseline (limit {START_MAX_TILT_DEG})'


def main():
    ap = argparse.ArgumentParser()
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument('--live', action='store_true')
    g.add_argument('--mock', action='store_true')
    g.add_argument('--check-still', action='store_true', help='live upright/still diagnostic with PASS/FAIL (IMU only)')
    ap.add_argument('--resume', action='store_true', help=f'continue from {PROGRESS} (re-checks the upright baseline first)')
    ap.add_argument('--baseline', help='for --check-still: a progress file whose upright pose is the baseline')
    args = ap.parse_args()
    if args.mock:
        sys.exit(0 if run_mock() else 1)
    hw = json.loads((HERE / 'hardware_config.json').read_text())
    R_cfg = imu_frame(hw)
    if args.check_still:
        return check_still(hw, R_cfg, args.baseline)
    print('IMU ORIENTATION VERIFICATION TEST v3 (IMU only; the servo bus is not opened; nothing is written to config)')
    for k, v in EXPECTED_SIGNS.items():
        print(f'  expected {k:15s} {v}')
    print('Tip: let the robot sit still for ~5 s first so the BNO055 gyro calibration (2nd number) rises above 0.')
    source, rec, state = live_source(hw, R_cfg)
    done = None
    if args.resume:
        saved = json.loads(PROGRESS.read_text())
        if time.time() - saved['saved_unix'] > 2 * 3600:
            raise SystemExit('progress file is older than 2 h: run the full test')
        if not np.allclose(np.array(saved['config_sensor_to_robot']), R_cfg):
            raise SystemExit('hardware_config.json sensor_to_robot changed since the progress was saved: run the full test')
        done = from_json(saved['results'])
        ok, msg = resume_baseline_ok(source, done)
        print('    ' + msg)
        if not ok:
            raise SystemExit('baseline changed: run the full test without --resume')
        print(f'    resuming; already done: {list(done)}')
    attempts = []
    res, completed = run_steps(source, done=done, R_cfg=R_cfg, progress=PROGRESS, attempts_log=attempts)
    out = HERE / 'logs'
    out.mkdir(exist_ok=True)
    path = out / f'orientation_test_{time.strftime("%Y%m%d_%H%M%S")}.json'
    if not completed:
        path.write_text(json.dumps(to_json({'completed': False, 'steps_done': list(res), 'attempts': attempts,
                                            'rejects': rec.filter.rejects, 'calibration_status': state['cal']}), indent=2) + '\n')
        print(f'INCOMPLETE - attempt details (start gravity, tilt vs baseline, gyro, thresholds) saved in {path}')
        return
    passed, rep = evaluate(res, R_cfg)
    rep.update({'rejects': rec.filter.rejects, 'calibration_status': state['cal'], 'attempts': attempts,
                'procedure': 'v3 held poses + gated GO movements'})
    path.write_text(json.dumps(to_json(rep), indent=2, default=str) + '\n')
    print(f'\nRESULT: {"PASS" if passed else "FAIL"}')
    for k, v in rep['checks'].items():
        print(f'  [{"ok" if v else "XX"}] {k}')
    for m in rep['messages']:
        print('  ->', m)
    print(f'  held tilts: {rep["held_tilts_deg"]}; gyro (robot frame, deg): {rep["gyro_integrals_robot_deg"]}')
    print(f'  upright offset {rep["upright_offset_from_vertical_deg"]:.1f} deg; fitted frame {rep["fitted_vs_config_deg"]:.1f} deg '
          f'from config: {rep["fitted_sensor_to_robot"]}')
    print(f'  saved {path}  (frame_verified stays false: set it by hand only after two consecutive PASS runs)')


if __name__ == '__main__':
    main()
