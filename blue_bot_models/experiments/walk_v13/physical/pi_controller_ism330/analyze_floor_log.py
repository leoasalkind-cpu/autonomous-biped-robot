#!/usr/bin/env python3
"""READ-ONLY analysis of a floor (or suspended) PPO trial log. Touches no hardware.

    python3 analyze_floor_log.py                    # latest logs/ppo_floor_*.json
    python3 analyze_floor_log.py logs/ppo_floor_20261120_153000.json

What the log CAN show (servo positions + timestamps, commands, IMU if logged): whether the PPO stage ran and for how
long, the commanded vs measured joint motion, the per-leg foot path relative to the hip (forward kinematics of the
measured hip pitch + knee), stride and lift amplitudes, delays, left/right symmetry, tilt / torso pitch.
What it CANNOT show: distance travelled over the floor, foot slip, whether the support carried weight or pulled -
those need video (side view, tape measure on the floor) or external tracking. No distance is estimated here.
"""
import json
import math
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import numpy as np  # noqa: E402

from bluebot_deploy.reference import leg_fk  # noqa: E402

LEGS = {'physical LEFT (IDs 5-8)': (1, 2), 'physical RIGHT (IDs 1-4)': (5, 6)}
SKIP_S = 1.0          # the reference ramps in over the first second


def feet(q):
    """(n, 8) joint angles -> {leg: (fwd, down) arrays [mm]}, ankle axis relative to the hip-pitch axis."""
    out = {}
    for leg, (ih, ik) in LEGS.items():
        fd = np.array([leg_fk(h, k) for h, k in zip(q[:, ih], q[:, ik])]) * 1000
        out[leg] = (fd[:, 0], fd[:, 1])
    return out


def rng(x):
    return float(np.percentile(x, 95) - np.percentile(x, 5)) if len(x) else float('nan')


def analyze(log, period_s, names, verbose=True):
    say = print if verbose else (lambda *a, **k: None)
    T = log.get('ticks', [])
    args = log.get('args', {})
    ev = log.get('events', [])
    res = {'mode': log.get('mode'), 'command_mps': args.get('command'), 'ticks': len(T), 'ppo_seconds': len(T) * 0.02,
           'stops': [e.get('reason') for e in ev if e.get('event') == 'STOPPED'],
           'completed': any(e.get('reason') == 'test complete' for e in ev), 'static_check': log.get('static_check')}
    say(f"1. stage: mode {res['mode']}, command {res['command_mps']} m/s, PPO ticks {res['ticks']} "
        f"({res['ppo_seconds']:.2f} s), completed {res['completed']}, stops {res['stops'] or 'none'}")
    if res['static_check']:
        say(f"   static check: {res['static_check']}")
    if len(T) < 100:
        say('   too few PPO ticks for a gait analysis')
        return res
    t = np.array([x['t'] for x in T])
    keep = t >= SKIP_S
    qc = np.array([x['q_cmd'] for x in T])[keep]
    qm = np.array([x['q_meas'] for x in T])[keep]
    # 2. joints
    amp_c, amp_m = np.array([rng(qc[:, i]) for i in range(8)]), np.array([rng(qm[:, i]) for i in range(8)])
    say('2. joint motion after the 1 s ramp (p5-p95 range, deg): commanded -> measured (ratio)')
    for i, n in enumerate(names):
        say(f'   {n:16s} {math.degrees(amp_c[i]):5.1f} -> {math.degrees(amp_m[i]):5.1f} ({amp_m[i] / max(amp_c[i], 1e-6):.2f})')
    res['joint_amp_ratio'] = {n: float(amp_m[i] / max(amp_c[i], 1e-6)) for i, n in enumerate(names)}
    err = np.degrees(np.abs(qm - qc))
    res['track_err_deg_mean'] = float(err.mean())
    say(f'   |commanded - measured| mean {err.mean():.1f} deg (includes the ~75-105 ms response delay)')
    # 3/4. feet relative to the hip
    fc, fm = feet(qc), feet(qm)
    res['feet'] = {}
    say('3/4. foot path relative to the hip (measured hip pitch + knee, forward kinematics, mm):')
    for leg in LEGS:
        r = {'fwd_cmd_mm': rng(fc[leg][0]), 'fwd_meas_mm': rng(fm[leg][0]), 'lift_cmd_mm': rng(fc[leg][1]),
             'lift_meas_mm': rng(fm[leg][1]), 'fwd_mean_mm': float(np.mean(fm[leg][0]))}
        res['feet'][leg] = r
        say(f"   {leg:26s} fore-aft swing {r['fwd_cmd_mm']:5.1f} -> {r['fwd_meas_mm']:5.1f} mm; lift {r['lift_cmd_mm']:5.1f} -> "
            f"{r['lift_meas_mm']:5.1f} mm; mean foot position {r['fwd_mean_mm']:+.1f} mm (+ = ahead of the hip)")
    lft, rgt = list(res['feet'].values())
    res['symmetry_fwd'] = lft['fwd_meas_mm'] / max(rgt['fwd_meas_mm'], 1e-6)
    say(f"   left/right fore-aft symmetry {res['symmetry_fwd']:.2f} (1.0 = symmetric)")
    # weight shift: hip-roll sway
    sway = [math.degrees(rng(qm[:, i])) for i in (0, 4)]
    res['hip_roll_sway_deg'] = sway
    say(f'   weight shift (hip-roll range, deg): left {sway[0]:.1f}, right {sway[1]:.1f}')
    # delay
    try:
        from ppo_suspended_test import latency_estimate
        from bluebot_deploy.servo_map import ServoMap
        cfg = json.loads((HERE / 'artifacts' / 'deploy_config.json').read_text())
        est = latency_estimate(T, ServoMap(cfg))
        if est:
            d = [v['delay_ms'] for v in est.values()]
            res['delay_ms'] = {'min': min(d), 'max': max(d), 'median': float(np.median(d))}
            say(f"   command->measured delay: median {res['delay_ms']['median']:.0f} ms (joints {min(d)}-{max(d)} ms)")
    except Exception as e:   # noqa: BLE001
        say(f'   delay: not computed ({e})')
    # IMU (logged from the next floor trial on)
    if 'grav' in T[0]:
        g = np.array([x['grav'] for x in T])[keep]
        pitch = np.degrees(np.arctan2(g[:, 0], -g[:, 2]))
        roll = np.degrees(np.arctan2(g[:, 1], -g[:, 2]))
        tilt = np.degrees(np.arccos(np.clip(-g[:, 2] / np.linalg.norm(g, axis=1), -1, 1)))
        gy = np.linalg.norm(np.array([x['gyro'] for x in T])[keep], axis=1)
        res['imu'] = {'pitch_mean_deg': float(pitch.mean()), 'roll_range_deg': rng(roll), 'tilt_max_deg': float(tilt.max()),
                      'gyro_max_rad_s': float(gy.max())}
        say(f"   IMU: torso pitch mean {pitch.mean():+.1f} deg, roll sway range {rng(roll):.1f} deg, tilt max {tilt.max():.1f} deg, "
            f"body rotation max {gy.max():.2f} rad/s")
    else:
        say('   IMU: not in this log (gravity/gyro per tick are logged from the next trial on)')
    say('6. NOT measurable from this log: distance over the floor, foot slip, support load/pull -> side-view video with '
        'a tape measure on the floor, and a look at the support line angle during the trial')
    return res


def physical_checks(log, cfg):
    """Task-5 questions for a suspended or floor log (needs the per-tick IMU / yaw / temperature fields). Simulation
    reference values: Goal V2 independent test + single-bus model (effective delay ~90-135 ms, feedback age mean
    24-31 ms / max 49-65 ms, ~3.3-3.8 alternating steps/s, IMU static pitch of the fitted backward-fall case -1.9 deg)."""
    T = log.get('ticks', [])
    if len(T) < 25 or 'grav' not in T[0]:
        print('physical checks: not enough ticks / no IMU fields in this log')
        return {}
    t = np.array([x['t'] for x in T])
    g = np.array([x['grav'] for x in T])
    pitch = np.degrees(np.arctan2(g[:, 0], -g[:, 2]))          # + = nose down, - = backward
    roll = np.degrees(np.arctan2(g[:, 1], -g[:, 2]))
    at = lambda arr, s_: float(arr[np.searchsorted(t, s_)]) if s_ <= t[-1] else float('nan')   # nan past the log end
    out = {}
    print('\n=== physical checks ===')
    if 'cmd_mps' in T[0]:
        c = np.array([x['cmd_mps'] for x in T])
        print(f'command: {c[0]:.3f} -> {c[-1]:.3f} m/s (ramped as in training; mean {c.mean():.3f})')
    print('FORWARD MOTION: not measurable from joint encoders or the IMU - use the side-view video + tape measure. '
          '(Joint-space step length is below.)')
    k0 = t < 0.25
    out['pitch'] = {'start': float(pitch[k0].mean()), 'at_0.5s': at(pitch, 0.5), 'at_1.0s': at(pitch, 1.0), 'at_1.5s': at(pitch, 1.5),
                    'min': float(pitch.min()), 'trend_deg_per_s': float(np.polyfit(t, pitch, 1)[0])}
    pp = out['pitch']
    print(f"BACKWARD PITCH (IMU, - = backward): start {pp['start']:+.1f}, 0.5 s {pp['at_0.5s']:+.1f}, 1.0 s {pp['at_1.0s']:+.1f}, "
          f"1.5 s {pp['at_1.5s']:+.1f}, most backward {pp['min']:+.1f} deg, trend {pp['trend_deg_per_s']:+.2f} deg/s "
          f"(previous robust-policy floor fall: -1.9 -> -3.4 at 0.8 s -> -5.3 at 1.08 s -> fall 1.14 s)")
    print(f'ROLL: range {np.ptp(roll):.1f} deg, mean {roll.mean():+.1f} deg')
    yaw = np.unwrap(np.array([x['yaw'] for x in T]))
    ymag = np.unwrap(np.array([x.get('yaw_mag', x['yaw']) for x in T]))
    dyaw, dmag = np.degrees(yaw[-1] - yaw[0]), np.degrees(ymag[-1] - ymag[0])
    he = np.array([x.get('heading_err_deg', 0.0) for x in T])
    out['turn'] = {'gyro_yaw_change_deg': float(dyaw), 'magnetometer_yaw_change_deg': float(dmag), 'max_abs_heading_err_deg': float(np.abs(he).max())}
    side = 'LEFT (counter-clockwise)' if dyaw > 0 else 'RIGHT (clockwise)'
    print(f'TURNING: gyro yaw changed {dyaw:+.1f} deg = toward the {side}; BNO055 magnetometer heading changed {dmag:+.1f} deg '
          f'(a large difference = magnetic disturbance, not rotation); max |heading error| {np.abs(he).max():.1f} deg (stop at 20)')
    qc = np.degrees(np.array([x['q_cmd'] for x in T]))
    qm = np.degrees(np.array([x['q_meas'] for x in T]))
    lim = math.degrees(cfg.get('controller_limits_rad', cfg['training_limits_rad'])[3][0])
    out['ankles'] = {}
    for name, i, sid in (('LEFT ankle (ID 5)', 3, 5), ('RIGHT ankle (ID 1)', 7, 1)):
        near = int(np.sum(qc[:, i] <= lim + 1.0))
        out['ankles'][name] = {'cmd_min_deg': float(qc[:, i].min()), 'meas_min_deg': float(qm[:, i].min()), 'ticks_within_1deg_of_limit': near}
        print(f'ANKLE {name}: commanded min {qc[:, i].min():+.1f}, measured min {qm[:, i].min():+.1f} deg (floor {lim:+.1f}); '
              f'{near} ticks within 1 deg of the floor')
    clips = sum('motion_window' in x.get('events', []) for x in T)
    print(f'motion-window clipping: {clips} of {len(T)} ticks')
    ages = np.array([a for x in T for a in x['age_ms'] if a is not None])
    print(f'SENSOR TIMING: servo feedback age p50 {np.percentile(ages, 50):.0f} / p95 {np.percentile(ages, 95):.0f} / max {ages.max():.0f} ms '
          f'(sim: mean 24-31, max 49-65); IMU sample age at tick '
          + (f"{np.percentile([1000 * (x['cmd_stamp'] - x['imu_stamp']) for x in T], 95):.0f} ms p95" if 'imu_stamp' in T[0] else 'n/a'))
    fc, fm = feet(np.radians(qc)), feet(np.radians(qm))
    (lname, (lf, ld)), (rname, (rf, rd)) = list(fm.items())
    keep = t >= min(1.0, t[-1] / 2)
    if keep.sum() > 20:
        corr = float(np.corrcoef(ld[keep], rd[keep])[0, 1])
        lift = lambda d_: int(np.sum((d_[1:-1] < d_[:-2]) & (d_[1:-1] <= d_[2:]) & (d_[1:-1] < np.median(d_) - 1.0)))
        out['alternation'] = {'foot_height_corr': corr, 'lifts_left': lift(ld[keep]), 'lifts_right': lift(rd[keep])}
        print(f'FOOT ALTERNATION (feet relative to the hip, from measured joints): left/right height correlation {corr:+.2f} '
              f'(-1 = perfect alternation); lifts left {out["alternation"]["lifts_left"]}, right {out["alternation"]["lifts_right"]} '
              f'in {t[keep][-1] - t[keep][0]:.1f} s; step length (fore-aft swing) left {rng(lf[keep]):.1f} / right {rng(rf[keep]):.1f} mm')
    if 'temp_c' in T[0]:
        temps = np.array([[np.nan if v is None else v for v in x['temp_c']] for x in T], float)
        mx = np.nanmax(temps, axis=0)
        names = cfg['joint_order_physical']
        ids = [s_['servo_id'] for s_ in cfg['servos']]
        print('TEMPERATURES max (C): ' + ', '.join(f'ID{i} {m:.0f}' for i, m in zip(ids, mx)) + f'  (ID 1 limit 55 start / 63 fault)')
        out['temps_max'] = {f'ID{i}': float(m) for i, m in zip(ids, mx)}
        del names
    faults = [f for x in T for f in x.get('faults', [])]
    print(f'safety events in ticks: {len(faults)} fault messages; stops: '
          + ('; '.join(e.get('reason', '') for e in log.get('events', []) if e.get('event') == 'STOPPED') or 'none'))
    return out


def main():
    if len(sys.argv) > 1:
        p = Path(sys.argv[1])
    else:
        logs = sorted([*(HERE / 'logs').glob('ppo_floor_*.json'), *(HERE / 'logs').glob('ppo_suspended_*.json')],
                      key=lambda x: x.stat().st_mtime)
        p = logs[-1] if logs else None
    if p is None:
        sys.exit('no logs/ppo_floor_*.json or ppo_suspended_*.json found')
    log = json.loads(Path(p).read_text())
    cfg = json.loads((HERE / 'artifacts' / 'deploy_config.json').read_text())
    print(f'log: {p}  (policy {cfg.get("source_run")}, {cfg.get("selection")})')
    analyze(log, cfg['reference_params']['period'], cfg['joint_order_physical'])
    physical_checks(log, cfg)


if __name__ == '__main__':
    main()
