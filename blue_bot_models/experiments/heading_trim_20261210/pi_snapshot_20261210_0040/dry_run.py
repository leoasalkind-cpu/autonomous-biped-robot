#!/usr/bin/env python3
"""Blue Bot Walking v2 - 50 Hz DRY-RUN controller. Computes and logs the 8 proposed servo targets;
NEVER transmits position, movement, torque or configuration commands (no servo writer exists; the live bus is
wrapped in a read-only TransmitGuard).

    python3 dry_run.py --mock --seconds 10                 # synthetic sensors (Mac or Pi)
    python3 dry_run.py --live --seconds 20 --command 0.0   # Pi: real BNO055 + servo feedback, read-only
    python3 dry_run.py --live --imu-check                  # print robot-frame gravity / gyro / yaw (tilt by hand)
    python3 dry_run.py --live --joint-check                # print each physical joint's angle (move legs by hand)

Writes logs/dry_run_<time>.jsonl (every tick) and logs/dry_run_<time>_summary.json (timing, faults).
--command is the forward walking speed (0 .. 0.05 m/s); 0 means STEP IN PLACE, it is NOT a stop.
"""
import argparse
import json
import math
import os
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import numpy as np  # noqa: E402

from bluebot_deploy.actor import NumpyActor  # noqa: E402
from bluebot_deploy.controller import WalkController  # noqa: E402
from bluebot_deploy.motion_gate import MOTION_SUPPORTED  # noqa: E402
from bluebot_deploy.safety import SafetyMonitor  # noqa: E402
from bluebot_deploy.sensors import MockSensors, PiSensors  # noqa: E402
from bluebot_deploy.servo_map import ServoMap  # noqa: E402

assert MOTION_SUPPORTED is False, 'this dry-run must never run with motion support enabled'
ART = HERE / 'artifacts'


def pct(xs, p):
    return float(np.percentile(xs, p)) * 1000 if len(xs) else float('nan')


def check_joint_calibration(cfg, path):
    """Compare the Pi's live joint calibration with the verified export the policy was built from."""
    faults, notes = [], []
    p = Path(os.path.expanduser(path))
    if not p.exists():
        return faults, [f'joint calibration not found at {p} (skipped)']
    jc = json.loads(p.read_text())['servos']
    for s in cfg['servos']:
        j = jc.get(str(s['servo_id']))
        if j is None:
            faults.append(f'servo {s["servo_id"]} missing from {p.name}')
            continue
        pr = j['permitted_range']
        if j['neutral']['counts'] != s['neutral_counts'] or [pr['min_counts'], pr['max_counts']] != list(s['permitted_counts']):
            faults.append(f'servo {s["servo_id"]}: calibration changed since export (neutral {j["neutral"]["counts"]} vs '
                          f'{s["neutral_counts"]}, permitted {[pr["min_counts"], pr["max_counts"]]} vs {s["permitted_counts"]})')
        if j['name'] != s['physical_joint']:
            notes.append(f'servo {s["servo_id"]}: named "{j["name"]}" in {p.name} but "{s["physical_joint"]}" in the '
                         f'verified export (export used) - confirm with --joint-check')
    return faults, notes


def to_state(smap, servos, prev):
    """Servo readings -> (q rad, qd rad/s, stamps); missing servos hold their previous value."""
    q, st = prev['q'].copy(), prev['stamp'].copy()
    for i, s in enumerate(servos):
        if s is not None and s.get('counts') is not None:
            q[i] = smap.counts_to_rad(np.full(8, s['counts']))[i]
            st[i] = s['stamp']
    dt = st - prev['stamp']
    qd = np.where(dt > 1e-4, (q - prev['q']) / np.maximum(dt, 1e-4), prev['qd'])
    return {'q': q, 'qd': qd, 'stamp': st}


def imu_check(sensors):
    from bluebot_deploy.sensors import EXPECTED_SIGNS
    print('Robot frame: x forward (toes), y toward the PHYSICAL LEFT leg = servo IDs 5-8, z up. Expected (MuJoCo):')
    for k, v in EXPECTED_SIGNS.items():
        print(f'  {k:15s} {v}')
    print('"Left" means the robot\'s own left (the IDs 5-8 leg), NOT your left when facing it. Ctrl+C to stop.')
    print('For a recorded pass/fail check use: python3 orientation_test.py --live')
    if hasattr(sensors, 'warm_up'):
        print('IMU warm-up:', sensors.warm_up())
    try:
        while True:
            imu, _ = sensors.read()
            if imu is None:
                print('IMU sample rejected/failed; totals:', getattr(getattr(sensors, 'filter', None), 'rejects', None))
            else:
                g, w = imu['gravity_robot'], imu['gyro_robot']
                print(f'gravity [{g[0]:+.2f} {g[1]:+.2f} {g[2]:+.2f}]  gyro [{w[0]:+.2f} {w[1]:+.2f} {w[2]:+.2f}] rad/s  '
                      f'yaw {math.degrees(imu["yaw"]):+7.1f} deg  calib {getattr(sensors, "imu_calib", None)}')
            time.sleep(0.2)
    except KeyboardInterrupt:
        pass


def joint_check(sensors, smap, home):
    print('Physical joint angles (MJCF convention, deg). Move ONE leg joint by hand (torque is not enabled by this '
          'program) and confirm the right name changes. Ctrl+C to stop.')
    try:
        while True:
            _, servos = sensors.read()
            parts = []
            for i, s in enumerate(servos):
                if s is None:
                    parts.append(f'{smap.names[i]}(ID{smap.ids[i]})=--')
                else:
                    q = smap.counts_to_rad(np.full(8, s['counts']))[i]
                    parts.append(f'{smap.names[i]}(ID{smap.ids[i]})={math.degrees(q):+6.1f}')
            print(' '.join(parts))
            time.sleep(0.3)
    except KeyboardInterrupt:
        pass


def main():
    ap = argparse.ArgumentParser()
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument('--mock', action='store_true')
    src.add_argument('--live', action='store_true')
    ap.add_argument('--seconds', type=float, default=10.0)
    ap.add_argument('--command', type=float, default=0.0, help='forward speed m/s (0 = step in place, not a stop)')
    ap.add_argument('--imu-check', action='store_true')
    ap.add_argument('--joint-check', action='store_true')
    ap.add_argument('--joint-calibration', default='~/blue_bot_calibration/blue_bot_joint_calibration.json')
    ap.add_argument('--print-hz', type=float, default=2.0)
    ap.add_argument('--mock-static', action='store_true', help='mock robot does not follow the targets')
    ap.add_argument('--fake-bus-ms', type=float, help='TEST ONLY: --live code path against SIMULATED servo bus/IMU '
                    '(bluebot_deploy/fakes.py) with this per-transaction latency; no hardware is touched')
    ap.add_argument('--fake-imu-ms', type=float, default=6.0)
    ap.add_argument('--sync-sensors', action='store_true', help='live: read IMU and servos sequentially inside the tick '
                    '(original structure, for comparison). Default: asynchronous acquisition threads')
    args = ap.parse_args()

    cfg = json.loads((ART / 'deploy_config.json').read_text())
    hw = json.loads((HERE / 'hardware_config.json').read_text())
    smap = ServoMap(cfg)
    home = np.array(cfg['home_rad'])
    asynchronous = not (args.sync_sensors or args.imu_check or args.joint_check)
    if args.live and args.fake_bus_ms is not None:
        from bluebot_deploy.fakes import FakeHiwonderPort, FakeIMUReader
        from bluebot_deploy.hardware_pi import ServoReader
        print(f'*** SIMULATED servo bus ({args.fake_bus_ms} ms/transaction) and IMU - no hardware is used ***')
        port = FakeHiwonderPort({int(i): int(c) for i, c in zip(smap.ids, np.rint(smap.rad_to_counts(home)))}, txn_ms=args.fake_bus_ms)
        sensors = PiSensors(hw, smap, asynchronous=asynchronous,
                            servo=ServoReader(raw=port, flush=hw['servo_bus'].get('flush_after_write', False)),
                            imu=FakeIMUReader(args.fake_imu_ms))
        cal_skip = True
    elif args.live:
        sensors = PiSensors(hw, smap, asynchronous=asynchronous)
        sensors.yaw_source = cfg.get('yaw_source', 'bno055')
        cal_skip = False
    else:
        sensors = MockSensors(smap, home, follow_targets=not args.mock_static)
        cal_skip = True
    if args.imu_check:
        return imu_check(sensors)
    if args.joint_check:
        return joint_check(sensors, smap, home)

    actor = NumpyActor(ART / 'actor.npz')
    ctl = WalkController(cfg, actor)
    safety = SafetyMonitor(cfg, smap)
    print('DRY-RUN: targets are computed and logged only. No servo command is ever sent.')
    cal_faults, cal_notes = check_joint_calibration(cfg, args.joint_calibration) if args.live and not cal_skip else ([], [])
    for n in cal_notes:
        print('NOTE:', n)
    if not hw['imu']['frame_verified']:
        cal_notes.append('IMU mounting frame not verified (hardware_config.json): run --imu-check')
        print('WARNING: IMU frame not verified yet - observations may have wrong signs (run --imu-check)')

    # ---------------------------------------------------------------- startup
    if args.live:
        ok, fails = sensors.warm_up()
        sensors.warmup = {'ok': ok, 'failed_reads': fails}
        print(f'IMU warm-up: {"ok" if ok else "FAILED"} ({fails} failed/rejected reads before 5 consecutive valid)')
        if not ok:
            print('REFUSING TO START: no stable IMU stream (rejections: %s)' % sensors.filter.rejects)
            return
    imu, servos = sensors.read()
    counts0 = [None if s is None else s['counts'] for s in servos]
    start_faults = cal_faults + safety.startup(counts0)
    if imu is None:
        start_faults.append('no IMU reading at startup')
    state = {'q': home.copy(), 'qd': np.zeros(8), 'stamp': np.zeros(8)}
    state = to_state(smap, servos, state)
    state['qd'][:] = 0.0
    far = safety.home_error(state['q'], home)
    if far:
        cal_notes.append('not near the home crouch (expected in a dry-run: servos are not driven): ' + '; '.join(far))
    for f in start_faults:
        print('STARTUP FAULT:', f)
    if imu is None and args.live:
        print('REFUSING TO START: IMU sample rejected right after warm-up')
        return
    last_imu = imu or {'stamp': time.monotonic(), 'gravity_robot': np.array([0, 0, -1.0]), 'gyro_robot': np.zeros(3), 'yaw': 0.0}
    ctl.start(last_imu['gravity_robot'], last_imu['gyro_robot'], state['q'], state['qd'], last_imu['yaw'], args.command)

    logdir = HERE / 'logs'
    logdir.mkdir(exist_ok=True)
    stamp = time.strftime('%Y%m%d_%H%M%S')
    log = open(logdir / f'dry_run_{stamp}.jsonl', 'w')
    T = {'read': [], 'infer': [], 'compute': [], 'period': [], 'sensor_age': [], 'pos_age_max': []}
    prev_stamps, all_new_ticks = None, 0
    n_ticks, n_fault_ticks, overruns = int(args.seconds * cfg['control_hz']), 0, 0
    fault_counts, warn_counts = {}, {}
    dt = cfg['dt']
    next_t = time.perf_counter()
    last_tick = None
    last_target = None
    try:
        for k in range(n_ticks):
            t_tick = time.perf_counter()
            if last_tick is not None:
                T['period'].append(t_tick - last_tick)
            last_tick = t_tick
            # 1. policy + reference -> joint targets
            t0 = time.perf_counter()
            target, info = ctl.act()
            counts, safe_q, events = smap.safe_targets(target)
            t1 = time.perf_counter()
            now = time.monotonic()
            faults, warns = safety.tick(now, imu, servos, info['raw_action'], safe_q, counts, events)
            # an observation built from an IMU sample older than imu_max_age_s (held after rejections) is INVALID
            obs_valid = now - last_imu['stamp'] <= cfg['safety']['imu_max_age_s'] and not faults
            if k == 0:
                faults = start_faults + faults
            n_fault_ticks += bool(faults)
            for f in faults:
                key = f.split(' (')[0].split(' 0')[0][:60]
                fault_counts[key] = fault_counts.get(key, 0) + 1
            for wmsg in warns:
                warn_counts[wmsg[:60]] = warn_counts.get(wmsg[:60], 0) + 1
            # 2. DRY-RUN: the targets are NOT sent. (A future motion mode would hand `counts` to the gated writer.)
            last_target = safe_q
            log.write(json.dumps({'k': k, 't': round(info['t'], 3), 'phase': round(info['phase'], 4), 'cmd': ctl.cmd,
                                  'target_rad': np.round(safe_q, 4).tolist(), 'target_counts_by_id':
                                  {int(i): int(c) for i, c in zip(smap.ids, counts)}, 'q_rad': np.round(state['q'], 4).tolist(),
                                  'action': np.round(info['action'], 3).tolist(), 'obs_valid': bool(obs_valid), 'faults': faults,
                                  'warnings': warns}) + '\n')
            if args.print_hz > 0 and k % max(1, int(cfg['control_hz'] / args.print_hz)) == 0:
                ids = ' '.join(f'{int(i)}:{int(c)}' for i, c in sorted(zip(smap.ids, counts)))
                print(f't {info["t"]:5.2f}s ph {info["phase"]:.2f} | proposed counts (ID:count) {ids} | '
                      f'{"FAULT " + faults[0] if faults else "ok"}', flush=True)
            T['infer'].append(t1 - t0)
            # 3. wait for the next tick, then read sensors and build the next observation
            next_t += dt
            spare = next_t - time.perf_counter()
            if spare > 0:
                time.sleep(spare)
            else:
                overruns += 1
                next_t = time.perf_counter()
            t2 = time.perf_counter()
            imu_new, servos = sensors.read(last_target)
            t3 = time.perf_counter()
            if imu_new is not None:
                imu = last_imu = imu_new
            state = to_state(smap, servos, state)
            ctl.advance(last_imu['gravity_robot'], last_imu['gyro_robot'], state['q'], state['qd'], last_imu['yaw'])
            T['read'].append(t3 - t2)
            now2 = time.monotonic()
            T['sensor_age'].append(now2 - last_imu['stamp'])
            stamps = [None if sv is None else sv['stamp'] for sv in servos]
            valid = [x for x in stamps if x is not None]
            T['pos_age_max'].append(max(now2 - x for x in valid) if len(valid) == len(stamps) else float('inf'))
            if prev_stamps is not None and all(a is not None and b is not None and a > b for a, b in zip(stamps, prev_stamps)):
                all_new_ticks += 1
            prev_stamps = stamps
            T['compute'].append((t3 - t2) + (t1 - t0))
    except KeyboardInterrupt:
        print('stopped by user')
    finally:
        log.close()
        if hasattr(sensors, 'close'):
            sensors.close()
    ms = lambda key: {'mean': float(np.mean(T[key]) * 1000) if T[key] else float('nan'), 'p50': pct(T[key], 50),
                      'p95': pct(T[key], 95), 'p99': pct(T[key], 99), 'max': float(np.max(T[key]) * 1000) if T[key] else float('nan')}
    summary = {'mode': 'live' if args.live else 'mock', 'command_mps': ctl.cmd, 'ticks': len(T['infer']),
               'target_hz': cfg['control_hz'], 'achieved_hz': 1.0 / float(np.mean(T['period'])) if T['period'] else None,
               'overruns': overruns, 'timing_ms': {k: ms(k) for k in T},
               'ticks_with_faults': n_fault_ticks, 'fault_counts': fault_counts, 'warning_counts': warn_counts,
               'startup_faults': start_faults, 'notes': cal_notes, 'commands_sent_to_servos': 0,
               'sensor_errors': getattr(sensors, 'errors', None),
               'imu_rejects': getattr(getattr(sensors, 'filter', None), 'rejects', None),
               'imu_warmup': getattr(sensors, 'warmup', None), 'imu_frame_verified': hw['imu']['frame_verified']}
    if hasattr(sensors, 'stats'):
        summary['acquisition'] = sensors.stats()
        summary['acquisition']['mode'] = 'sequential' if args.sync_sensors else 'asynchronous'
    pa = np.array([x for x in T['pos_age_max'] if np.isfinite(x)])
    summary['position_age_at_tick_ms'] = {'p50': pct(pa, 50), 'p95': pct(pa, 95), 'max': float(pa.max() * 1000) if len(pa) else None}
    summary['ticks_with_all_8_positions_new_pct'] = 100.0 * all_new_ticks / max(len(T['pos_age_max']) - 1, 1)
    fb = summary.get('acquisition', {}).get('position_feedback_hz')
    summary['servo_feedback_meets_50hz'] = None if fb is None else bool(fb >= 49.0)
    (logdir / f'dry_run_{stamp}_summary.json').write_text(json.dumps(summary, indent=2) + '\n')
    tm = summary['timing_ms']
    print(f"\n{summary['ticks']} ticks, achieved {summary['achieved_hz'] or 0:.1f} Hz, overruns {overruns}; "
          f"inference p50 {tm['infer']['p50']:.2f} ms p99 {tm['infer']['p99']:.2f} ms; sensor read p50 "
          f"{tm['read']['p50']:.2f} ms p99 {tm['read']['p99']:.2f} ms; compute p99 {tm['compute']['p99']:.2f} ms")
    print(f"ticks with faults: {n_fault_ticks}; faults: {fault_counts or 'none'}")
    if 'acquisition' in summary:
        a = summary['acquisition']
        print(f"acquisition {a['mode']}: IMU read p50 {a['imu_read_ms']['p50']:.1f} ms; 8-servo position sweep p50 "
              f"{a['position_sweep_ms']['p50']:.1f} ms p95 {a['position_sweep_ms']['p95']:.1f} ms -> position feedback "
              f"{fb:.1f} Hz; position age at tick p95 {summary['position_age_at_tick_ms']['p95']:.0f} ms; ticks with all 8 "
              f"positions new {summary['ticks_with_all_8_positions_new_pct']:.0f}%")
        if not summary['servo_feedback_meets_50hz']:
            loop = summary['achieved_hz'] or 0
            print(f'NOTE: servo position feedback is {fb:.1f} Hz, NOT 50 Hz. Control loop {loop:.1f} Hz'
                  + (' on the newest timestamped positions' if loop >= 49 else ' (overrunning)')
                  + f'; ages are logged and positions older than {1000 * cfg["safety"]["servo_max_age_s"]:.0f} ms are faults.')
    print('commands sent to servos: 0')
    print(f'log: {logdir}/dry_run_{stamp}.jsonl')


if __name__ == '__main__':
    main()
