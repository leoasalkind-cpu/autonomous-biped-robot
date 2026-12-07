#!/usr/bin/env python3
"""Summary of ONE physical experiment log (home_only / ppo_rehearsal / ppo_suspended / ppo_floor). Read-only; touches
no hardware. Prints a report and writes logs/summary_<log name>.json (fields named like the simulation evaluations).

    python3 summarize_experiment.py                         # newest log in logs/
    python3 summarize_experiment.py logs/ppo_suspended_20261121_101500.json
"""
import json
import math
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import numpy as np  # noqa: E402

SIM_REF = {'servo_delay_ms': '90-135 (single-bus model, 60 ms dead time); real so far 70-105',
           'feedback_age_ms': 'mean 24-31, max 49-65', 'per_joint_feedback_hz': '15-19',
           'alt_steps_per_s': '3.3-3.8 (Goal V2, randomized physics)', 'joint_tracking_rms_deg': 'about 1.5-3 (includes delay)'}


def pct(v, q):
    return float(np.percentile(v, q)) if len(v) else float('nan')


def main():
    if len(sys.argv) > 1:
        p = Path(sys.argv[1])
    else:
        logs = sorted([x for x in (HERE / 'logs').glob('*.json') if not x.name.startswith('summary_')], key=lambda x: x.stat().st_mtime)
        if not logs:
            sys.exit('no logs')
        p = logs[-1]
    log = json.loads(p.read_text())
    cfg = json.loads((HERE / 'artifacts' / 'deploy_config.json').read_text())
    from analyze_floor_log import feet, rng
    from ppo_suspended_test import latency_estimate
    from bluebot_deploy.motor import MotionWindows
    from bluebot_deploy.servo_map import ServoMap
    sm = ServoMap(cfg)
    win = MotionWindows(sm)
    names, ids = sm.names, [int(i) for i in sm.ids]
    T = log.get('ticks', [])
    ev = log.get('events', [])
    pol = log.get('policy', {}).get('source_run') or 'unknown (log predates policy logging)'
    out = {'log': p.name, 'mode': log.get('mode'), 'policy': pol, 'args': log.get('args', {})}
    print(f'=== {p.name}  mode {out["mode"]}  policy {out["policy"]} ===')
    # ---------------------------------------------------------------- safety
    stops = [e.get('reason') for e in ev if e.get('event') == 'STOPPED']
    offs = [e for e in ev if e.get('event') == 'TORQUE OFF']
    last_off = offs[-1] if offs else {}
    still_on = [sid for sid, v in (last_off.get('torque_on') or {}).items() if v]
    unknown = [sid for sid, v in (last_off.get('torque_on') or {}).items() if v is None]
    fault_ticks = sum(1 for t in T if t.get('faults'))
    completed = any(e.get('reason') == 'test complete' for e in ev)
    gate = log.get('summary', {}).get('gate', {})
    homing = log.get('homing', {})
    passed = (not stops and not still_on and not unknown and (completed or out['mode'] == 'ppo_rehearsal')
              and (homing.get('passed', True) or out['mode'] == 'ppo_rehearsal'))
    out['safety'] = {'passed': passed, 'stops': stops, 'completed': completed, 'fault_ticks': fault_ticks,
                     'torque_off_readback': last_off.get('torque_on'), 'servos_still_on': still_on, 'servos_unreported': unknown,
                     'gate': gate.get('checks'), 'homing_passed': homing.get('passed')}
    print(f'SAFETY: {"PASSED" if passed else "NOT PASSED"} | stops: {stops or "none"} | completed {completed} | fault ticks '
          f'{fault_ticks} | torque-off read-back: ' + ('all OFF' if last_off and not still_on and not unknown else
                                                       f'STILL ON {still_on} / unreported {unknown}' if last_off else 'no torque-off event'))
    # ---------------------------------------------------------------- homing
    if homing:
        print(f'HOMING: passed {homing.get("passed")} | {homing.get("duration_s", float("nan")):.1f} s planned, '
              f'{homing.get("seconds", float("nan")):.1f} s taken | max final error {homing.get("max_error_deg", float("nan")):.2f} deg')
        fin = {f['id']: f for f in homing.get('final', [])}
        print(f'  {"ID":>3s} {"joint":16s} {"start":>7s} {"home":>7s} {"final":>7s} {"error":>6s}')
        for r in homing.get('plan', []):
            f = fin.get(r['id'], {})
            print(f'  {r["id"]:3d} {r["joint"]:16s} {r["current_deg"]:+7.1f} {r["home_deg"]:+7.1f} {f.get("final_deg", float("nan")):+7.1f} '
                  f'{f.get("error_deg", float("nan")):+6.2f}')
        out['homing'] = homing
    if len(T) < 10:
        print('(no PPO ticks to analyze)')
        (HERE / 'logs' / f'summary_{p.stem}.json').write_text(json.dumps(out, indent=1, default=str) + '\n')
        return
    t = np.array([x['t'] for x in T])
    qc, qm = np.degrees(np.array([x['q_cmd'] for x in T])), np.degrees(np.array([x['q_meas'] for x in T]))
    out['ppo'] = {'ticks': len(T), 'seconds': float(t[-1]), 'command_mps': [T[0].get('cmd_mps'), T[-1].get('cmd_mps')]}
    print(f'PPO: {len(T)} ticks ({t[-1]:.2f} s); command {T[0].get("cmd_mps", "n/a")} -> {T[-1].get("cmd_mps", "n/a")} m/s')
    # ---------------------------------------------------------------- tracking + delay
    est = latency_estimate(T, sm) if out['mode'] != 'ppo_rehearsal' else None
    rms_raw = np.sqrt(np.mean((qm - qc) ** 2, axis=0))
    rms_dc = np.full(8, np.nan)
    tc = np.array([x['cmd_stamp'] for x in T])
    delays = {}
    for i, n in enumerate(names):
        d = (est or {}).get(f'{n}(ID{ids[i]})')
        if d:
            delays[ids[i]] = d['delay_ms']
            tm = np.array([x['meas_stamp'][i] for x in T])
            rms_dc[i] = math.degrees(math.sqrt(np.mean((np.interp(tm - d['delay_ms'] / 1000, tc, np.radians(qc[:, i])) - np.radians(qm[:, i])) ** 2)))
    print('TRACKING per joint: ID  joint             cmd range  meas range  RMS raw  RMS delay-compensated  delay')
    out['tracking'] = {}
    for i, n in enumerate(names):
        out['tracking'][f'ID{ids[i]}'] = {'joint': n, 'cmd_range_deg': rng(qc[:, i]), 'meas_range_deg': rng(qm[:, i]),
                                          'rms_raw_deg': float(rms_raw[i]), 'rms_delay_comp_deg': float(rms_dc[i]), 'delay_ms': delays.get(ids[i])}
        print(f'  {ids[i]:3d} {n:16s} {rng(qc[:, i]):9.1f} {rng(qm[:, i]):10.1f} {rms_raw[i]:8.2f} {rms_dc[i]:22.2f} '
              f'{delays.get(ids[i], float("nan")):6.0f}')
    if delays:
        L = [delays[i] for i in (5, 6, 7, 8) if i in delays]
        R = [delays[i] for i in (1, 2, 3, 4) if i in delays]
        print(f'  servo delay median {np.median(list(delays.values())):.0f} ms (left leg {np.median(L):.0f}, right leg {np.median(R):.0f}); '
              f'sim reference {SIM_REF["servo_delay_ms"]}')
    # ---------------------------------------------------------------- gait
    fm = feet(np.radians(qm))
    (_, (lf, ld)), (_, (rf, rd)) = list(fm.items())
    k = t >= min(1.0, t[-1] / 2)
    if k.sum() > 20:
        corr = float(np.corrcoef(ld[k], rd[k])[0, 1])
        out['gait'] = {'foot_height_corr': corr, 'swing_left_mm': rng(lf[k]), 'swing_right_mm': rng(rf[k]),
                       'lift_left_mm': rng(ld[k]), 'lift_right_mm': rng(rd[k])}
        print(f'GAIT (feet relative to the hip, measured joints): left/right height correlation {corr:+.2f} (-1 = alternating); '
              f'fore-aft swing L {rng(lf[k]):.1f} / R {rng(rf[k]):.1f} mm; lift L {rng(ld[k]):.1f} / R {rng(rd[k]):.1f} mm')
    # ---------------------------------------------------------------- limits
    margins = {}
    for i, n in enumerate(names):
        lo, hi = sorted(math.degrees(sm.counts_to_rad(np.full(8, c))[i]) for c in win.by_id[ids[i]])
        margins[f'ID{ids[i]}'] = round(float(min(np.min(qm[:, i] - lo), np.min(hi - qm[:, i]), np.min(qc[:, i] - lo), np.min(hi - qc[:, i]))), 2)
    out['limit_margin_deg'] = margins
    worst = min(margins, key=margins.get)
    clips = sum('motion_window' in x.get('events', []) for x in T)
    print(f'JOINT-LIMIT MARGINS (min over the run, deg): ' + ', '.join(f'{k_} {v:.1f}' for k_, v in margins.items())
          + f' | closest {worst}; motion-window clipping {clips} ticks')
    # ---------------------------------------------------------------- IMU
    if 'grav' in T[0]:
        g = np.array([x['grav'] for x in T])
        pitch, roll = np.degrees(np.arctan2(g[:, 0], -g[:, 2])), np.degrees(np.arctan2(g[:, 1], -g[:, 2]))
        at = lambda a, s: float(a[np.searchsorted(t, s)]) if s <= t[-1] else float('nan')
        yaw = np.unwrap(np.array([x['yaw'] for x in T]))
        ymag = np.unwrap(np.array([x.get('yaw_mag', x['yaw']) for x in T]))
        he = np.array([x.get('heading_err_deg', 0.0) for x in T])
        out['imu'] = {'pitch_start': float(pitch[t < 0.25].mean()), 'pitch_min': float(pitch.min()), 'pitch_max': float(pitch.max()),
                      'pitch_at_s': {s: at(pitch, s) for s in (0.5, 1.0, 2.0, 3.0, 4.0, 5.0)}, 'roll_range': float(np.ptp(roll)),
                      'roll_mean': float(roll.mean()), 'yaw_change_gyro_deg': float(np.degrees(yaw[-1] - yaw[0])),
                      'yaw_change_mag_deg': float(np.degrees(ymag[-1] - ymag[0])), 'max_abs_heading_err_deg': float(np.abs(he).max()),
                      'pitch_trend_deg_per_s': float(np.polyfit(t, pitch, 1)[0])}
        im = out['imu']
        print(f'IMU: pitch start {im["pitch_start"]:+.1f}, range {im["pitch_min"]:+.1f}..{im["pitch_max"]:+.1f}, trend '
              f'{im["pitch_trend_deg_per_s"]:+.2f} deg/s (- = backward); roll range {im["roll_range"]:.1f} (mean {im["roll_mean"]:+.1f}); '
              f'yaw gyro {im["yaw_change_gyro_deg"]:+.1f} / magnetometer {im["yaw_change_mag_deg"]:+.1f} deg; max |heading err| '
              f'{im["max_abs_heading_err_deg"]:.1f} deg')
    # ---------------------------------------------------------------- temperatures / timing
    if 'temp_c' in T[0]:
        temps = np.array([[np.nan if v is None else v for v in x['temp_c']] for x in T], float)
        vin = np.array([[np.nan if v is None else v for v in x.get('vin_v', [None] * 8)] for x in T], float)
        out['temps_max_c'] = {f'ID{i}': float(v) for i, v in zip(ids, np.nanmax(temps, axis=0))}
        out['vin_min_v'] = float(np.nanmin(vin)) if np.isfinite(vin).any() else None
        print('TEMPERATURES max (C): ' + ', '.join(f'{k_} {v:.0f}' for k_, v in out['temps_max_c'].items())
              + f' (ID1 limits 55 start / 63 fault); supply min {out["vin_min_v"]} V')
    ages = np.array([a for x in T for a in x['age_ms'] if a is not None])
    bus = log.get('summary', {}).get('bus', {})
    out['timing'] = {'feedback_age_ms': {'p50': pct(ages, 50), 'p95': pct(ages, 95), 'max': float(ages.max()) if len(ages) else None},
                     'reads_per_tick': bus.get('reads_per_tick'), 'per_joint_hz_min': bus.get('per_joint_feedback_hz_min'),
                     'bus_time_pct_logged': bus.get('bus_time_pct')}
    bp = bus.get('bus_time_pct') or {}
    if bp and 'wire_occupancy_of_writes' not in bp and bp.get('idle_or_overhead', 0) < 0:
        # old logs: the write share counted the wire time that the next read also contains -> recompute
        n_w = bus.get('batches_written') or 0
        call = (bus.get('write_call_ms') or {}).get('p50') or 0.0
        secs = bus.get('bus_seconds') or 1.0
        w = 100 * n_w * call / 1000 / secs
        corr = {'write': round(w, 1), 'position': bp.get('position'), 'status': bp.get('status'),
                'idle_or_overhead': round(100 - w - bp.get('position', 0) - bp.get('status', 0), 1),
                'note': 'recomputed: the logged write share double-counted wire time already inside the position reads'}
        out['timing']['bus_time_pct_corrected'] = corr
        bp = corr
    print(f'TIMING: feedback age p50 {pct(ages, 50):.0f} / p95 {pct(ages, 95):.0f} / max {ages.max():.0f} ms (sim {SIM_REF["feedback_age_ms"]}); '
          f'reads/tick {bus.get("reads_per_tick")}; per-joint {bus.get("per_joint_feedback_hz_min")} Hz; bus % {bp}')
    print('  (the reader polls continuously BY DESIGN, so idle ~0 % is expected; capacity = reads/tick >= 2.5 and the write '
          'wait, not idle time)')
    out['sim_reference'] = SIM_REF
    dst = HERE / 'logs' / f'summary_{p.stem}.json'
    dst.write_text(json.dumps(out, indent=1, default=str) + '\n')
    print(f'saved {dst}')


if __name__ == '__main__':
    main()
