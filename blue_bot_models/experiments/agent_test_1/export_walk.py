#!/usr/bin/env python3
"""Blue Bot agent test 1: walk trial -> one IMU JSON + one joints JSON (shared trial_id and time origin) from the walking launcher's own
per-tick floor log (ppo_floor_<walker>_<time>.json). The launcher is the sole owner of the IMU and the servo bus during the trial; this is a
post-processing export on the Mac, nothing runs on the robot.

    python3 export_walk.py <floor_log.json> <out_dir> [--planned s,w,s,r,l]

TIME: t = 0 at the first walking tick (log first_walking_tick.monotonic, the Pi's time.monotonic(), same clock as every stamp in the log:
servo read stamps, IMU sample stamps, command receipt 'mono', tick command time 'cmd_stamp'). The IMU-attempt trace is logged relative to an
origin the log does not store (the loop start); it is recovered exactly by matching attempt end times to the per-tick IMU sample stamps.
"""
import argparse
import hashlib
import json
import math
import shutil
from collections import Counter
from pathlib import Path

import numpy as np

KEYS = {'Stop_and_Stand': 's', 'Walk_Forward': 'w', 'Turn_Right': 'r', 'Turn_Left': 'l'}


def sha256(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def rel(x, t0, nd=4):
    return None if x is None else round(float(x) - t0, nd)


def joint_table(cfg):
    out = []
    for i, s in enumerate(cfg['servos']):
        out.append({'index': i, 'servo_id': s['servo_id'], 'physical_joint': s['physical_joint'], 'mjcf_joint': s['mjcf_joint'],
                    'direction_sign': s['direction_sign'], 'neutral_counts': s['neutral_counts'], 'permitted_counts': s['permitted_counts'],
                    'home_rad': cfg['home_rad'][i], 'controller_limits_rad': cfg.get('controller_limits_rad', cfg['training_limits_rad'])[i]})
    return out


def counts_from_rad(q, jt, dpc):
    return [round(j['neutral_counts'] + j['direction_sign'] * math.degrees(x) / dpc, 2) for x, j in zip(q, jt)]


def imu_origin(ticks, attempts):
    """attempt times are ms relative to an unlogged origin O; each tick's imu_stamp (monotonic) is the end time of one accepted attempt:
    imu_stamp = O + t_end_ms / 1000. O = the mode of (imu_stamp - t_end) over nearby pairs; residual = how exactly ticks match attempts."""
    ends = np.array([a['t_end_ms'] / 1000.0 for a in attempts if a.get('outcome') == 'ok'])
    st = np.array([t['imu_stamp'] for t in ticks if t.get('imu_stamp') is not None])
    if not len(ends) or not len(st):
        return None, None
    guess = st[0] - ends[np.argmin(np.abs(ends - 0.0))]
    cands = []
    for s in st[::max(1, len(st) // 200)]:
        d = s - guess - ends
        j = int(np.argmin(np.abs(d)))
        cands.append(round(float(s - ends[j]), 4))
    O = Counter(cands).most_common(1)[0][0]
    res = []
    for s in st:
        res.append(float(np.min(np.abs(s - O - ends))))
    return O, {'median_ms': 1000 * float(np.median(res)), 'p95_ms': 1000 * float(np.percentile(res, 95)), 'max_ms': 1000 * float(np.max(res))}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('floor_log')
    ap.add_argument('out_dir')
    ap.add_argument('--planned', default='s,w,s,r,l')
    ap.add_argument('--deploy-config', default=None)
    ap.add_argument('--hardware-config', default=None)
    ap.add_argument('--annotate-segment', nargs=2, action='append', metavar=('SEGMENT_INDEX', 'TEXT'),
                    help='operator annotation of a session segment (e.g. 3 "fall observed by the operator")')
    ap.add_argument('--operator-note', default=None, help='free-text operator note for the whole trial')
    a = ap.parse_args()
    src = Path(a.floor_log)
    d = json.loads(src.read_text())
    root = Path(__file__).resolve().parents[2] / 'experiments' / 'walk_v13' / 'physical' / 'pi_controller_ism330'
    cfg = json.loads(Path(a.deploy_config or root / 'artifacts' / 'deploy_config.json').read_text())
    hw = json.loads(Path(a.hardware_config or root / 'hardware_config.json').read_text())
    out = Path(a.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    ticks = d.get('ticks') or []
    fw = d.get('first_walking_tick') or {}
    if not ticks or 'monotonic' not in fw:
        raise SystemExit(f'{src}: no walking ticks (the trial ended before walking started) - nothing to export')
    t0 = float(fw['monotonic'])
    wall0 = float(fw['wall_time'])
    walker = d['args']['walker']
    trial_id = f"{walker}_{src.stem.split('_')[-2]}_{src.stem.split('_')[-1]}"
    origin = {'definition': 't = 0 s at the first walking tick (k = 0: the first walking targets computed and sent), Pi time.monotonic()',
              'monotonic_s': t0, 'wall_time_unix_s': wall0, 'iso_local': fw.get('iso'),
              'enter2_rel_s': rel((d.get('enter_pressed') or {}).get('monotonic'), t0), 'note': 'all *_rel_s values = Pi monotonic seconds - monotonic_s'}
    # session time -> monotonic: per tick, session_t and its command time
    st_pairs = [((t.get('stop') or {}).get('session_t'), t['cmd_stamp']) for t in ticks if (t.get('stop') or {}).get('session_t') is not None]
    S = np.array([p[0] for p in st_pairs]) if st_pairs else None
    M = np.array([p[1] for p in st_pairs]) if st_pairs else None

    def session_to_rel(s):
        if s is None or S is None:
            return None
        return round(float(np.interp(s, S, M)) - t0, 4)
    jt = joint_table(cfg)
    dpc = float(cfg['degrees_per_count'])
    # ---------------- commands, segments, standing transitions, stop
    cmds = []
    for c in d.get('commands') or []:
        cmds.append({'command': c['command'], 'key': KEYS.get(c['command']), 'source': c.get('source'), 'received_rel_s': rel(c.get('mono'), t0),
                     'accepted': c.get('accepted'), 'why': c.get('why') or None})
    sess = d.get('session') or {}
    for c, sc in zip(cmds, sess.get('commands') or []):
        c.update({'session_t_received': sc.get('session_t'), 'state_at_receipt': sc.get('state'), 'segment_at_receipt': sc.get('segment'),
                  'acted_session_t': sc.get('responded_session_t'), 'acted_rel_s': session_to_rel(sc.get('responded_session_t'))})
    segs = []
    notes = dict(a.annotate_segment or [])
    for g in sess.get('segments') or []:
        sl = g.get('stop_log') or {}
        g0 = float(g.get('start_session_t') or 0.0)

        def loc(x, g0=g0):                                 # stop_log times are on the SEGMENT's own clock (0 at the segment start)
            return None if x is None else session_to_rel(g0 + float(x))
        segs.append({'i': g['i'], 'kind': g['kind'], 'started_by': g.get('why'), 'start_rel_s': session_to_rel(g.get('start_session_t')),
                     'end_rel_s': session_to_rel(g.get('end_session_t')), 'ended_by': g.get('end'),
                     'stop_received_rel_s': loc(sl.get('received_t')), 'stop_request_rel_s': loc(sl.get('request_t')),
                     'braking_handoff_rel_s': loc(sl.get('handoff_t')), 'standing_rel_s': loc(sl.get('standing_t')),
                     'stop_source': sl.get('source') or ('turn finish' if sl.get('request_t') is not None and g['kind'].startswith('turn') else None),
                     'settle_s': sl.get('settle_s'), 'heading_target_deg': g.get('heading_target_deg'),
                     'operator_annotation': notes.get(str(g['i'])), 'raw': g, 'raw_time_note': 'raw.stop_log times are segment-local (0 = segment start)'})
    stand_tr = []
    prev = None
    for k, t in enumerate(ticks):
        s = (t.get('stop') or {})
        cur = (s.get('session_phase') or s.get('state'), bool(s.get('standing')))
        if cur != prev:
            stand_tr.append({'tick': k, 'rel_s': rel(t['cmd_stamp'], t0), 'phase': cur[0], 'standing': cur[1], 'segment': s.get('segment')})
            prev = cur
    ft = d.get('fault_tick')
    stop = {'stop_reason': d.get('stop_reason'), 'protective_stop': bool(ft),
            'fault_tick': ({'tick': ft.get('k'), 'rel_s': rel(ft.get('now'), t0), 'faults': ft.get('faults'), 'imu_age_ms': ft.get('imu_age_ms')} if ft else None),
            'events': d.get('events')}
    planned = a.planned.split(',') if a.planned else []
    occurred = [c['key'] for c in cmds if c['accepted']]
    timeline = {'planned_keys': planned, 'occurred_accepted_keys': occurred, 'received_all': [(c['key'], c['accepted']) for c in cmds],
                'complete_as_planned': occurred == planned,
                'missing_from_plan': planned[len([1 for p, o in zip(planned, occurred) if p == o]):] if occurred != planned else [],
                'trial_ended': 'protective stop' if ft else ('timeout / end of trial' if not d.get('stop_reason') or 'complete' in str(d.get('stop_reason')).lower() else str(d.get('stop_reason'))),
                'last_tick_rel_s': rel(ticks[-1]['cmd_stamp'], t0)}
    common = {'trial_id': trial_id, 'time_origin': origin, 'robot': {'walker': walker, 'bundle_sha256': sess.get('bundle_sha256') or d.get('policy', {}).get('actor_sha256'),
              'mass_kg': d['trial'].get('mass_kg'), 'cover': d['trial'].get('cover'), 'command_mps': d['trial'].get('command_mps'), 'floor_seconds': d['trial'].get('seconds')},
              'source_floor_log': {'file': src.name, 'sha256': sha256(src)}, 'commands': cmds, 'segments': segs, 'standing_transitions': stand_tr,
              'protective_stop': stop, 'sequence': timeline, 'operator_note': a.operator_note, 'control_rate_hz': 50, 'simulation': False}
    # ---------------- IMU
    att = d.get('imu_attempts') or []
    O, resid = imu_origin(ticks, att)
    imu_ticks, prev_stamp = [], None
    for k, t in enumerate(ticks):
        st_ = t.get('imu_stamp')
        imu_ticks.append({'tick': k, 'tick_rel_s': rel(t['cmd_stamp'], t0), 'sample_rel_s': rel(st_, t0),
                          'age_ms': round(1000 * (t['cmd_stamp'] - st_), 2) if st_ is not None else None,
                          'reused_from_previous_tick': st_ is not None and st_ == prev_stamp,
                          'gravity_robot_unit': t.get('grav'), 'gyro_robot_rad_s': t.get('gyro'), 'yaw_rad': t.get('yaw'), 'yaw_mag_rad': t.get('yaw_mag'),
                          'pitch_deg': t.get('pitch_deg'), 'roll_deg': t.get('roll_deg'), 'heading_err_deg': t.get('heading_err_deg')})
        prev_stamp = st_
    attempts = []
    for x in att:
        attempts.append({'start_rel_s': None if O is None else round(O + x['t_start_ms'] / 1000 - t0, 5),
                         'end_rel_s': None if O is None else round(O + x['t_end_ms'] / 1000 - t0, 5), 'read_ms': x.get('read_ms'), 'outcome': x.get('outcome'),
                         'gravity_sensor_up_mps2': x.get('g'), 'gyro_sensor_rad_s': x.get('w'), 'heading_deg': x.get('hd'), 'g_norm_mps2': x.get('g_norm')})
    imu = {**common, 'kind': 'imu', 'reader': (d.get('imu_continuity') or {}).get('reader'), 'imu_calibration': d.get('imu_calibration'),
           'imu_freshness_rule': d.get('imu_freshness'), 'imu_continuity': d.get('imu_continuity'), 'imu_attempt_summary': d.get('imu_attempt_summary'),
           'units_and_axes': {
               'robot_frame': 'x forward, y left, z up (right-handed)',
               'gravity_robot_unit': 'unit vector of gravity in the robot frame, pointing DOWN; upright = [0, 0, -1] (what the controller and the tilt check use)',
               'gyro_robot_rad_s': 'angular rate in the robot frame, rad/s (+z = turning left / counter-clockwise seen from above; +y = pitching nose down)',
               'yaw_rad': 'heading in radians, counter-clockwise positive, unwrapped (multiples of 2 pi possible), arbitrary zero at startup',
               'pitch_deg / roll_deg': 'from gravity_robot: pitch = atan2(g_x, -g_z) (+ = nose down), roll = atan2(-g_y, -g_z)',
               'attempts.gravity_sensor_up_mps2': 'reader gravity estimate in the IMU SENSOR frame, m/s^2, pointing UP (BNO055-compatible convention)',
               'attempts.gyro_sensor_rad_s': 'gyro in the IMU SENSOR frame, rad/s, bias removed',
               'sensor_to_robot': hw.get('imu', {}).get('sensor_to_robot'), 'imu_driver': hw.get('imu', {}).get('driver'),
               'tick_rel_s': 'time the controller tick sent its targets', 'sample_rel_s': 'time the IMU sample was read (its own timestamp)',
               'age_ms': 'tick time - sample time; reused_from_previous_tick = the same IMU sample as the previous tick'},
           'attempt_time_origin': {'recovered_monotonic_s': O, 'match_residual': resid,
                                   'method': 'the log stores attempt times relative to the loop start, which it does not save; recovered by matching attempt end times to per-tick sample stamps'},
           'ticks': imu_ticks, 'attempts': attempts}
    # ---------------- joints
    jticks, prev = [], None
    for k, t in enumerate(ticks):
        ms = t.get('meas_stamp')
        jticks.append({'tick': k, 'tick_rel_s': rel(t['cmd_stamp'], t0), 'q_cmd_rad': t.get('q_cmd'), 'q_ref_rad': t.get('q_ref'), 'q_meas_rad': t.get('q_meas'),
                       'q_meas_counts_derived': counts_from_rad(t['q_meas'], jt, dpc) if t.get('q_meas') else None,
                       'meas_sample_rel_s': [rel(x, t0, 5) for x in ms] if ms else None, 'age_ms': t.get('age_ms'),
                       'reused_from_previous_tick': [bool(prev is not None and x == y) for x, y in zip(ms, prev)] if ms and prev else [False] * 8,
                       'temp_c': t.get('temp_c'), 'vin_v': t.get('vin_v'), 'cmd_mps': t.get('cmd_mps'), 'gait_phase': t.get('phase'),
                       'session': {k2: (t.get('stop') or {}).get(k2) for k2 in ('session_t', 'segment', 'segment_kind', 'session_phase', 'standing', 'net')},
                       'faults': t.get('faults'), 'warns': t.get('warns')})
        prev = ms
    reuse = sum(sum(x['reused_from_previous_tick']) for x in jticks)
    joints = {**common, 'kind': 'joints', 'joints': jt, 'degrees_per_count': dpc, 'bus_summary': (d.get('summary') or {}).get('bus'),
              'units_and_axes': {'q_*_rad': 'joint angle, rad, in the MJCF sign convention of each joint (the convention the policy uses); order = physical joint order of the joints table',
                                 'q_cmd_rad': 'target sent to the servo this tick (after limits)', 'q_ref_rad': 'scripted stepping reference before the learned residual',
                                 'q_meas_rad': 'newest measured position at the tick (from the bus thread)', 'q_meas_counts_derived': 'q_meas converted back to servo counts with the calibration (counts are not logged directly)',
                                 'meas_sample_rel_s': "each servo reading's own timestamp", 'age_ms': 'tick time - that servo reading time',
                                 'reused_from_previous_tick': 'True where a servo reading is the SAME sample as in the previous tick (no new read in between)',
                                 'temp_c': 'servo temperature, deg C', 'vin_v': 'servo supply voltage, V'},
              'reuse_counts': {'servo_readings_reused': reuse, 'ticks': len(jticks)}, 'ticks': jticks}
    jp = out / f'{trial_id}_joints.json'
    ip = out / f'{trial_id}_imu.json'
    jp.write_text(json.dumps(joints, indent=1))
    ip.write_text(json.dumps(imu, indent=1))
    shutil.copy2(src, out / src.name)
    print(json.dumps({'trial_id': trial_id, 'imu_json': str(ip), 'joints_json': str(jp), 'floor_log': str(out / src.name), 'ticks': len(ticks),
                      'imu_attempts': len(attempts), 'imu_origin_residual': resid, 'sequence': timeline, 'stop': stop['stop_reason']}, indent=1, default=str))


if __name__ == '__main__':
    main()
