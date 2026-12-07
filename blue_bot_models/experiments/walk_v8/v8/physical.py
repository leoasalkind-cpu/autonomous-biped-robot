#!/usr/bin/env python3
"""Physical evidence for V8 (read-only): the V06-A2 floor trial records of 2026-11-29, read straight from the Desktop archive.

    .venv/bin/python experiments/walk_v8/v8/physical.py [--archive ~/Desktop/BlueBot_walk_trials_20261129_235239.tar.gz]
-> experiments/walk_v8/results/physical/physical_v06a2.{json,md}

Kept SEPARATE on purpose:
  commanded distance   = the Pi's integral of the commanded speed (cmd_dist_m in the log) - NOT a measurement of motion
  video-measured travel = only from the phone videos (IMG_4118 sticky mat, IMG_4120 bare parquet); the videos are not on this Mac,
                          so this column is empty until they are measured (floor ruler in frame)
  simulator ground truth = experiments/walk_v8/results (probe / final): never mixed into this file
"""
import argparse
import csv
import io
import json
import math
import tarfile
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
OUT = HERE.parent / 'results' / 'physical'
JOINTS = ['left_hip_roll', 'left_hip_pitch', 'left_knee', 'left_ankle', 'right_hip_roll', 'right_hip_pitch', 'right_knee', 'right_ankle']


def members(tf, prefix):
    out = {}
    for m in tf.getmembers():
        if m.isfile() and m.name.startswith(prefix):
            parts = m.name[len(prefix):].split('/')
            if len(parts) == 2:
                out.setdefault(parts[0], {})[parts[1]] = m
    return out


def load(tf, m):
    return tf.extractfile(m).read()


def analyse(tf, files):
    d = json.loads(load(tf, files['policy_log.json']))
    ev = list(csv.DictReader(io.StringIO(load(tf, files['events.csv']).decode())))
    summ = json.loads(load(tf, files['summary.json']))
    tl = list(csv.reader(io.StringIO(load(tf, files['timeline.csv']).decode())))[1:]
    tk = d.get('ticks', [])
    ph = {e['event']: float(e['time_s']) for e in ev}
    t_ret0, t_ret1 = ph.get('Start return to crouch'), ph.get('End return to crouch')
    pitch = sorted((float(t), float(v)) for t, s, j, v in tl if s == 'pitch_deg')
    roll = dict((float(t), float(v)) for t, s, j, v in tl if s == 'roll_deg')
    walk = [(t, p, roll.get(t, float('nan'))) for t, p in pitch if 0 <= t <= 5.0]
    ret = [(t, p, roll.get(t, float('nan'))) for t, p in pitch if t_ret0 is not None and t > t_ret0]
    p0 = tk[0]['pitch_deg'] if tk else float('nan')
    r0 = tk[0]['roll_deg'] if tk else float('nan')
    last_q = np.degrees(np.array(tk[-1]['q_cmd'])) if tk else None
    home = np.array([0.0, -12.0, 24.0, -12.0, 0.0, -12.0, 24.0, -12.0])
    trip = next((e['event'] for e in ev if 'TORQUE OFF' in e['event']), '')
    ret_ok = 'test complete' in trip
    return {'id': d.get('tracking_id') or summ['id'], 'start': summ['start'], 'walker': summ['walker'], 'actor_sha256': summ['actor_sha256'],
            'surface': None, 'mass_kg': summ.get('mass_kg'), 'cover': summ.get('cover'), 'cmd_mps': summ['cmd_mps'],
            'walking_ticks': summ['walking_ticks'], 'stop': summ['stop'],
            'commanded_distance_m': float(tk[-1].get('cmd_dist_m', float('nan'))) if tk else None,
            'video_measured_travel_m': None,
            'start_static_tilt_deg': d.get('static_check', {}).get('tilt_deg'), 'start_pitch_deg': p0, 'start_roll_deg': r0,
            'walk_pitch_change_range_deg': [min(p for _, p, _ in walk) - p0, max(p for _, p, _ in walk) - p0] if walk else None,
            'walk_roll_change_range_deg': [min(r for _, _, r in walk) - r0, max(r for _, _, r in walk) - r0] if walk else None,
            'peak_tracking_error_walk': summ.get('peak_tracking_error_walk'), 'min_servo_v': summ.get('min_servo_v'), 'max_temp_c': summ.get('max_temp_c'),
            'return': {'started_s': t_ret0, 'ended_s': t_ret1, 'duration_s': (t_ret1 - t_ret0) if t_ret0 is not None and t_ret1 is not None else None,
                       'completed': ret_ok, 'torque_off_event': trip,
                       'pitch_change_range_deg': [min(p for _, p, _ in ret) - p0, max(p for _, p, _ in ret) - p0] if ret else None,
                       'roll_change_range_deg': [min(r for _, _, r in ret) - r0, max(r for _, _, r in ret) - r0] if ret else None,
                       'last_walking_target_minus_home_deg': dict(zip(JOINTS, (last_q - home).round(1).tolist())) if last_q is not None else None},
            'gate_checks': summ.get('gate_checks'), 'policy_hz': summ.get('policy_hz')}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--archive', default=str(Path.home() / 'Desktop' / 'BlueBot_walk_trials_20261129_235239.tar.gz'))
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    tf = tarfile.open(a.archive)
    pref = 'bluebot_walk_v06a2_tracked/trial_records/'
    runs = members(tf, pref)
    idx = list(csv.DictReader(io.StringIO(load(tf, tf.getmember(pref + 'index.csv')).decode())))
    floor = [r['id'] for r in idx if r['mode'] == 'ppo_floor']
    res = {'archive': a.archive, 'index': [{k: r[k] for k in ('id', 'start', 'mode', 'walker', 'walking_ticks', 'stop')} for r in idx], 'floor_runs': []}
    for rid in floor:
        res['floor_runs'].append(analyse(tf, runs[rid]))
    sticky = [r for r in res['floor_runs'] if r['walking_ticks'] == 250 and not r['return']['completed']
              and r['return']['duration_s'] is not None and abs(r['return']['duration_s'] - 0.65) < 0.05]
    for r in res['floor_runs']:
        if sticky and r['id'] == sticky[0]['id']:
            r['surface'] = 'sticky mat (IMG_4118): matched by the user\'s description - all 250 ticks, tilt stop 0.65 s into the return'
        else:
            r['surface'] = 'not recorded in the log (no video on this Mac to match)'
    res['parquet'] = ('NOT FOUND: no V06-A2 floor record after 23:46:19 is in this archive (written 23:52) or elsewhere on this Mac; IMG_4120 '
                      'was recorded after IMG_4118, so its log is presumably on the Pi (bluebot_walk_v06a2_tracked/trial_records, a run started '
                      'after 23:46). The videos IMG_4118 / IMG_4120 are not on this Mac either.')
    res['return_sequence_reconstructed'] = ('per 0.1 s, every servo: q_k = q_last + (q_home - q_last) min(k, 15) / 15 (linear 1.5 s ramp from the '
                                            'last walking target), home held to 2.0 s, torque release; floor attitude check (tilt 15 deg, rotation 3 rad/s) active')
    (OUT / 'physical_v06a2.json').write_text(json.dumps(res, indent=1, default=float) + '\n')
    L = ['# V06-A2 400K on the floor, 2026-11-29 (Pi trial records; commanded distance is NOT measured motion)', '',
         '| run | surface | ticks | commanded distance | video-measured travel | start tilt (static) | walking pitch change | return | return pitch / roll change | min servo V |',
         '|---|---|---|---|---|---|---|---|---|---|']
    for r in res['floor_runs']:
        rt = r['return']
        L.append(f"| {r['id']} | {r['surface'].split(' (')[0] if 'sticky' in r['surface'] else 'unknown'} | {r['walking_ticks']} | "
                 f"{1000 * r['commanded_distance_m']:.0f} mm | (videos not on this Mac) | {r['start_static_tilt_deg']:.1f} deg | "
                 f"{r['walk_pitch_change_range_deg'][0]:+.1f} .. {r['walk_pitch_change_range_deg'][1]:+.1f} deg | "
                 f"{'completed' if rt['completed'] else 'TRIPPED after ' + format(rt['duration_s'], '.2f') + ' s: ' + rt['torque_off_event'].replace('TORQUE OFF ', '')} | "
                 f"{rt['pitch_change_range_deg'][0]:+.1f} .. {rt['pitch_change_range_deg'][1]:+.1f} / {rt['roll_change_range_deg'][0]:+.1f} .. {rt['roll_change_range_deg'][1]:+.1f} deg | {r['min_servo_v']} |")
    L += ['', f"Parquet log: {res['parquet']}", '', f"Return sequence: {res['return_sequence_reconstructed']}"]
    (OUT / 'physical_v06a2.md').write_text('\n'.join(L) + '\n')
    print('\n'.join(L))


if __name__ == '__main__':
    main()
