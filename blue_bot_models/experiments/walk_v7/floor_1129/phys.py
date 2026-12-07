"""Parse the Nov 29 Goal V2 floor logs (read-only). Time base: t = 0 at the first walking tick (first walking targets computed and sent).

Per run:
  ticks   50 Hz: q_cmd (deg, sent at t), pitch/roll/gyro from the IMU sample the tick used (at its own stamp), imu age, cached servo V, temp
  reads   every individual joint position read (joint, t_read, deg): newest-read-per-joint is what the tick logs, so de-duplicating
          (joint, stamp) recovers the real reads (~17 Hz per joint, round-robin, 2.8 reads per tick)
  imu     every accepted 100 Hz IMU sample (raw sensor gravity/gyro -> robot frame with a rotation fitted on this run's own tick samples)
"""
import json
import math
from pathlib import Path

import numpy as np

ROOT = Path.home() / 'Desktop' / 'trial_records'
RUNS = {'run A 18:13:41': 'ppo_floor_goal_v2_20261129_181342_0136543124',
        'run B 18:26:07': 'ppo_floor_goal_v2_20261129_182608_045910_798102be37'}
JOINTS = ['L_hip_roll', 'L_hip_pitch', 'L_knee', 'L_ankle', 'R_hip_roll', 'R_hip_pitch', 'R_knee', 'R_ankle']


def pitch_roll(g):
    g = np.atleast_2d(np.asarray(g, float))
    return np.degrees(np.arctan2(g[:, 0], -g[:, 2])), np.degrees(np.arctan2(-g[:, 1], -g[:, 2]))


def tilt(g):
    g = np.atleast_2d(np.asarray(g, float))
    return np.degrees(np.arccos(np.clip(-g[:, 2] / np.linalg.norm(g, axis=1), -1, 1)))


def kabsch(A, B):
    """R minimising |R a - b| over rows (a in A, b in B)."""
    H = A.T @ B
    U, _, Vt = np.linalg.svd(H)
    d = np.sign(np.linalg.det(Vt.T @ U.T))
    return Vt.T @ np.diag([1, 1, d]) @ U.T


def load(name):
    d = json.loads((ROOT / RUNS[name] / 'policy_log.json').read_text())
    t0 = d['first_walking_tick']['monotonic']
    tk = d['ticks']
    T = {'t': np.array([x['t'] for x in tk]),
         'cmd_stamp': np.array([x['cmd_stamp'] - t0 for x in tk]),
         'q_cmd': np.degrees(np.array([x['q_cmd'] for x in tk])),
         'q_ref': np.degrees(np.array([x['q_ref'] for x in tk])),
         'q_meas_tick': np.degrees(np.array([x['q_meas'] for x in tk])),
         'meas_t': np.array([x['meas_stamp'] for x in tk]) - t0,
         'grav': np.array([x['grav'] for x in tk]), 'gyro': np.array([x['gyro'] for x in tk]),
         'imu_t': np.array([x['imu_stamp'] - t0 for x in tk]),
         'vin': np.array([x['vin_v'] for x in tk]), 'temp': np.array([x['temp_c'] for x in tk]),
         'cmd_mps': np.array([x['cmd_mps'] for x in tk]), 'phase': np.array([x['phase'] for x in tk]),
         'pitch_log': np.array([x['pitch_deg'] for x in tk]), 'roll_log': np.array([x['roll_deg'] for x in tk])}
    T['imu_age_ms'] = 1000 * (T['cmd_stamp'] - T['imu_t'])
    T['pitch'], T['roll'] = pitch_roll(T['grav'])
    # every distinct joint read
    reads = {j: {} for j in range(8)}
    for x in tk:
        for j in range(8):
            reads[j][round(x['meas_stamp'][j] - t0, 5)] = math.degrees(x['q_meas'][j])
    R_ = {JOINTS[j]: np.array(sorted(reads[j].items())) for j in range(8)}
    # 100 Hz IMU attempts: time base check + rotation fit against the ticks' robot-frame samples
    att = [a for a in d['imu_attempts'] if a.get('g') and a['outcome'] == 'ok']
    ta = np.array([a['t_end_ms'] / 1000 for a in att])
    g_s = np.array([a['g'] for a in att], float)
    w_s = np.array([a['w'] for a in att], float)
    idx = [int(np.argmin(np.abs(ta - s))) for s in T['imu_t']]
    dt_match = np.array([ta[i] - s for i, s in zip(idx, T['imu_t'])])
    down_s = -g_s / np.linalg.norm(g_s, axis=1, keepdims=True)
    Rsr = kabsch(down_s[idx], T['grav'])
    grav_i = (Rsr @ down_s.T).T
    gyro_i = (Rsr @ w_s.T).T
    fit_err_deg = np.degrees(np.arccos(np.clip(np.sum(grav_i[idx] * T['grav'], 1), -1, 1)))
    gyro_err = np.abs(gyro_i[idx] - T['gyro']).max()
    I = {'t': ta, 'grav': grav_i, 'gyro': gyro_i, 'tilt': tilt(grav_i), 'read_ms': np.array([a['read_ms'] for a in att])}
    I['pitch'], I['roll'] = pitch_roll(grav_i)
    bad = [(a['t_end_ms'] / 1000, a['outcome']) for a in d['imu_attempts'] if a['outcome'] != 'ok']
    ft = d['fault_tick']
    fi = int(np.argmin(np.abs(ta - (ft['imu_stamp'] - t0))))
    S = d['summary']
    meta = {'file': RUNS[name], 'start': d['started'], 'startup': d.get('startup', 'auto_home'),
            'first_tick_iso': d['first_walking_tick']['iso'], 'walking_ticks': len(tk),
            'fault_t': ft['t'], 'fault_k': ft['k'], 'fault': ft['faults'], 'fault_imu_age_ms': ft['imu_age_ms'],
            'fault_phase': ft['phase'], 'fault_imu_t': ft['imu_stamp'] - t0, 'fault_imu_tilt_deg': float(I['tilt'][fi]),
            'fault_imu_pitch_deg': float(I['pitch'][fi]), 'fault_imu_roll_deg': float(I['roll'][fi]),
            'static': d['static_check'], 'start_q_meas_minus_home_deg': (T['q_meas_tick'][0] - T['q_ref'][0]).round(2).tolist(),
            'start_pitch_deg': float(T['pitch'][0]), 'start_roll_deg': float(T['roll'][0]),
            'imu_rotation_fit': {'R_sensor_to_robot': Rsr.round(5).tolist(), 'max_angle_err_deg': float(fit_err_deg.max()),
                                 'max_gyro_err': float(gyro_err), 'max_time_match_ms': float(1000 * np.abs(dt_match).max())},
            'imu_non_ok': bad, 'imu_read_ms_p50_max': [float(np.median(I['read_ms'])), float(I['read_ms'].max())],
            'feedback_age_at_tick_ms': S['feedback_age_at_tick_ms'], 'same_joint_read_gap_ms': S['bus']['same_joint_read_gap_ms'],
            'per_joint_feedback_hz': S['bus']['per_joint_feedback_hz_measured'], 'policy_hz': S['achieved_hz'],
            'gate': S['gate'], 'n_status_reads': S['bus']['status_reads'], 'servo_errors': S['bus']['servo_errors'],
            'imu_freshness': d['imu_freshness']}
    return {'name': name, 'ticks': T, 'reads': R_, 'imu': I, 'meta': meta}


if __name__ == '__main__':
    for n in RUNS:
        r = load(n)
        m = r['meta']
        print(n, json.dumps({k: m[k] for k in m if k not in ('gate',)}, default=float)[:2500])
