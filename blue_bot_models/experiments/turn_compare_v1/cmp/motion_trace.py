"""Synchronized motion traces for one evaluation episode (SIMULATION ONLY; read-only use of the scorer).

trace(cand, cell, seed, angle_deg) runs cmp_scenarios.run_episode UNCHANGED (same controller, plant, scoring) with a recording
subclass of the plant that only READS state after every control tick, so the traced episode is the scored episode (checked:
same metrics as an untraced run). Recorded per 20 ms tick:
  * final target sent to each of the 8 servos (env.episode.target, after the reference, residual filter and limit clipping),
    the target the servo has actually received after the bus delay (env.applied), the simulated joint angle in the servo's frame
    (qpos - per-servo zero offset: what the servo tries to match to its target) and the true joint angle;
  * commanded heading (the anchored guard heading = start + heading_rel), the arc's steering target (B/C), true yaw;
  * controller status / sub-phase / stop_and_stand mode, speed command, reference amplitude;
  * foot loads (and the env's loaded / airborne thresholds), foot slip speed, sole outlines, torso position, tilt, body rate.
The plant's IMU model is never called here (it draws noise; calling it would change the episode).
"""
import math
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import cmp_sim as CS  # noqa: E402
import cmp_scenarios as SC  # noqa: E402

JOINT_NAMES = ('hip_roll', 'hip_pitch', 'knee', 'ankle')          # per leg, deploy order (left leg 0-3, right leg 4-7)
TROUBLE = {                                                          # first sign of trouble: earliest crossing after the command
    'joint tracking error > 6 deg': ('track_err_max_deg', 6.0),     # (the stall-lag stop is 6 deg held for 0.6 s)
    'body tilt > 5 deg': ('tilt_deg', 5.0),                          # (tilt stop 15 deg)
    'body rotation rate > 1.5 rad/s': ('gyro', 1.5),                 # (rotation stop 3 rad/s)
    'heading off the commanded heading > 10 deg': ('guard_err_deg', 10.0),   # (heading stop 20 deg)
    'foot slip speed > 50 mm/s': ('slip_max_mms', 50.0),
    'both feet unloaded': ('both_unloaded', 0.5),
}


class Recorder:
    def __init__(self):
        self.rows, self.ctl, self.ref = [], None, None

    def set_ctl(self, ctl):
        self.ctl = ctl
        return ctl

    def capture(self, plant, out):
        e, d = plant.env, plant.env.data
        S = plant.sim_state()
        if self.ref is None:
            self.ref = (S['pitch'], S['roll'])
            names = [e.model.joint(int(j)).name for j in e.model.jnt_qposadr.searchsorted(e.qpos_idx)] if hasattr(e, 'qpos_idx') else []
            self.joint_names_model = names
        c = self.ctl
        T = getattr(c, 'turn', None)
        tgt = np.asarray(e.episode.target, float).copy()
        q = np.asarray(d.qpos[e.qpos_idx], float).copy()
        qs = q - np.asarray(e.servo.joint_offset, float)
        app = np.asarray(getattr(e, 'applied', tgt), float).copy()
        rel = out.get('heading_rel')
        anchor = plant.anchor
        loads = (S['load_l'], S['load_r'])
        slip = np.asarray(e.tracker.slip_speed, float)
        self.rows.append({
            't': float(e.episode.t), 'status': c.status(), 'sub': out.get('turn_sub') or '', 'sas_mode': c.sas.mode,
            'cmd': float(out.get('cmd', 0.0)), 'amp': float(out.get('amp', 0.0)),
            'target': np.degrees(tgt), 'applied': np.degrees(app), 'q_servo': np.degrees(qs), 'q_true': np.degrees(q),
            'yaw': float(plant.yaw_true), 'h_cmd': (anchor + rel) if (rel is not None and anchor is not None) else float('nan'),
            'h_steer_rel': float(T['h_plan'] + T.get('steer', 0.0)) if (T is not None and 'h_plan' in T) else float('nan'),
            'anchor': anchor if anchor is not None else float('nan'),
            'x': float(S['xy'][0]), 'y': float(S['xy'][1]), 'load_l': float(loads[0]), 'load_r': float(loads[1]),
            'loaded_thr': float(S['loaded_thr']), 'air_thr': float(S['air_thr']), 'slip_l': float(slip[0]), 'slip_r': float(slip[1]),
            'tilt_deg': math.hypot(S['pitch'] - self.ref[0], S['roll'] - self.ref[1]), 'gyro': float(np.linalg.norm(d.qvel[3:6])),
            'soles': SC_sole_polys(plant), 'qpos': d.qpos.copy(), 'done': bool(plant.done), 'reason': plant.reason or ''})


def SC_sole_polys(plant):
    from tip_scenarios import sole_polys
    return sole_polys(plant)


def trace(cand, cell, seed, angle_deg, post_hold_s=2.0):
    """-> (row: the scored episode, rows: per-tick records, plant)"""
    rec = Recorder()
    base_plant, base_mk = CS.TurnPlant, SC.make_controller

    class RecPlant(base_plant):
        def step(self, out):
            r = super().step(out)
            rec.capture(self, out)
            return r
    CS.TurnPlant = RecPlant
    SC.make_controller = lambda c, walker=None: rec.set_ctl(base_mk(c, walker))
    try:
        row = SC.run_episode(dict(cand=cand, cell=cell, seed=seed, angle_deg=angle_deg, post_hold_s=post_hold_s, sweep=False), trace=True)
    finally:
        CS.TurnPlant, SC.make_controller = base_plant, base_mk
    return row, rec.rows, row.get('plant')


def analyse(row, rows):
    """events, derived signals and the first sign of trouble. Times are seconds after the turn command (t = 0)."""
    t = np.array([r['t'] for r in rows])
    st = [r['status'] for r in rows]
    i0 = next((i for i, s in enumerate(st) if s != 'hold_home'), 0)
    t0 = t[i0]
    ev = [{'t': 0.0, 'kind': 'turn start', 'detail': f"{row['cand']} turn {row['angle_deg']:+.0f} deg"}]
    loaded = [rows[i0]['load_l'] > rows[i0]['air_thr'], rows[i0]['load_r'] > rows[i0]['air_thr']]
    prev_sub, prev_mode = rows[i0]['sub'], rows[i0]['sas_mode']
    i_hold = None
    for i in range(i0, len(rows)):
        r = rows[i]
        tr = t[i] - t0
        for k, leg in ((0, 'left'), (1, 'right')):
            ld = r['load_l'] if k == 0 else r['load_r']
            if loaded[k] and ld < r['air_thr']:
                loaded[k] = False
                ev.append({'t': tr, 'kind': 'foot lift', 'detail': leg})
            elif not loaded[k] and ld > r['loaded_thr']:
                loaded[k] = True
                ev.append({'t': tr, 'kind': 'touchdown', 'detail': leg})
        if row['kind'] == 'arc' and r['sas_mode'] == 'stopping' and prev_mode == 'walking':
            ev.append({'t': tr, 'kind': 'braking', 'detail': 'controlled stop begins (brake, amplitude fade)'})
        if row['kind'] == 'pivot' and r['sub'] != prev_sub:
            if r['sub'] == 'fade':
                ev.append({'t': tr, 'kind': 'braking', 'detail': 'reset step: amplitude fade'})
            elif r['sub'] in ('pivot', 'reset', 'quiet', 'settle'):
                ev.append({'t': tr, 'kind': 'phase', 'detail': r['sub']})
        prev_sub, prev_mode = r['sub'], r['sas_mode']
        if i_hold is None and r['status'] == 'hold_home' and i > i0:
            i_hold = i
            ev.append({'t': tr, 'kind': 'HOLD_HOME', 'detail': 'settled'})
        if r['done']:
            ev.append({'t': tr, 'kind': 'protective stop', 'detail': r['reason']})
    # derived per-tick signals
    for r in rows:
        r['track_err'] = np.abs(r['target'] - r['q_servo'])
        r['track_err_max_deg'] = float(r['track_err'].max())
        r['guard_err_deg'] = abs(math.degrees(CS.wrap(r['yaw'] - r['h_cmd']))) if np.isfinite(r['h_cmd']) else 0.0
        r['slip_max_mms'] = 1000 * max(r['slip_l'], r['slip_r'])
        r['both_unloaded'] = float(r['load_l'] < r['air_thr'] and r['load_r'] < r['air_thr'])
    end = i_hold if i_hold is not None else len(rows) - 1
    keys = [(name, key, thr) for name, (key, thr) in TROUBLE.items()]
    above = np.array([[rows[i][key] > thr for (_, key, thr) in keys] for i in range(len(rows))], bool)
    first, cascade_start = [], None
    if row['unsafe']:
        # FAILURE: walk back from the protective stop through the unbroken run of warning signals (gaps <= 0.1 s) leading into it;
        # the first sign of trouble is where that run starts, and the order is each signal's first crossing inside the run.
        i = end
        gap = 0
        start = end
        while i >= i0:
            if above[i].any():
                start, gap = i, 0
            else:
                gap += 1
                if gap > 5:
                    break
            i -= 1
        cascade_start = start
        for k, (name, key, thr) in enumerate(keys):
            hit = next((j for j in range(start, end + 1) if above[j, k]), None)
            if hit is not None:
                first.append(_hit(rows, hit, name, key, t, t0))
    else:
        # no failure: report sustained (>= 0.2 s) threshold crossings only, as watch items
        for k, (name, key, thr) in enumerate(keys):
            for j in range(i0, end + 1):
                if above[j:j + 10, k].all() and j + 10 <= len(rows):
                    first.append(_hit(rows, j, name, key, t, t0))
                    break
    first.sort(key=lambda f: f['t'])
    return {'t0_abs': float(t0), 'i0': i0, 'i_hold': i_hold, 'events': sorted(ev, key=lambda e: e['t']), 'trouble': first,
            'first_trouble': first[0] if (first and row['unsafe']) else None, 'failed': bool(row['unsafe']),
            'cascade_start_t': float(t[cascade_start] - t0) if cascade_start is not None else None}


def _hit(rows, j, name, key, t, t0):
    extra = ''
    if key == 'track_err_max_deg':
        k = int(np.argmax(rows[j]['track_err']))
        extra = f"{('left', 'right')[k // 4]} {JOINT_NAMES[k % 4]}"
    return {'t': float(t[j] - t0), 'signal': name, 'value': float(rows[j][key]), 'where': extra}


def write_csv(path, row, rows, A):
    import csv
    t0 = A['t0_abs']
    jn = [f'{leg}_{j}' for leg in ('left', 'right') for j in JOINT_NAMES]
    ev_at = {}
    for e in A['events']:
        ev_at.setdefault(round(e['t'], 3), []).append(f"{e['kind']}:{e['detail']}")
    with open(path, 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(['t_s', 't_from_command_s', 'status', 'sub_phase', 'sas_mode', 'speed_cmd_mps', 'ref_amplitude']
                   + [f'target_deg_{n}' for n in jn] + [f'received_target_deg_{n}' for n in jn] + [f'joint_servo_frame_deg_{n}' for n in jn]
                   + [f'joint_true_deg_{n}' for n in jn] + [f'track_err_deg_{n}' for n in jn]
                   + ['heading_true_deg_from_start', 'heading_cmd_deg_from_start', 'steer_target_deg_from_start', 'torso_x_mm_start_frame',
                      'torso_y_mm_start_frame', 'load_left_bw', 'load_right_bw', 'loaded_thr_bw', 'air_thr_bw', 'slip_left_mms', 'slip_right_mms',
                      'tilt_deg', 'body_rate_rads', 'events'])
        y0 = rows[A['i0']]['yaw']
        xy0 = np.array([rows[A['i0']]['x'], rows[A['i0']]['y']])
        for r in rows:
            P = CS.to_start_frame(np.array([r['x'], r['y']]), xy0, y0)
            tr = r['t'] - t0
            w.writerow([f"{r['t']:.3f}", f'{tr:.3f}', r['status'], r['sub'], r['sas_mode'], f"{r['cmd']:.4f}", f"{r['amp']:.3f}"]
                       + [f'{v:.3f}' for v in r['target']] + [f'{v:.3f}' for v in r['applied']] + [f'{v:.3f}' for v in r['q_servo']]
                       + [f'{v:.3f}' for v in r['q_true']] + [f'{v:.3f}' for v in r['track_err']]
                       + [f"{math.degrees(r['yaw'] - y0):.3f}", f"{math.degrees(r['h_cmd'] - y0):.3f}" if np.isfinite(r['h_cmd']) else '',
                          f"{math.degrees(r['h_steer_rel']):.3f}" if np.isfinite(r['h_steer_rel']) else '', f'{1000 * P[0]:.2f}', f'{1000 * P[1]:.2f}',
                          f"{r['load_l']:.3f}", f"{r['load_r']:.3f}", f"{r['loaded_thr']:.3f}", f"{r['air_thr']:.3f}",
                          f"{1000 * r['slip_l']:.1f}", f"{1000 * r['slip_r']:.1f}", f"{r['tilt_deg']:.3f}", f"{r['gyro']:.3f}",
                          ' | '.join(ev_at.get(round(tr, 3), []))])
