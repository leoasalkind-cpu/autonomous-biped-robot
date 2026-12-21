#!/usr/bin/env python3
"""Stage evaluation for the 12-10 overnight pipeline (SIMULATION ONLY). eval_line harness (evalc.run13: 1.839 kg, Pi rules incl. the
floor tilt rule, 30 s walks) with:
  robot  'nominal' or 'weakR' (right hip-roll servo stiffness x0.45, the sim robot that crabs like the real one) [or 'weakL']
  speed  the walking command v (m/s) ramped from 0 at accel m/s^2 (the env's Pi-like GoalController ramp; the Pi bundle's
         command_accel_mps2)
Per walk: completed / stop / stop time, steady speed (fit of x over t >= max(reach + 2 s, 6 s)), footprint lines per foot (angle of
the least-squares line through that foot's touchdowns after 2 s vs the green line, + = left), sideways at the end, torso travel
angle, nose, crab, time above 13 deg (est), peak est pitch.
    summarize(rows) -> per robot dict; accept(...) -> (bool, reasons)"""
import math
import multiprocessing as mp
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
LINE = HERE.parent / 'v13_line_20261209'
sys.path.insert(0, str(LINE))
import line as L  # noqa: E402

ROBOTS = {'nominal': {}, 'weakR': {4: 0.45}, 'weakL': {0: 0.45}}


def walk(task):
    import eval_line as EL
    import evalc as E
    env = E._env13()
    base = env.env
    if not hasattr(env, '_f1_wrapped'):
        orig_reset, orig_step = env.reset, env.step

        def reset(*a, **k):
            o, i = orig_reset(*a, **k)
            for j, f in env._f1_kp.items():
                base.servo.kp[j] = base.servo.kp[j] * f
            env._f1_rec = []
            return o, i

        def step(a):
            out = orig_step(a)
            ld = base.foot_forces() / max(float(base.weight), 1e-6)
            hr = base.data.qpos[base.qpos_idx][[0, 4]] - base.servo.joint_offset[[0, 4]] - base.home_joint[[0, 4]]
            env._f1_rec.append((float(base.episode.t), base.data.xpos[base.foot_bodies][:, :2].copy(), np.asarray(ld, float).copy(),
                                np.degrees(hr).copy(), base.data.xmat[base.foot_bodies].reshape(-1, 3, 3).copy()))
            return out

        env.reset, env.step = reset, step
        orig_cmd = env.set_eval_cmd

        def set_eval_cmd(v):
            return orig_cmd(env._f1_v)
        env.set_eval_cmd = set_eval_cmd
        env._f1_wrapped = True
    env._f1_kp = ROBOTS[task['robot']]
    env._f1_v = float(task['v'])
    env.epi['pi']['accel'] = float(task['accel'])
    t2 = {k: v for k, v in task.items() if k not in ('robot', 'v', 'accel')}
    row = EL.walk(t2)
    M = E.Meter.last
    t, x, y, h = (np.asarray(M.T[k]) for k in ('t', 'x', 'y', 'h'))
    reach = task['v'] / max(task['accel'], 1e-6)
    sel = t >= max(reach + 2.0, 6.0)
    v_ss = float(np.polyfit(t[sel], x[sel], 1)[0]) if sel.sum() > 50 else None
    s2 = t > 2.0
    travel = math.degrees(math.atan(np.polyfit(x[s2], y[s2], 1)[0])) if s2.sum() > 50 and np.ptp(x[s2]) > 0.05 else None
    nose = float(np.mean(h[s2])) if s2.sum() else None
    R = env._f1_rec
    tt = np.array([r[0] for r in R]) - R[0][0]
    xy = np.array([r[1] for r in R]) - M.xy0
    ld = np.array([r[2] for r in R])
    lines, fdev, hipdev, fyaw = [], [], [[], []], [[], []]
    hrs = np.array([r[3] for r in R])
    fx = np.array([r[4] for r in R])                      # foot body rotation matrices per tick (v35: foot forward vector)
    fax = []
    for f in (0, 1):                                      # the foot axis pointing most forward when standing (first tick) + its yaw
        R0 = fx[0, f]
        ax, sg = max(((a, g) for a in range(3) for g in (1.0, -1.0)), key=lambda t: t[1] * float(R0[:2, t[0]] @ M.fwd))
        v = sg * R0[:2, ax]
        fax.append((ax, sg, math.atan2(float(v @ M.lat), float(v @ M.fwd))))
    for f in (0, 1):
        y0f = float(xy[0, f] @ M.lat)                       # this foot's start line (standing, first tick)
        prints, air = [], False
        for k in range(len(R)):
            if ld[k, f] < 0.05:
                air = True
            elif air and ld[k, f] > 0.3:
                air = False
                if tt[k] > 2.0:
                    prints.append((float(xy[k, f] @ M.fwd), float(xy[k, f] @ M.lat)))
                    hipdev[f].append(float(-hrs[k, 0] if f == 0 else hrs[k, 1]))       # hip roll vs home at touchdown, OUTWARD +
                    ax, sg, y0 = fax[f]
                    v = sg * fx[k, f][:2, ax]
                    a = math.atan2(float(v @ M.lat), float(v @ M.fwd)) - y0
                    fyaw[f].append(math.degrees((a + math.pi) % (2 * math.pi) - math.pi))  # foot forward vector vs the line, minus standing
        P = np.array(prints)
        if len(P):
            fdev.append(100.0 * abs(P[-1, 1] - y0f))
        lines.append(math.degrees(math.atan(np.polyfit(P[:, 0], P[:, 1], 1)[0])) if len(P) >= 4 and np.ptp(P[:, 0]) > 0.05 else None)
    fl = [v for v in lines if v is not None]
    return {'label': task['label'], 'robot': task['robot'], 'v_cmd': task['v'], 'accel': task['accel'], 'seed': task['seed'], 'completed': row['completed'],
            'stop': row['stop'], 'stop_t': row.get('stop_t'), 'v_ss': v_ss, 'dist_m': row['dist_m'], 'lat_end_cm': 100 * row['lat_end_m'],
            'travel_deg': travel, 'nose_deg': nose, 'crab_deg': (travel - nose) if travel is not None and nose is not None else None,
            'foot_lines_deg': lines, 'foot_line_deg': float(np.mean(fl)) if fl else None,
            'foot_dev_end_cm': float(np.mean(fdev)) if fdev else None,
            'hip_td_L_deg': float(np.mean(hipdev[0])) if hipdev[0] else None, 'hip_td_R_deg': float(np.mean(hipdev[1])) if hipdev[1] else None,
            'foot_yaw_L_deg': float(np.mean(fyaw[0])) if fyaw[0] else None, 'foot_yaw_R_deg': float(np.mean(fyaw[1])) if fyaw[1] else None,
            'foot_yaw_abs_deg': float(np.mean([abs(a) for v in fyaw for a in v])) if fyaw[0] or fyaw[1] else None,
            'above13_s': row['above_s']['adj_13'], 'pitch_max': row['pitch_adj']['max']}


def run(models, robots, v, accel, n=8, seed0=None, workers=10):
    seed0 = L.SEEDS['DEV'] if seed0 is None else seed0
    T = [{'label': lab, 'zip': z, 'family': 'v13', 'seed': seed0 + i, 'surface': 'parquet', 'placement': 'v7_cad', 'cond': 'nominal', 'set': 'X',
          'mass': '1.839', 'robot': rb, 'v': v, 'accel': accel} for lab, z in models for rb in robots for i in range(n)]
    with mp.get_context('spawn').Pool(workers, maxtasksperchild=20) as p:
        return list(p.imap_unordered(walk, T, chunksize=1))


def med(v):
    v = [a for a in v if a is not None]
    return float(np.median(v)) if v else float('nan')


def summarize(rows):
    out = {}
    for rb in sorted(set(r['robot'] for r in rows)):
        R = [r for r in rows if r['robot'] == rb]
        out[rb] = {'n': len(R), 'completed': sum(r['completed'] for r in R), 'early_stops': sum(1 for r in R if r['stop'] and (r['stop_t'] or 99) < 8),
                   'v_ss_med': med([r['v_ss'] for r in R if r['completed']]), 'foot_line_med': med([r['foot_line_deg'] for r in R]),
                   'foot_line_abs_med': med([abs(r['foot_line_deg']) for r in R if r['foot_line_deg'] is not None]),
                   'lat_end_abs_med_cm': med([abs(r['lat_end_cm']) for r in R if r['completed']]), 'lat_end_med_cm': med([r['lat_end_cm'] for r in R if r['completed']]),
                   'crab_med': med([r['crab_deg'] for r in R]), 'nose_med': med([r['nose_deg'] for r in R]),
                   'above13_mean_s': float(np.mean([r['above13_s'] for r in R])), 'walks_above13': sum(1 for r in R if r['above13_s'] > 0),
                   'pitch_max_med': med([r['pitch_max'] for r in R]), 'dist_med': med([r['dist_m'] for r in R if r['completed']]),
                   'drift_cm_per_m_med': med([abs(r['lat_end_cm']) / max(r['dist_m'], 0.1) for r in R if r['completed']]),
                   'foot_dev_end_med_cm': med([r.get('foot_dev_end_cm') for r in R if r['completed']]),
                   'stops_by': dict(__import__('collections').Counter(r['stop'] for r in R if not r['completed'])),   # 12-11 v40: count stops
                   'launch_stops_by': dict(__import__('collections').Counter(r['stop'] for r in R if not r['completed'] and r['dist_m'] < 0.10)),
                   'foot_yaw_abs_med': med([r.get('foot_yaw_abs_deg') for r in R]),
                   'foot_yaw_abs_mean': float(np.mean([r['foot_yaw_abs_deg'] for r in R if r.get('foot_yaw_abs_deg') is not None] or [float('nan')])),   # 12-11
                   'nose_abs_mean': float(np.mean([abs(r['nose_deg']) for r in R if r.get('nose_deg') is not None] or [float('nan')])),
                   'foot_yaw_L_med': med([r.get('foot_yaw_L_deg') for r in R]), 'foot_yaw_R_med': med([r.get('foot_yaw_R_deg') for r in R]),
                   'hip_td_L_med': med([r.get('hip_td_L_deg') for r in R]), 'hip_td_R_med': med([r.get('hip_td_R_deg') for r in R]),
                   'foot_dev_cm_per_m_med': med([r['foot_dev_end_cm'] / max(r['dist_m'], 0.1) for r in R if r['completed'] and r.get('foot_dev_end_cm') is not None])}
    return out


def accept(S, target_v=None, base=None, lat_cm=13.0, line_deg=3.0, compl_frac=0.75, above13_s=0.1):
    """S = summarize() of one model. Straight: per robot median |sideways at 30 s| <= lat_cm (straight stage) or median |footprint
    line| <= line_deg (speed stages, whose 30 s walks are longer); completions >= compl_frac; mean time above 13 deg <= above13_s;
    speed stages: steady speed >= target - 0.01 m/s on every robot."""
    why = []
    for rb, s in S.items():
        if s['completed'] < compl_frac * s['n']:
            why.append(f'{rb}: completed {s["completed"]}/{s["n"]}')
        if s['above13_mean_s'] > above13_s:
            why.append(f'{rb}: above 13 deg {s["above13_mean_s"]:.2f} s/walk')
        if target_v is None:
            if not s['lat_end_abs_med_cm'] <= lat_cm:
                why.append(f'{rb}: sideways at 30 s {s["lat_end_abs_med_cm"]:.1f} cm')
            if not s['foot_line_abs_med'] <= line_deg:
                why.append(f'{rb}: footprint line {s["foot_line_abs_med"]:.1f} deg')
        else:
            if not s['foot_line_abs_med'] <= line_deg:
                why.append(f'{rb}: footprint line {s["foot_line_abs_med"]:.1f} deg')
            if not s['v_ss_med'] >= target_v - 0.01:
                why.append(f'{rb}: speed {s["v_ss_med"]:.3f} m/s < {target_v - 0.01:.3f}')
    return (not why), why
