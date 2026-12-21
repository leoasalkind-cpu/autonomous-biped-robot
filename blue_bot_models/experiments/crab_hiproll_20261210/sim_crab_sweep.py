#!/usr/bin/env python3
"""Which hardware asymmetry makes the SIM walker crab like the real robot? (SIMULATION ONLY), 2026-12-10.
Real robot (v13_line_tilt_6258k, 15 s floor walks): travel ~21 deg right while the IMU nose stays ~3 deg left -> crab ~ -24 deg;
right-foot footprints step out to the right. Hip rolls reach ~60 % of the commanded swing (11 deg commanded, 6-7 deg measured).
Per condition (12 HELD starts, parquet, v7_cad, 30 s, eval_line.walk = evalc.run13 at 1.839 kg with the Pi rules):
  torso travel angle (fit after 2 s, + = left), mean nose angle, crab = travel - nose
  FOOTPRINT LINE per foot: touchdowns detected from the foot load (> 0.3 body weight after < 0.05), footprint = foot body xy at
  touchdown; angle of the least-squares line through that foot's footprints after 2 s vs the start direction (+ = left)
  hip-roll swing reached: range of the measured hip-roll angle / range of its servo target (after 2 s)
Conditions change the simulated hardware only (the policy is unchanged): servo stiffness per leg / per joint (kp scale) and hidden
zero offsets (calib) on hip pitch / knee (a leg that is effectively shorter / longer). Writes results_crab_sweep.json."""
import json
import math
import multiprocessing as mp
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / 'v13_line_20261209'))
import line as L  # noqa: E402

ZIP = str(L.RUNS / 'v13_line30p_slope/final/ln_final_6258k.zip')
N = 12
# joints (physical order): 0 L hip roll, 1 L hip pitch, 2 L knee, 3 L ankle, 4 R hip roll, 5 R hip pitch, 6 R knee, 7 R ankle
CONDS = {
    'none': {},
    'kp R leg x0.6': {'kp': {4: .6, 5: .6, 6: .6, 7: .6}},
    'kp L leg x0.6': {'kp': {0: .6, 1: .6, 2: .6, 3: .6}},
    'kp R hip roll x0.4': {'kp': {4: .4}},
    'kp L hip roll x0.4': {'kp': {0: .4}},
    'kp both hip rolls x0.4': {'kp': {0: .4, 4: .4}},
    'calib R hip pitch +3': {'calib': {5: 3.0}},
    'calib R hip pitch -3': {'calib': {5: -3.0}},
    'calib R knee +4': {'calib': {6: 4.0}},
    'calib R ankle +3': {'calib': {7: 3.0}},
}


def walk(task):
    import eval_line as EL
    import evalc as E
    env = E._env13()
    base = env.env
    cond = CONDS[task['cond_name']]
    if not hasattr(env, '_cs_wrapped'):
        orig_reset, orig_step = env.reset, env.step

        def reset(*a, **k):
            o, i = orig_reset(*a, **k)
            c = env._cs_cond
            for j, f in c.get('kp', {}).items():
                base.servo.kp[j] = base.servo.kp[j] * f
            for j, v in c.get('calib', {}).items():
                base.servo.joint_offset[j] = base.servo.joint_offset[j] + math.radians(v)
            env._cs_rec = []
            return o, i

        def step(a):
            out = orig_step(a)
            d = base.data
            load = base.foot_forces() / max(float(base.weight), 1e-6)
            env._cs_rec.append((float(base.episode.t), d.xpos[base.foot_bodies][:, :2].copy(), np.asarray(load, float).copy(),
                                np.asarray(base.episode.target, float)[[0, 4]].copy(), (d.qpos[base.qpos_idx] - base.servo.joint_offset)[[0, 4]].copy()))
            return out
        env.reset, env.step = reset, step
        env._cs_wrapped = True
    env._cs_cond = cond
    t2 = {k: v for k, v in task.items() if k != 'cond_name'}
    row = EL.walk(t2)
    M = E.Meter.last
    t, x, y, h = (np.asarray(M.T[k]) for k in ('t', 'x', 'y', 'h'))
    sel = t > 2.0
    travel = math.degrees(math.atan(np.polyfit(x[sel], y[sel], 1)[0])) if sel.sum() > 50 and np.ptp(x[sel]) > 0.05 else None
    nose = float(np.mean(h[sel])) if sel.sum() else None
    f0 = M.fwd
    lat = np.array([-f0[1], f0[0]])
    R = env._cs_rec
    tt = np.array([r[0] for r in R]) - R[0][0]
    xy = np.array([r[1] for r in R]) - M.xy0            # (n, 2 feet, 2)
    ld = np.array([r[2] for r in R])
    foot = {}
    for f in (0, 1):
        prints, air = [], False
        for k in range(len(R)):
            if ld[k, f] < 0.05:
                air = True
            elif air and ld[k, f] > 0.3:
                air = False
                if tt[k] > 2.0:
                    prints.append((float(xy[k, f] @ f0), float(xy[k, f] @ lat)))
        P = np.array(prints)
        ang = math.degrees(math.atan(np.polyfit(P[:, 0], P[:, 1], 1)[0])) if len(P) >= 4 and np.ptp(P[:, 0]) > 0.05 else None
        steps = [math.degrees(math.atan2(P[i + 1, 1] - P[i, 1], P[i + 1, 0] - P[i, 0])) for i in range(len(P) - 1) if P[i + 1, 0] - P[i, 0] > 0.01]
        foot['LR'[f]] = {'n': len(P), 'line_deg': ang, 'step_deg_median': float(np.median(steps)) if steps else None}
    s2 = tt > 2.0
    tg = np.degrees(np.array([r[3] for r in R]))[s2]
    qm = np.degrees(np.array([r[4] for r in R]))[s2]
    swing = [float(np.ptp(qm[:, i]) / max(np.ptp(tg[:, i]), 1e-6)) for i in (0, 1)] if s2.sum() > 10 else [None, None]
    return {'cond': task['cond_name'], 'seed': task['seed'], 'completed': row['completed'], 'stop': row['stop'], 'travel_deg': travel,
            'nose_deg': nose, 'crab_deg': (travel - nose) if travel is not None and nose is not None else None, 'foot': foot,
            'hiproll_swing_reached': swing, 'label': task.get('label'), 'above13_s': (row.get('above_s') or {}).get('adj_13'),
            'speed_mps': row.get('speed_mps'), 'lat_end_cm': 100 * row['lat_end_m'], 'dist_m': row['dist_m']}


def med(v):
    v = [a for a in v if a is not None]
    return float(np.median(v)) if v else float('nan')


def main():
    T = [{'label': 'tilt', 'zip': ZIP, 'family': 'v13', 'seed': L.SEEDS['HELD'] + i, 'surface': 'parquet', 'placement': 'v7_cad', 'cond': 'nominal',
          'set': 'X', 'mass': '1.839', 'cond_name': c} for c in CONDS for i in range(N)]
    out = []
    with mp.get_context('spawn').Pool(10, maxtasksperchild=20) as p:
        for r in p.imap_unordered(walk, T, chunksize=1):
            out.append(r)
    (HERE / 'results_crab_sweep.json').write_text(json.dumps(out, indent=1, default=float))
    print(f"{'condition':24s} {'done':>5} {'travel':>7} {'nose':>6} {'crab':>6} {'L line':>7} {'R line':>7} {'L step':>7} {'R step':>7} {'hip-roll swing L/R':>19}")
    for c in CONDS:
        R = [r for r in out if r['cond'] == c]
        print(f"{c:24s} {sum(r['completed'] for r in R):>2}/{len(R):<2} {med([r['travel_deg'] for r in R]):+7.1f} {med([r['nose_deg'] for r in R]):+6.1f} "
              f"{med([r['crab_deg'] for r in R]):+6.1f} {med([r['foot']['L']['line_deg'] for r in R]):+7.1f} {med([r['foot']['R']['line_deg'] for r in R]):+7.1f} "
              f"{med([r['foot']['L']['step_deg_median'] for r in R]):+7.1f} {med([r['foot']['R']['step_deg_median'] for r in R]):+7.1f} "
              f"{med([r['hiproll_swing_reached'][0] for r in R]):9.2f} / {med([r['hiproll_swing_reached'][1] for r in R]):.2f}")
    print('abs crab median per condition:', {c: round(med([abs(r['crab_deg']) for r in out if r['cond'] == c and r['crab_deg'] is not None]), 1) for c in CONDS})


if __name__ == '__main__':
    main()
