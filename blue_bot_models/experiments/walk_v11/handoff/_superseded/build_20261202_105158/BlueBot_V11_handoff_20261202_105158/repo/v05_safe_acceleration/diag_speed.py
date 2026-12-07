#!/usr/bin/env python3
"""V05 speed-capability probe (EVALUATION ONLY - no training, no policy change). Evidence for the V05 speed targets.

  1 reference kinematics: Goal V2's SteppingReference (the gait V04-A walks) at command v: stride, step length, swing-foot
    forward speed, and the peak joint-speed demand of the reference itself vs the servo's no-load speed (5.8 rad/s).
  2 zero-shot closed loop: V04-A 500K and Goal V2 at walking targets 0.05 / 0.065 / 0.08 / 0.10 m/s (same 5 s ramps) on
    V05_PROBE seeds (new, used for nothing else): unsafe, 3 BW stops, hard landings, double support, actuator saturation,
    peak joint speed / torque ratios, cruise speed tracking, 1 m success and time.

    .venv/bin/python v05_safe_acceleration/diag_speed.py [--n 8] [--workers 10]
Writes v05_safe_acceleration/results/diag_speed.json (+ prints the tables).
"""
import argparse
import json
import math
import multiprocessing as mp
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import v05_eval as V  # noqa: E402

V04A = V.ROOT / 'runs_v2' / 'v04_A_v2' / 'checkpoints' / 'checkpoint_500k'
TARGETS = (0.05, 0.065, 0.08, 0.10)
CELLS = ['m_shell', 'm_cad', 'com_back15', 'stiff_slow', 'fric_low', 'lean_fwd', 'slow_only']
KEYS = ['unsafe_goal', 'unsafe_stiff_slow', 'unsafe_early', 'unsafe_late', 'broke_rate', 'hard25_per_td', 'peak_p99_bw', 'ds_med_ms', 'ds_lt30_frac',
        'cruise_mps', 'cruise_ratio', 'step_len_mm', 'cadence_steps_s', 'sat_frac', 'speed_ratio_p99', 'tau_ratio_p99', 'reached_1m', 'time_to_1m_s',
        'avg_speed_mps', 'su_stop', 'slip_mm_s']


def reference_kinematics():
    import ss_eval as E
    from blue_bot_rl import robot as R
    env, _, _ = E._make(dict(ref='v2', mass=E.SHELL, case='randomized', task='goal', seed=1, seconds=5, stress=None))
    p = env.reference.p
    m = env.model
    sole = [next(g for g in gs if 'sole' in m.geom(g).name) for gs in env.foot_geoms]
    f0 = env.root_rot()[:, 0]
    half = [float(m.geom_size[g][int(np.argmax(np.abs(env.data.geom_xmat[g].reshape(3, 3).T @ f0)))]) for g in sole]
    out = {'period_s': p.period, 'swing_frac': p.swing_frac, 'cadence_steps_s': 2.0 / p.period, 'sole_length_mm': 2000 * half[0],
           'no_load_speed_rad_s': R.NO_LOAD_SPEED, 'stall_torque_nm': R.STALL_TORQUE, 'per_v': {}}
    dt = 0.002
    for v in (0.0,) + TARGETS:
        ph = np.arange(0, 1, dt / p.period)
        q = np.array([env._ref_targets(x, speed=v, t=1e9, amplitude=1.0) for x in ph])
        qd = np.abs(np.diff(np.vstack([q, q[:1]]), axis=0)) / dt
        stride = p.speed_gain * v * (1 - p.swing_frac) * p.period
        out['per_v'][V.tkey(v)] = {'stride_mm': 1000 * stride, 'step_len_mm': 1000 * v * p.period / 2,
                                   'swing_foot_fwd_mps': stride / (p.swing_frac * p.period) + v if v else 0.0,
                                   'ref_joint_speed_peak_rad_s': float(qd.max()), 'ref_joint_speed_peak_ratio': float(qd.max() / R.NO_LOAD_SPEED),
                                   'ref_joint_speed_peak_by_joint': [round(float(x), 3) for x in qd.max(axis=0)],
                                   'step_over_sole_len': (1000 * v * p.period / 2) / (2000 * half[0])}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--n', type=int, default=8)
    ap.add_argument('--workers', type=int, default=10)
    ap.add_argument('--out', default=str(HERE / 'results' / 'diag_speed.json'))
    a = ap.parse_args()
    t0 = time.time()
    kin = reference_kinematics()
    print('reference (Goal V2 gait):', json.dumps({k: v for k, v in kin.items() if k != 'per_v'}))
    for k, v in kin['per_v'].items():
        print(f"  v {k}: stride {v['stride_mm']:.1f} mm, step {v['step_len_mm']:.1f} mm ({100 * v['step_over_sole_len']:.0f} % of sole), "
              f"swing foot {v['swing_foot_fwd_mps']:.3f} m/s, ref joint speed peak {v['ref_joint_speed_peak_rad_s']:.2f} rad/s "
              f"({100 * v['ref_joint_speed_peak_ratio']:.0f} % of no-load)")
    pols = {'V04-A_500k': ((str(V04A) + '.zip', str(V04A) + '_vecnormalize.pkl'), 'v2'), 'goal_v2': V.W.BASELINES['goal_v2'][:2]}
    seeds = V.seed_set('V05_PROBE', a.n)
    pool = mp.get_context('spawn').Pool(a.workers)
    try:
        R = V.evaluate(pols, seeds, pool, targets=TARGETS, cells=CELLS)
    finally:
        pool.close(); pool.join()
    S = V.summarize(R)
    res = {'n_per_cell': a.n, 'cells': CELLS, 'targets': TARGETS, 'seed_set': 'V05_PROBE', 'reference': kin,
           'summary': {t: {n: {k: s.get(k, float('nan')) for k in KEYS} | {'cells': {c: {'unsafe': s['cells'][c]['unsafe'], 'hard25_per_td': s['cells'][c]['hard25_per_td']}
                                                                                for c in s['cells']}} for n, s in St.items()} for t, St in S.items()},
           'paired_vs_base': {}, 'minutes': (time.time() - t0) / 60}
    b = V.tkey(0.05)
    for t in R:
        for n in pols:
            res['paired_vs_base'][f'{n} {t} - {b}'] = {k: V.paired_cross(R[t], n, R[b], n, k) for k in ('unsafe', 'hard25', 'broke')}
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(res, indent=1, default=float))
    for n in pols:
        print(f'\n{n} (zero-shot, {len(CELLS)} cells x {a.n} seeds)')
        print('metric'.ljust(18) + ''.join(t.rjust(9) for t in S))
        for k in KEYS:
            print(k.ljust(18) + ''.join(f"{S[t][n].get(k, float('nan')):9.3f}" for t in S))
        for t in R:
            d = res['paired_vs_base'][f'{n} {t} - {b}']['unsafe']
            print(f'  unsafe {t} - {b}: {d["mean"]:+.3f} [{d["lo"]:+.3f}, {d["hi"]:+.3f}]')
    print(f"\n-> {a.out} ({res['minutes']:.1f} min)")


if __name__ == '__main__':
    main()
