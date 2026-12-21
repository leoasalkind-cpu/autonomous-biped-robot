#!/usr/bin/env python3
"""V60 longitudinal-stability calibration (SIMULATION ONLY): the two parents, deterministic, 13 deg stop OFF (full walks, measurement only),
rug + friction 8, 8 walks each -> results/stab_sim_v60.json. Per walk after the first 2 s:
  pitch rate |w_y| (deg/s, torso angular velocity about its own lateral axis = the IMU gyro axis the Pi's pitch follows): p50 / p95 / max,
  raw and low-passed (EMA 0.05 s / 0.1 s: the sim's step impacts are sharper than the real IMU reading)
  forward speed of the torso low-passed (EMA 0.1 s) and its derivative = forward acceleration (m/s^2): p50 / p95 / max of |a|
  per gait cycle: mean speed and mean est pitch; cycle-to-cycle changes |dv| (m/s) and |dp| (deg); std over the walk
Real robot (12-12 floor logs, walk 1-10 s): v40 pitch rate p95 42 / max 86 deg/s, cycle-to-cycle pitch change 2.4 deg, cycle-mean std 3.2;
v41.2 41 / 71 deg/s, 1.6 deg, 2.2."""
import json
import math
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
EXP = HERE.parent
sys.path.insert(0, str(HERE))


def one(args):
    fam, seed, surf = args
    import torch as th
    th.set_num_threads(1)
    import v60 as V
    import common132  # noqa: F401
    import common13 as C13
    from stable_baselines3 import PPO
    V5 = V.V5
    V5.L.C3.install_1839()
    V5.TILT['limit_deg'] = 99.0
    arm = 'v60_2_pitch_8_13' if fam == 'v50_8' else 'v60_5_pitch_8_13'
    B = V.ARMS[arm]
    if fam == 'v50_8':
        env = V5._cls()(V5.cfg_d(), 8, V.gait_ref(arm), False)
    else:
        env = V5._cls()(V5.L.cfg_d(30.0), 8, None, False)
        W, HW = V.v41_W()
        env.mode, env.W, env.hw = 'foot', W, HW
    if surf == 'rug':
        env.force_surface = V.rug_spec(np.random.default_rng(seed))
        env.lvl = 'rug'
        V5_level = V5.level
        V5.level = lambda i: env.force_surface                            # V50.reset re-applies level(lvl): keep the rug for this walk
    env.rank = 0
    C13.push_state(env)
    m = PPO.load(B['start'] + '.zip', device='cpu')
    o, _ = env.reset(seed=seed)
    e = env.env
    fwd = env.K['fwd']
    vf, vprev, rows, cyc, acc_p, acc_v = None, None, [], [], [], []
    w05, w10 = 0.0, 0.0
    ph_prev = None
    n = 0
    while True:
        a, _ = m.predict(o, deterministic=True)
        o, r, term, trunc, info = env.step(a)
        n += 1
        t = 0.02 * n
        v = float(e.data.qvel[0:2] @ fwd)
        vf = v if vf is None else vf + (0.02 / 0.1) * (v - vf)
        acc = 0.0 if vprev is None else (vf - vprev) / 0.02
        vprev = vf
        wsig = math.degrees(float(e.data.qvel[4]))
        w05 += (0.02 / 0.05) * (wsig - w05)
        w10 += (0.02 / 0.10) * (wsig - w10)
        wy = abs(wsig)
        pe = V5.tilt_est(e)[1]
        ph = float(e.phase()) % 1.0
        if t >= 2.0:
            rows.append((wy, abs(acc), pe, v, abs(w05), abs(w10)))
            acc_p.append(pe)
            acc_v.append(v)
        if ph_prev is not None and ph < ph_prev - 0.5 and acc_p:
            cyc.append((float(np.mean(acc_v)), float(np.mean(acc_p))))
            acc_p, acc_v = [], []
        ph_prev = ph
        if term or trunc:
            break
    R = np.asarray(rows) if rows else np.zeros((1, 6))
    C = np.asarray(cyc) if len(cyc) > 1 else None
    return {'fam': fam, 'surf': surf, 'seed': seed, 't': 0.02 * n, 'stop': (info.get('line') or {}).get('stop'),
            'w_p50': float(np.percentile(R[:, 0], 50)), 'w_p95': float(np.percentile(R[:, 0], 95)), 'w_max': float(R[:, 0].max()),
            'a_p50': float(np.percentile(R[:, 1], 50)), 'a_p95': float(np.percentile(R[:, 1], 95)), 'a_max': float(R[:, 1].max()),
            'v_mean': float(R[:, 3].mean()), 'pitch_mean': float(R[:, 2].mean()),
            'w05_p50': float(np.percentile(R[:, 4], 50)), 'w05_p95': float(np.percentile(R[:, 4], 95)), 'w05_max': float(R[:, 4].max()),
            'w10_p95': float(np.percentile(R[:, 5], 95)), 'w10_max': float(R[:, 5].max()),
            'dv_cyc': float(np.mean(np.abs(np.diff(C[:, 0])))) if C is not None else None, 'dp_cyc': float(np.mean(np.abs(np.diff(C[:, 1])))) if C is not None else None,
            'dv_cyc_p90': float(np.percentile(np.abs(np.diff(C[:, 0])), 90)) if C is not None else None,
            'dp_cyc_p90': float(np.percentile(np.abs(np.diff(C[:, 1])), 90)) if C is not None else None,
            'v_cyc_std': float(C[:, 0].std()) if C is not None else None, 'p_cyc_std': float(C[:, 1].std()) if C is not None else None,
            'v_cyc_mean': float(C[:, 0].mean()) if C is not None else None}


def main():
    import multiprocessing as mp
    T = [(f, 61000000 + 100 * i + j, s) for i, f in enumerate(('v50_8', 'v41p2')) for j, s in enumerate(['rug'] * 8 + ['fric8'] * 8)]
    t0 = time.time()
    with mp.get_context('spawn').Pool(10, maxtasksperchild=1) as p:
        R = p.map(one, T, chunksize=1)
    print(f'{len(R)} walks in {time.time() - t0:.0f} s')
    out = {}
    for f in ('v50_8', 'v41p2'):
        for s in ('rug', 'fric8'):
            X = [r for r in R if r['fam'] == f and r['surf'] == s and r['dv_cyc'] is not None]
            out[f'{f}|{s}'] = {k: float(np.median([r[k] for r in X])) for k in ('t', 'w_p50', 'w_p95', 'w_max', 'w05_p50', 'w05_p95', 'w05_max', 'w10_p95', 'w10_max', 'a_p50', 'a_p95', 'a_max', 'v_mean', 'pitch_mean',
                                                                                 'dv_cyc', 'dp_cyc', 'dv_cyc_p90', 'dp_cyc_p90', 'v_cyc_std', 'p_cyc_std', 'v_cyc_mean')}
            out[f'{f}|{s}']['n'] = len(X)
    (HERE / 'results' / 'stab_sim_v60.json').write_text(json.dumps({'summary': out, 'walks': R}, indent=1))
    for k, v in out.items():
        print(k, {kk: round(vv, 3) for kk, vv in v.items()})


if __name__ == '__main__':
    main()
