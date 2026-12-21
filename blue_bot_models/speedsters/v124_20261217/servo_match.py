#!/usr/bin/env python3
"""SIMULATION ONLY (12-17): does the simulator's servo response match the real robot's V122 wire runs?
Same estimator as the Pi launcher (latency_estimate: delay that best aligns commanded vs measured per joint; |cmd - meas| p50 / p95).
Real (4 runs 12:10-12:11): hip pitch 105-110 ms, knee 115-130 ms, ankle 80-90 ms, hip roll 70-85 ms; |cmd - meas| p50 ~10, p95 ~45 deg;
measured joint speed p99 4.0-4.5 rad/s.  Variants: servo no-load speed x k, dead time range.
    servo_match.py"""
import json
import math
import multiprocessing as mp
import os
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
V120 = HERE.parent / 'v120_20261217'
os.environ.setdefault('V120_EXPERT', str(V120 / 'results' / 'expert_v120_A7_run_45cms.json'))
os.environ.setdefault('V120_KNEE_HI_DEG', '85')
os.environ.setdefault('V120_J_SOFT_DEG', '6.0')
NAMES = ['L_roll', 'L_hip', 'L_knee', 'L_ankle', 'R_roll', 'R_hip', 'R_knee', 'R_ankle']
VARIANTS = {'sim_now': (1.0, None), 'speed_x0.8': (0.8, None), 'speed_x0.7': (0.7, None), 'dead_60_110': (1.0, (60.0, 110.0)),
            'x0.8_dead_60_110': (0.8, (60.0, 110.0)), 'x0.7_dead_60_110': (0.7, (60.0, 110.0))}


def run(job):
    name, seed = job
    k, dead = VARIANTS[name]
    sys.path.insert(0, str(V120)); sys.path.insert(0, str(V120.parent))
    import imit120 as I
    import student_video_v120 as SV
    m, vn, st = SV.load_policy(str(V120 / 'runs' / 'v122' / 'checkpoints' / 'v122_52000k'))
    mon = I.make_env(0, seed, rsi=False)()
    e = mon.env
    if dead is not None:
        e.rb['dead_ms'] = dead
    obs, _ = mon.reset(seed=seed)
    e.servo.speed = e.servo.speed * k
    e.set_limits(1e9, None)
    e.command.phase = 0.05
    obs = e.observe()
    T = []
    done = False
    while not done:
        a, _ = m.predict(vn.normalize_obs(obs[None])[0], deterministic=True)
        obs, r, te, tr, info = mon.step(a)
        done = te or tr
        T.append({'tc': float(e.data.time), 'qc': e.episode.target_buf[-1].copy(), 'tm': e.fb_t.copy(), 'qm': e.fb_q.copy()})
    if len(T) < 60:
        return None
    tc = np.array([t['tc'] for t in T]); qc = np.array([t['qc'] for t in T])
    out = {'len_s': len(T) * 0.02, 'stop': info.get('imit', {}).get('stop')}
    d = {}
    for i in range(8):
        tm = np.array([t['tm'][i] for t in T]); qm = np.array([t['qm'][i] for t in T])
        tm, idx = np.unique(tm, return_index=True); qm = qm[idx]
        if np.ptp(qc[:, i]) < math.radians(2):
            continue
        best = min(range(0, 201, 5), key=lambda L: float(np.mean((np.interp(tm - L / 1000, tc, qc[:, i]) - qm) ** 2)))
        d[NAMES[i]] = best
    out['delay'] = d
    qm_at = np.array([t['qm'] for t in T])
    out['err'] = np.degrees(np.abs(qc - qm_at)).ravel().tolist()
    sp = []
    for i in (1, 2, 5, 6):
        tm = np.array([t['tm'][i] for t in T]); qm = np.array([t['qm'][i] for t in T])
        tm, idx = np.unique(tm, return_index=True); qm = qm[idx]
        sp.append(float(np.percentile(np.abs(np.diff(qm) / np.maximum(np.diff(tm), 1e-3)), 99)))
    out['speed_p99'] = sp
    return name, out


if __name__ == '__main__':
    jobs = [(n, 6_100_000 + 7 * s) for n in VARIANTS for s in range(6)]
    with mp.get_context('spawn').Pool(6) as p:
        R = [r for r in p.map(run, jobs) if r]
    res = {}
    for n in VARIANTS:
        rr = [o for nn, o in R if nn == n and o['len_s'] >= 2.0]
        if not rr:
            print(n, 'no runs >= 2 s'); continue
        dl = {j: float(np.median([o['delay'][j] for o in rr if j in o['delay']])) for j in NAMES if any(j in o['delay'] for o in rr)}
        err = np.concatenate([o['err'] for o in rr])
        res[n] = {'runs': len(rr), 'delay_ms_median': dl, 'cmd_meas_p50': float(np.percentile(err, 50)), 'cmd_meas_p95': float(np.percentile(err, 95)),
                  'speed_p99_hip_knee': np.round(np.median([o['speed_p99'] for o in rr], 0), 2).tolist(), 'mean_len_s': float(np.mean([o['len_s'] for o in rr]))}
        print(f"{n:18s} runs {len(rr)} len {res[n]['mean_len_s']:.1f} s | delay hip {dl.get('L_hip')}/{dl.get('R_hip')} knee {dl.get('L_knee')}/{dl.get('R_knee')} "
              f"ankle {dl.get('L_ankle')} roll {dl.get('L_roll')} | |cmd-meas| p50 {res[n]['cmd_meas_p50']:.1f} p95 {res[n]['cmd_meas_p95']:.1f} | speed p99 {res[n]['speed_p99_hip_knee']}", flush=True)
    (HERE / 'results' / 'servo_match.json').write_text(json.dumps(res, indent=1))
    print('REAL: delay hip 105-110 knee 115-130 ankle 80-90 roll 70-85 | |cmd-meas| p50 ~10 p95 ~45 | speed p99 4.0-4.5')
