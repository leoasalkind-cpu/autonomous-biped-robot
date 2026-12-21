#!/usr/bin/env python3
"""SIMULATION ONLY (12-17 20:45, final V124 wrap-up): standing starts for V124 / V124b / V124c checkpoints on the real-servo settings
(servo speed x 0.62-0.85, bus dead time 40-95 ms, measured bus 'A'), each checkpoint at its own trained top speed (state v_top).
Same seeds for every checkpoint. Per episode: completed / stop / time, distance, end speed (last 2 s), peak speed, time to 0.9 x top,
pitch / roll / body-rotation rms, green-line metrics (sideways offset at 1 / 2 / 3 m and at the end, drift per metre, nose at the end),
speed-estimate error (self pace).
    eval_v124.py --stems <stem> [<stem> ...] --pace time|self [--n 24] [--weak 0|1] [--accel 0.06,0.15] [--tag name] [--procs 10]
Writes results/eval/<tag>.json (all episodes) and prints one summary line per checkpoint."""
import argparse
import json
import math
import multiprocessing as mp
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
SEED0 = 12_000_000


def run_chunk(task):
    stem, pace, weak, accel, seeds = task
    sys.path.insert(0, str(HERE))
    import imit124 as J
    import speed  # noqa: F401
    import common132  # noqa: F401
    import common13  # noqa: F401
    from stable_baselines3 import PPO
    from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize
    m = PPO.load(stem + '.zip', device='cpu', custom_objects={'learning_rate': 1e-4, 'lr_schedule': lambda _: 1e-4, 'clip_range': lambda _: 0.2})
    vn = VecNormalize.load(stem + '_vecnormalize.pkl', DummyVecEnv([J.make_env(0, 1)]))
    vn.training = False
    st = json.loads(Path(stem + '_state.json').read_text())
    v_top = float(st.get('v_top', 0.45))
    out = []
    for seed in seeds:
        mon = J.make_env(0, seed, v_top=v_top)()
        e = mon.env
        e.set_cfg({'p_ramp': 1.0, 'p_weak_r': float(weak), 'pace': pace, 'p_pace_time': 0.0, 'accel': list(accel)})
        obs, _ = mon.reset(seed=seed)
        h = e.command.heading_target
        fwd, lat = np.array([math.cos(h), math.sin(h)]), np.array([-math.sin(h), math.cos(h)])
        x0 = e.data.qpos[0:2].copy()
        P, H, PR = [], [], []
        done = False
        while not done:
            a, _ = m.predict(vn.normalize_obs(obs[None])[0], deterministic=True)
            obs, r, te, tr, info = mon.step(a)
            done = te or tr
            d = e.data.qpos[0:2] - x0
            P.append((float(d @ fwd), float(d @ lat)))
            H.append(math.degrees(float(e.heading_error())))
        P, H = np.array(P), np.array(H)
        im = info['imit']
        o = {'stem': Path(stem).name, 'seed': seed, 'pace': pace, 'weak': weak, 'v_top': v_top, 'stop': im['stop'],
             'completed': im['stop'] is None, 'len_s': len(P) * e.dt, 'dist_m': float(P[-1, 0]), 'v_end': im.get('v_end'),
             'v_peak': im.get('v_peak'), 't_reach_s': im.get('t_reach_s'), 'pitch_rms_deg': im.get('pitch_rms_deg'),
             'roll_rms_deg': im.get('roll_rms_deg'), 'w_rms': im.get('w_rms'), 'pose_rms_deg': im.get('pose_rms_deg'),
             'est_err_rms': im.get('est_err_rms'), 'y_end_cm': 100 * float(P[-1, 1])}
        for xm in (1.0, 2.0, 3.0):
            k = int(np.argmax(P[:, 0] >= xm)) if np.any(P[:, 0] >= xm) else None
            o[f'y_at_{int(xm)}m_cm'] = 100 * float(P[k, 1]) if k else None
        o['drift_cm_per_m'] = 100 * float(P[-1, 1]) / max(float(P[-1, 0]), 0.3)
        o['nose_end_deg'] = float(np.mean(H[-25:]))
        out.append(o)
    return out


def summary(R):
    F = [r for r in R if r['completed']]
    med = lambda k, rr: float(np.median([abs(r[k]) for r in rr if r.get(k) is not None])) if any(r.get(k) is not None for r in rr) else float('nan')   # noqa: E731
    mean = lambda k, rr: float(np.mean([r[k] for r in rr if r.get(k) is not None])) if any(r.get(k) is not None for r in rr) else float('nan')   # noqa: E731
    early = sum(1 for r in R if not r['completed'] and r['len_s'] < 2.0)
    return {'stem': R[0]['stem'], 'pace': R[0]['pace'], 'weak': R[0]['weak'], 'v_top': R[0]['v_top'], 'n': len(R), 'full': len(F),
            'full_share': len(F) / len(R), 'falls_first_2s': early, 'dist_full_m': mean('dist_m', F), 'v_end': mean('v_end', F),
            'v_peak': mean('v_peak', R), 't_reach_med_s': med('t_reach_s', R), 'reached': sum(r['t_reach_s'] is not None for r in R),
            'pitch_rms_deg': mean('pitch_rms_deg', F), 'roll_rms_deg': mean('roll_rms_deg', F), 'w_rms': mean('w_rms', F),
            'drift_med_cm_per_m': med('drift_cm_per_m', F), 'y2m_med_cm': med('y_at_2m_cm', F), 'yend_med_cm': med('y_end_cm', F),
            'yend_max_cm': max([abs(r['y_end_cm']) for r in F], default=float('nan')), 'nose_end_med_deg': med('nose_end_deg', F),
            'est_err_rms': mean('est_err_rms', R)}


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--stems', nargs='+', required=True)
    ap.add_argument('--pace', default='time')
    ap.add_argument('--n', type=int, default=24)
    ap.add_argument('--weak', type=int, default=0)
    ap.add_argument('--accel', default='0.06,0.15')
    ap.add_argument('--tag', default=None)
    ap.add_argument('--procs', type=int, default=10)
    ap.add_argument('--chunk', type=int, default=6)
    a = ap.parse_args()
    accel = [float(x) for x in a.accel.split(',')]
    seeds = [SEED0 + 101 * k for k in range(a.n)]
    tasks = [(s, a.pace, a.weak, accel, seeds[i:i + a.chunk]) for s in a.stems for i in range(0, a.n, a.chunk)]
    t0 = time.time()
    with mp.get_context('spawn').Pool(a.procs) as p:
        res = p.map(run_chunk, tasks, chunksize=1)
    R = [o for chunk in res for o in chunk]
    by = {}
    for o in R:
        by.setdefault(o['stem'], []).append(o)
    S = [summary(v) for v in by.values()]
    tag = a.tag or f"eval_{a.pace}_w{a.weak}_{int(time.time())}"
    (HERE / 'results' / 'eval').mkdir(parents=True, exist_ok=True)
    (HERE / 'results' / 'eval' / f'{tag}.json').write_text(json.dumps({'pace': a.pace, 'weak': a.weak, 'accel': accel, 'n': a.n, 'seeds': seeds,
                                                                        'summary': S, 'episodes': R}, indent=1, default=float))
    print(f'{tag}: {len(R)} episodes in {(time.time() - t0) / 60:.1f} min (pace {a.pace}, weak {a.weak}, timed accel {accel})')
    for s in S:
        print(f"{s['stem']:>20} top {s['v_top']:.2f} | full {s['full']:2d}/{s['n']} (first-2s falls {s['falls_first_2s']}) | dist {s['dist_full_m']:.2f} m | "
              f"v_end {s['v_end']:.3f} | 0.9top {s['reached']}/{s['n']} @ {s['t_reach_med_s']:.1f} s | pitch {s['pitch_rms_deg']:.1f} roll {s['roll_rms_deg']:.1f} "
              f"w {s['w_rms']:.2f} | drift {s['drift_med_cm_per_m']:.1f} cm/m y2m {s['y2m_med_cm']:.1f} yend {s['yend_med_cm']:.1f}/{s['yend_max_cm']:.1f} cm"
              + (f" | est err {s['est_err_rms']:.3f}" if a.pace == 'self' else ''))
