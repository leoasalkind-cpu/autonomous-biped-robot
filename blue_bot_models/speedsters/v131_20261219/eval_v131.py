#!/usr/bin/env python3
"""SIMULATION ONLY (V131 copy 12-19 21:15 of v130_20261219/eval_v130.py on imit131, plus --rug: a fixed floor contact for every episode:
  hard (nominal, default) | soft_mild (solref 0.03 s, solimp width 2 mm) | rug_soft (0.05 s, 4 mm) | rug_pile3 (0.05 s, 4 mm, 3 mm pile)
  | rug_thick (0.06 s, 6 mm, 6 mm pile) | JSON {"solref_t", "solimp_w", "margin"}; estimates in simulator units, see imit131.py).
V130 docstring: (V130 copy 12-19 16:50 of speedsters/v127_20261218/eval_v127.py on imit130; actor and physics as V127; --seed0 for fresh seeds). Origin (12-18 21:10, V127): = speedsters/v125_20261217/eval_v125.py (same seeds, real-servo settings, trained top speed and
trained governor settings per checkpoint, --mu fixed floor friction) on imit127, plus --pert: a FIXED disturbance protocol
(imit127 pert_fixed; no random disturbances, no level change; push angles from the episode seed, so the same for every checkpoint):
  --pert std   = push 0.6 (0.24 m/s) at 3 s, trip 0.7 (0.56 bw) at 6 s, slip 1.0 / sag 1.0 (alternating by seed) at 9 s
                 (calibrated 12-18 21:20 on the parents, mu 1.5: single push 0.5 / 0.75 / 1.0 survived 71 / 49 / 27 %, trip 71 / 39-54 / 32-34 %,
                 slip and sag (old settings) 85-100 % -> results/eval/calib_*)
  --pert '[[t, kind, strength, angle_deg|null], ...]'
Summary adds disturbances survived (no stop within 2 s), per kind. Training logs looked up here and in v125_20261217/logs (cfg_hist).
    eval_v130.py --stems <stem> ... --pace self [--n 96] [--weak 0|1] [--mu 1.5] [--pert std] [--tag name] [--procs 10]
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
GOV_KEYS = ('gov_lead', 'gov_a_max', 'gov_d_max', 'est_tau')


def trained_gov(stem):
    """governor settings checkpoint `stem` was trained with, and where they came from"""
    sys.path.insert(0, str(HERE))
    import imit131 as J
    import importlib.util
    sp_ = importlib.util.spec_from_file_location('cfg_hist_v131', HERE / 'cfg_hist.py')   # V131's copy (searches v131, v130, v127, v125, v124 logs)
    cfg_hist = importlib.util.module_from_spec(sp_)
    sp_.loader.exec_module(cfg_hist)
    stem = Path(stem).resolve()
    run_dir = stem.parent.parent
    run = run_dir.name
    cfg, src = None, None
    if cfg_hist.log_of(run) is not None:
        steps = cfg_hist.steps_of(stem)
        try:
            cfg, src = cfg_hist.cfg_at(run, steps), f'cfg_hist {run} @ {steps}'
        except SystemExit:
            cfg = None
    if cfg is None and (run_dir / 'reward_cfg.json').exists():
        cfg, src = json.loads((run_dir / 'reward_cfg.json').read_text()), f'{run}/reward_cfg.json'
    if cfg is None:
        cfg, src = {}, 'imit124 CFG default'
    g = {k: float(cfg.get(k, J.CFG[k])) for k in GOV_KEYS}
    g['src'] = src + ('' if 'gov_lead' in cfg else ' (gov_lead = CFG default)')
    return g


STD = [[3.0, 'push', 0.6, None], [6.0, 'trip', 0.7, None]]
RUGS = {'hard': 'hard', 'soft_mild': {'solref_t': 0.03, 'solimp_w': 0.002, 'margin': 0.0},
        'rug_soft': {'solref_t': 0.05, 'solimp_w': 0.004, 'margin': 0.0}, 'rug_pile3': {'solref_t': 0.05, 'solimp_w': 0.004, 'margin': 0.003},
        'rug_thick': {'solref_t': 0.06, 'solimp_w': 0.006, 'margin': 0.006}}


def std_protocol(seed):
    """the standard test: push at 3 s, trip at 6 s, then slip or sag (alternating by seed) at 9 s"""
    return [list(x) for x in STD] + ([[9.0, 'slip', 1.0, None]] if (seed // 101) % 2 == 0 else [[9.0, 'sag', 1.0, None]])


def run_chunk(task):
    stem, pace, weak, accel, seeds, mu, vtop, gov, pert, rug = task
    sys.path.insert(0, str(HERE))
    import imit131 as J
    import speed  # noqa: F401
    import common132  # noqa: F401
    import common13  # noqa: F401
    from stable_baselines3 import PPO
    from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize
    m = PPO.load(stem + '.zip', device='cpu', custom_objects={'learning_rate': 1e-4, 'lr_schedule': lambda _: 1e-4, 'clip_range': lambda _: 0.2})
    vn = VecNormalize.load(stem + '_vecnormalize.pkl', DummyVecEnv([J.make_env(0, 1)]))
    vn.training = False
    st = json.loads(Path(stem + '_state.json').read_text())
    v_top = float(vtop) if vtop else float(st.get('v_top', 0.45))
    out = []
    for seed in seeds:
        mon = J.make_env(0, seed, v_top=v_top)()
        e = mon.env
        pf = None if not pert else (std_protocol(seed) if pert == 'std' else [list(x) for x in pert])
        e.set_cfg({'p_ramp': 1.0, 'p_weak_r': float(weak), 'pace': pace, 'p_pace_time': 0.0, 'accel': list(accel), 'fric_mu': mu,
                   'fric_mu_range': None, 'pert_p': 0.0, 'pert_fixed': pf, 'rug_fixed': rug, 'rug_p': 0.0,
                   **{k: gov[k] for k in GOV_KEYS if k in gov}})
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
             'est_err_rms': im.get('est_err_rms'), 'y_end_cm': 100 * float(P[-1, 1]), 'mu': mu, 'fric_mu': im.get('fric_mu'),
             'imp_max_bw': im.get('imp_max_bw'), 'imp_p99_bw': im.get('imp_p99_bw'), 'flight_hit_share': im.get('flight_hit_share'),
             'both_off_share': im.get('both_off_share'), 'psr_max': im.get('psr_max'), 'psr_p99': im.get('psr_p99'),
             'rug': rug, 'gov_lead': gov.get('gov_lead', 0.06), 'gov_src': gov.get('src', 'imit124 CFG default (--gov default)'),
             'pert_n': im.get('pert_n', 0), 'pert_ok': im.get('pert_ok', 0), 'pert_first_t': im.get('pert_first_t'),
             **{f'pert_{k}_n': im.get(f'pert_{k}_n', 0) for k in ('push', 'trip', 'slip', 'sag')},
             **{f'pert_{k}_ok': im.get(f'pert_{k}_ok', 0) for k in ('push', 'trip', 'slip', 'sag')}}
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
            'est_err_rms': mean('est_err_rms', R), 'mu': R[0].get('mu'),
            'stops': {k: sum(1 for r in R if r['stop'] == k) for k in sorted({str(r['stop']) for r in R if r['stop']})},
            'imp_max_med_bw': med('imp_max_bw', F), 'imp_p99_bw': mean('imp_p99_bw', F), 'flight_hit_share': mean('flight_hit_share', F),
            'both_off_share': mean('both_off_share', F), 'v_end_med': med('v_end', F), 'gov_lead': R[0].get('gov_lead'), 'gov_src': R[0].get('gov_src'),
            'pert_n': sum(r.get('pert_n', 0) for r in R), 'pert_ok': sum(r.get('pert_ok', 0) for r in R),
            **{f'pert_{k}': [sum(r.get(f'pert_{k}_ok', 0) for r in R), sum(r.get(f'pert_{k}_n', 0) for r in R)] for k in ('push', 'trip', 'slip', 'sag')}}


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
    ap.add_argument('--mu', type=float, default=None)
    ap.add_argument('--vtop', type=float, default=None)
    ap.add_argument('--gov', choices=('own', 'default'), default='own')
    ap.add_argument('--seed0', type=int, default=SEED0, help='first episode seed (default 12,000,000; 12-19 08:30: fresh seeds for re-tests)')
    ap.add_argument('--rug', default='hard', help='hard | soft_mild | rug_soft | rug_pile3 | rug_thick | JSON')
    ap.add_argument('--pert', default=None, help="'std' or a JSON list [[t, kind, strength, angle_deg|null], ...]")
    a = ap.parse_args()
    accel = [float(x) for x in a.accel.split(',')]
    seeds = [a.seed0 + 101 * k for k in range(a.n)]
    G = {s: (trained_gov(s) if a.gov == 'own' else {}) for s in a.stems}
    pert = None if not a.pert else ('std' if a.pert == 'std' else json.loads(a.pert))
    rug = RUGS[a.rug] if a.rug in RUGS else json.loads(a.rug)
    tasks = [(s, a.pace, a.weak, accel, seeds[i:i + a.chunk], a.mu, a.vtop, G[s], pert, rug) for s in a.stems for i in range(0, a.n, a.chunk)]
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
                                                                        'mu': a.mu, 'vtop': a.vtop, 'gov': a.gov, 'gov_per_stem': G, 'pert': a.pert, 'rug': a.rug, 'summary': S,
                                                                        'episodes': R}, indent=1, default=float))
    lines = [f'{tag}: {len(R)} episodes in {(time.time() - t0) / 60:.1f} min (pace {a.pace}, weak {a.weak}, mu {a.mu or "0.5-1.2"}, timed accel {accel}, gov {a.gov}, pert {a.pert}, rug {a.rug})']
    for s in S:
        lines.append(f"{s['stem']:>24} top {s['v_top']:.2f} lead {s['gov_lead']:.2f} | full {s['full']:3d}/{s['n']} (first-2s {s['falls_first_2s']}) {s['stops']} | dist {s['dist_full_m']:.2f} m | "
                     f"v_end {s['v_end']:.3f} | pitch {s['pitch_rms_deg']:.1f} roll {s['roll_rms_deg']:.1f} | drift {s['drift_med_cm_per_m']:.1f} cm/m "
                     f"y2m {s['y2m_med_cm']:.1f} | impact max {s['imp_max_med_bw']:.2f} bw"
                     + (f" | disturbances survived {s['pert_ok']}/{s['pert_n']} " + ' '.join(f"{k} {s['pert_' + k][0]}/{s['pert_' + k][1]}" for k in ('push', 'trip', 'slip', 'sag')) if s['pert_n'] else ''))
    print('\n'.join(lines))
    (HERE / 'results' / 'eval' / f'{tag}.txt').write_text('\n'.join(lines) + '\n')
