#!/usr/bin/env python3
"""SIMULATION ONLY (12-17 22:20, V125/V126): = speedsters/v124_20261217/eval_v124.py on imit125 (same seeds 12_000_000 + 101 k, same
real-servo settings, each checkpoint at its own trained top speed), plus: --mu (fixed floor friction, friction-study contact: condim 4 +
torsion; default = V124's random 0.5-1.2), --vtop (override the checkpoint's top speed), and per episode impact max / p99, airborne share
while the reference expects flight, the stop reason; summary adds stops by reason and flight share.
12-18 15:5x (V126 review): --gov own (default) runs each checkpoint's speed plan with the governor settings it was TRAINED with
(gov_lead, gov_a_max, gov_d_max, est_tau from cfg_hist.cfg_at for runs logged here, else the run's reward_cfg.json, else imit124 CFG) -
the settings its Pi export uses. Before this, every evaluation used the imit124 default lead 0.06 (v125_stable from 15.0M and all V126
trained at 0.03, v125_run60 from 14.9M at 0.10). --gov default reproduces the old behaviour. The lead used is stored per checkpoint.
    eval_v125.py --stems <stem> ... --pace self|time [--n 96] [--weak 0|1] [--mu 2.0] [--gov own|default] [--tag name] [--procs 10]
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
    import imit125 as J
    import cfg_hist
    stem = Path(stem).resolve()
    run_dir = stem.parent.parent
    run = run_dir.name
    cfg, src = None, None
    if (HERE / 'logs' / f'train_{run}.log').exists():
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


def run_chunk(task):
    stem, pace, weak, accel, seeds, mu, vtop, gov = task
    sys.path.insert(0, str(HERE))
    import imit125 as J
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
        e.set_cfg({'p_ramp': 1.0, 'p_weak_r': float(weak), 'pace': pace, 'p_pace_time': 0.0, 'accel': list(accel), 'fric_mu': mu,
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
             'gov_lead': gov.get('gov_lead', 0.06), 'gov_src': gov.get('src', 'imit124 CFG default (--gov default)')}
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
            'both_off_share': mean('both_off_share', F), 'v_end_med': med('v_end', F), 'gov_lead': R[0].get('gov_lead'), 'gov_src': R[0].get('gov_src')}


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
    a = ap.parse_args()
    accel = [float(x) for x in a.accel.split(',')]
    seeds = [SEED0 + 101 * k for k in range(a.n)]
    G = {s: (trained_gov(s) if a.gov == 'own' else {}) for s in a.stems}
    tasks = [(s, a.pace, a.weak, accel, seeds[i:i + a.chunk], a.mu, a.vtop, G[s]) for s in a.stems for i in range(0, a.n, a.chunk)]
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
                                                                        'mu': a.mu, 'vtop': a.vtop, 'gov': a.gov, 'gov_per_stem': G, 'summary': S,
                                                                        'episodes': R}, indent=1, default=float))
    lines = [f'{tag}: {len(R)} episodes in {(time.time() - t0) / 60:.1f} min (pace {a.pace}, weak {a.weak}, mu {a.mu or "0.5-1.2"}, timed accel {accel}, gov {a.gov})']
    for s in S:
        lines.append(f"{s['stem']:>24} top {s['v_top']:.2f} lead {s['gov_lead']:.2f} | full {s['full']:3d}/{s['n']} (first-2s {s['falls_first_2s']}) {s['stops']} | dist {s['dist_full_m']:.2f} m | "
                     f"v_end {s['v_end']:.3f} | pitch {s['pitch_rms_deg']:.1f} roll {s['roll_rms_deg']:.1f} | drift {s['drift_med_cm_per_m']:.1f} cm/m "
                     f"y2m {s['y2m_med_cm']:.1f} | impact max {s['imp_max_med_bw']:.2f} bw | airborne {s['both_off_share']:.3f} flight-hit {s['flight_hit_share']:.3f}")
    print('\n'.join(lines))
    (HERE / 'results' / 'eval' / f'{tag}.txt').write_text('\n'.join(lines) + '\n')
