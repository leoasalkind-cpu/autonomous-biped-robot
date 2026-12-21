#!/usr/bin/env python3
"""Pitch in BOTH frames (SIMULATION ONLY): noise-free walks of any checkpoint in the speedster training env (measure mode: no reward
applied; the Pi floor tilt rule and the Pi's protective checks still end the walk). The harness (eval_v66) reports the TRUE body pitch;
the robot's own "10 deg" is its IMU reading, and the sim randomises the IMU mounting per walk (sd ~1.45 deg). This reports both:
    true = gravity_robot() + 3.2 + cal_train        imu = domain.imu_tilt @ gravity_robot() + 3.2 + cal_train
Surfaces: the V60 mix (rug / friction 4-10) and the harness parquet (mu 0.40-0.50). Seeds 80900000+ (not used by windows or finals).
    frames_check.py --tag w3 [--n-mix 24 --n-par 8] [--workers 3] [--stem name=path ...] [--parent]
-> results/frames_<tag>.json + a printed table."""
import argparse
import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))


def one(job):
    stem, seed, p_par = job
    import speed as S
    import common132  # noqa: F401
    from stable_baselines3 import PPO
    cfg = dict(S.read_cfg('v80'), P_PARQUET=p_par)
    m = PPO.load(stem + '.zip', device='cpu')
    mon = S.make_env(S.cfg_d(), 'v80', 0, seed, S.gait_ref(), measure=True, cfg_override=cfg)()
    obs, _ = mon.reset(seed=seed)
    done, info = False, {}
    while not done:
        a, _ = m.predict(obs, deterministic=True)
        obs, _, te, tr, info = mon.step(a)
        done = te or tr
    ln = info.get('line') or {}
    sp = ln.get('speed') or {}
    lv = sp.get('level')
    surf = 'parquet' if lv == '0' else ('rug' if lv == 'rug' else 'fric')
    stop = ln.get('stop') or ''
    return {'stem': stem, 'seed': seed, 'surf': surf, 'stop': stop, 'completed': (not stop) or stop == 'ended', 'v_ss': sp.get('v_ss'),
            'p_true': sp.get('pitch_mean'), 'in_true': sp.get('in_band'), 'p_imu': sp.get('pitch_mean_imu'), 'in_imu': sp.get('in_band_imu'),
            'lift': sp.get('lift_mean')}


def summ(R):
    if not R:
        return None
    f = lambda k: [r[k] for r in R if r.get(k) is not None]  # noqa: E731
    mean = lambda v: float(np.mean(v)) if v else None  # noqa: E731
    return {'n': len(R), 'completed': float(np.mean([r['completed'] for r in R])), 'v_ss_cm_s': (mean(f('v_ss')) or 0) * 100,
            'p_true': mean(f('p_true')), 'in_true': mean(f('in_true')), 'between_true': float(np.std(f('p_true'))) if f('p_true') else None,
            'p_imu': mean(f('p_imu')), 'in_imu': mean(f('in_imu')), 'between_imu': float(np.std(f('p_imu'))) if f('p_imu') else None,
            'stops': {s: sum(1 for r in R if r['stop'] == s) for s in sorted({r['stop'] for r in R if r['stop'] and r['stop'] != 'ended'})}}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--tag', required=True)
    ap.add_argument('--n-mix', type=int, default=24)
    ap.add_argument('--n-par', type=int, default=8)
    ap.add_argument('--workers', type=int, default=3)
    ap.add_argument('--seed', type=int, default=80900000)
    ap.add_argument('--stem', action='append', default=[])
    ap.add_argument('--parent', action='store_true')
    a = ap.parse_args()
    import speed as S
    models = dict(s.split('=', 1) for s in a.stem)
    if not models:
        for arm in ('v80', 'v100'):
            sf = S.RUNS / arm / 'train_state.json'
            if sf.exists():
                for seg in reversed(json.loads(sf.read_text())['segments']):
                    if seg.get('last_ckpt'):
                        models[f'{arm.upper()} {seg["last_ckpt"]}'] = str(S.RUNS / arm / 'checkpoints' / seg['last_ckpt'])
                        break
    if a.parent:
        models['V60.2 (parent)'] = str(S.START)
    jobs = [(st, a.seed + i, 0.0) for st in models.values() for i in range(a.n_mix)]
    jobs += [(st, a.seed + 5000 + i, 1.0) for st in models.values() for i in range(a.n_par)]
    t0 = time.time()
    with ProcessPoolExecutor(a.workers) as ex:
        R = list(ex.map(one, jobs))
    out = {'at': time.strftime('%Y-%m-%d %H:%M:%S'), 'secs': time.time() - t0, 'models': models, 'res': {}}
    for nm, st in models.items():
        rr = [r for r in R if r['stem'] == st]
        out['res'][nm] = {'all': summ(rr), **{s: summ([r for r in rr if r['surf'] == s]) for s in ('rug', 'fric', 'parquet')}}
    (HERE / 'results' / f'frames_{a.tag}.json').write_text(json.dumps(out, indent=1, default=float))
    g = lambda v, d=2: '-' if v is None else f'{v:.{d}f}'  # noqa: E731
    for nm, D in out['res'].items():
        for s in ('all', 'rug', 'fric', 'parquet'):
            x = D[s]
            if x:
                print(f"{nm:28s} {s:8s} n {x['n']:2d} comp {g(x['completed'])} v {g(x['v_ss_cm_s'], 1)} | true {g(x['p_true'])} in {g(x['in_true'])} "
                      f"betw {g(x['between_true'])} | imu {g(x['p_imu'])} in {g(x['in_imu'])} betw {g(x['between_imu'])} | stops {x['stops']}", flush=True)


if __name__ == '__main__':
    main()
