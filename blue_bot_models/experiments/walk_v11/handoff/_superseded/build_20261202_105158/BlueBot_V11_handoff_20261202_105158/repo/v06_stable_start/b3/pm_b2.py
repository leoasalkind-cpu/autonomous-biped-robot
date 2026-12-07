#!/usr/bin/env python3
"""V06-B2 postmortem (EVALUATION ONLY - no training). Fresh seeds V06B3_PM (8.0M+, never used before).

    .venv/bin/python v06_stable_start/b3/pm_b2.py --n-legacy 16 --n-robot 10
Part E  official evaluator (a2_eval -> v06_eval -> v05_eval -> v04_eval -> ss_eval): V06-A2 400K and V06-B2 100K / 200K / 300K /
        350K at commands 0.065 / 0.070 / 0.075 m/s, legacy start (full 32 s, n-legacy seeds x 12 goal cells) and robot start (32 s,
        n-robot seeds x 12 goal cells, unstandable starts excluded). Extra per-episode touchdown detail from the V04 touchdown
        monitor: descent speed before contact, double support, share of touchdowns where the trailing foot releases < 30 ms,
        peak forces, air time.
Part R  residual / joint traces at 0.070 (nominal, m_shell, stiff_slow; 12 s): the cruising residual rho per joint group, V05-A's
        action, joint angles during cruise (6-12 s) - what the residual actually does.
Writes v06_stable_start/results/pm_b2.json and pm_b2.md.
"""
import argparse
import json
import math
import multiprocessing as mp
import os
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
V6 = HERE.parent
for p in (str(V6), str(V6 / 'a2'), str(V6 / 'b'), str(HERE)):
    if p not in sys.path:
        sys.path.insert(0, p)
import v06_common as C  # noqa: E402
import v06_startup as S  # noqa: E402
import a2_eval as AE  # noqa: E402
import b_common as B  # noqa: E402

ROOT = V6.parent
RUN = ROOT / 'runs_v2' / 'v06_B2_speed' / 'checkpoints'
C.SEEDS['V06B3_PM'] = 8_000_000
CKS = ['checkpoint_100k', 'checkpoint_200k', 'checkpoint_300k', 'checkpoint_350k']
SPEEDS = (0.065, 0.070, 0.075)


def pols(v):
    out = {f'v06a2@{v:.3f}': (B.b_spec(None), 'v2', v)}
    for ck in CKS:
        out[f'{ck[11:]}@{v:.3f}'] = (B.b_spec(RUN / f'{ck}.zip'), 'v2', v)
    return out


def run_episode(task):
    row = AE.run_episode(task)
    W = AE.VV.W
    ev = list(W._LAST.get('ev', []))
    vz = np.array([-e['vz_mm_s'] for e in ev if np.isfinite(e.get('vz_mm_s', float('nan')))], float)
    ds = [e['ds_ms'] for e in ev]
    row['td_vz_med'] = float(np.median(vz)) if vz.size else float('nan')
    row['td_vz_p90'] = float(np.percentile(vz, 90)) if vz.size else float('nan')
    row['td_fast_frac'] = float(np.mean(vz > 350.0)) if vz.size else float('nan')
    row['td_release_lt30'] = float(np.mean([d is not None and d < 30.0 for d in ds])) if ds else float('nan')
    row['td_ds_long_frac'] = float(np.mean([d is None for d in ds])) if ds else float('nan')
    row['td_air_med'] = float(np.median([e['air_ms'] for e in ev])) if ev else float('nan')
    row['td_peak_p95'] = float(np.percentile([e['peak_bw'] for e in ev], 95)) if ev else float('nan')
    return row


def evaluate(policies, seeds, pool, start):
    tasks = []
    for n, (pol, ref, v) in policies.items():
        for c in seeds:
            case, mass, stress, kind = AE.VV.CELLS[c]
            for s in seeds[c]:
                tasks.append(dict(tag=n, policy=pol, ref=ref, arch='base', case=case, mass=mass, stress=stress, task=kind, seed=s, cell=c,
                                  target=1.0, vmax=float(v), start=start, seconds=32.0))
    rows = pool.map(run_episode, tasks, chunksize=1)
    return {n: {c: sorted([r for r in rows if r['tag'] == n and r['cell'] == c], key=lambda r: r['seed']) for c in seeds} for n in policies}


def trace(task):
    try:
        os.nice(5)
    except OSError:
        pass
    from blue_bot_rl.v2 import gait_lab as G
    env, obs, cfg_d = C.make(dict(ref='v2', cell=task['cell'], seed=task['seed'], seconds=13.0, start='robot', target=0.070))
    env._max_steps = int(round(13.0 / env.dt))
    spec = B.b_spec(task['ck']) if task['ck'] else B.b_spec(None)
    model, vn = B.load_b(spec, G.load_policy, cfg_d, lambda: env.episode.t)
    R = {'t': [], 'rho': [], 'a_base': [], 'q': []}
    while True:
        a = model.predict(vn.normalize_obs(obs[None]))[0][0]
        lt = model.last
        obs, _, term, trunc, info = env.step(a)
        R['t'].append(env.episode.t); R['rho'].append(lt['rho'].tolist()); R['a_base'].append(lt['a_base'].tolist())
        R['q'].append(np.degrees(env.data.qpos[env.qpos_idx] - env.servo.joint_offset - env.home_joint).tolist())
        if term or trunc or env.episode.t >= 12.0:
            break
    t = np.array(R['t']); k = (t >= 6.0) & (t <= 12.0)
    rho, ab, q = np.array(R['rho']), np.array(R['a_base']), np.array(R['q'])
    if k.sum() < 50:
        return {'ck': task['ck'], 'cell': task['cell'], 'ok': False}
    g = {'hip_pitch': [1, 5], 'knee': [2, 6], 'ankle': [3, 7], 'hip_roll': [0, 4]}
    return {'ck': task['ck'], 'cell': task['cell'], 'ok': True,
            'rho_mean': {n: float(rho[k][:, i].mean()) for n, i in g.items()}, 'rho_abs': {n: float(np.abs(rho[k][:, i]).mean()) for n, i in g.items()},
            'rho_corr_abase': {n: float(np.corrcoef(rho[k][:, i].ravel(), ab[k][:, i].ravel())[0, 1]) for n, i in g.items()},
            'q_range': {n: float(np.mean([np.ptp(q[k][:, j]) for j in i])) for n, i in g.items()},
            'q_mean': {n: float(q[k][:, i].mean()) for n, i in g.items()}}


def ci(x):
    x = np.asarray([v for v in x if np.isfinite(v)], float)
    if x.size < 2:
        return (float('nan'), float('nan'), float('nan'), int(x.size))
    h = 1.96 * x.std(ddof=1) / math.sqrt(x.size)
    return (float(x.mean()), float(x.mean() - h), float(x.mean() + h), int(x.size))


def paired(ra, rb, key, cells=None):
    d = []
    for c in (cells or ra):
        A, Bm = {r['seed']: r for r in ra[c]}, {r['seed']: r for r in rb[c]}
        d += [float(A[s][key]) - float(Bm[s][key]) for s in A if s in Bm and np.isfinite(A[s][key]) and np.isfinite(Bm[s][key])]
    return ci(d)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--n-legacy', type=int, default=16)
    ap.add_argument('--n-robot', type=int, default=10)
    ap.add_argument('--workers', type=int, default=8)
    a = ap.parse_args()
    pool = mp.get_context('spawn').Pool(a.workers)
    t0 = time.time()
    res, summ = {}, {}
    for v in SPEEDS:
        P_ = pols(v)
        for start, n in (('legacy', a.n_legacy), ('robot', a.n_robot)):
            seeds = AE.seed_set('V06B3_PM', n, AE.VV.GOAL_CELLS, offset=0 if start == 'legacy' else 500)
            r = evaluate(P_, seeds, pool, start)
            if start == 'robot':
                r, _ = AE.VV.standable_only(r)
            res[(v, start)] = r
            S_ = AE.summarize(r, {k: v for k in P_})
            for k in P_:
                rows = [x for c in r[k] for x in r[k][c]]
                for key in ('td_vz_med', 'td_vz_p90', 'td_fast_frac', 'td_release_lt30', 'td_ds_long_frac', 'td_air_med', 'td_peak_p95'):
                    S_[k][key] = float(np.nanmean([x[key] for x in rows]))
            summ[f'{v:.3f}|{start}'] = {k: {x: y for x, y in s.items() if x != 'cells'} for k, s in S_.items()}
            print(f'{v:.3f} {start} done {time.time() - t0:.0f}s', flush=True)
    # paired vs V06-A2 at the same command
    pair = {}
    for (v, start), r in res.items():
        base = r[f'v06a2@{v:.3f}']
        for ck in CKS:
            k = f'{ck[11:]}@{v:.3f}'
            for key in ('unsafe', 'cruise_mps', 'hard25', 'broke', 'late', 'step_len_mm', 'cadence_steps_s', 'td_vz_med', 'td_release_lt30', 'ds_med_ms', 'reached_1m',
                        'time_to_1m_s', 'st_surge_mm_06', 'ho_rate_p_peak'):
                for rr in (r[k], base):
                    for rows in rr.values():
                        for x in rows:
                            x['late'] = float(x['unsafe'] > 0 and x.get('su_back_stop', 0) + x.get('su_fwd_stop', 0) == 0)
                pair[f'{v:.3f}|{start}|{k}|{key}'] = paired(r[k], base, key)
            pair[f'{v:.3f}|{start}|{k}|unsafe_stiffslow'] = paired(r[k], base, 'unsafe', [c for c in AE.VV.STIFFSLOW_CELLS if c in r[k]])
    # residual traces
    tasks = [dict(ck=str(RUN / f'{ck}.zip') if ck else None, cell=c, seed=8_090_000 + i) for ck in [None] + CKS for c in ('nominal', 'm_shell', 'stiff_slow') for i in range(4)]
    tr = pool.map(trace, tasks)
    pool.close(); pool.join()
    rsum = {}
    for ck in [None] + CKS:
        key = Path(ck).stem if ck else 'v06a2'
        T = [x for x in tr if (x['ck'] == (str(RUN / f'{ck}.zip') if ck else None)) and x['ok']]
        rsum[key] = {f: {g: float(np.mean([x[f][g] for x in T])) for g in ('hip_pitch', 'knee', 'ankle', 'hip_roll')} for f in ('rho_mean', 'rho_abs', 'rho_corr_abase', 'q_range', 'q_mean')} if T else {}
    out = {'summary': summ, 'paired_vs_v06a2_same_command': pair, 'residual': rsum, 'n_legacy': a.n_legacy, 'n_robot': a.n_robot, 'seconds': time.time() - t0}
    (V6 / 'results' / 'pm_b2.json').write_text(json.dumps(out, indent=1, default=float))
    print(f'done {time.time() - t0:.0f}s -> results/pm_b2.json')


if __name__ == '__main__':
    main()
