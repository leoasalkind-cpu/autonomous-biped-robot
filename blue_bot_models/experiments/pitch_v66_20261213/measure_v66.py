#!/usr/bin/env python3
"""V66 baseline (SIMULATION ONLY): the original V60.2 g1_2162k, deterministic, in the V66 training env (Pi bus A) with every V66 term
computed but NOT applied (measure mode). 16 walks on simulated rug + 16 on friction 4-10 (the training surface mix, separately).
Per steady tick (command ramp complete, t >= 3 s) and per step:
  * lambda_pitch = median over walks of the mean POSITIVE V13 walking reward per tick (progress + grip + straight + steps)
  * per surface class (rug / hard) and per foot: median per-step lift (V62 definition), median sole apex (actual foot-to-ground
    clearance), median swing duration -> the clearance references; L/R lift asymmetry
  * f_steps = touchdowns per second (both feet) -> lambda_clear = lambda_pitch x 50 / f_steps
  * drag ticks / s, flight ticks / s, V60.2's forward pitch in this env, and what V60.2 itself would pay under the V66 terms
-> results/baseline_v66.json"""
import json
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))


def one(args):
    seed, surf = args
    import torch as th
    th.set_num_threads(1)
    import v66 as V
    import common132  # noqa: F401
    from stable_baselines3 import PPO
    V.V60.P_RUG = 1.0 if surf == 'rug' else 0.0
    mon = V.make_env(V.cfg_d(), 'v66_1_band_8_12', 0, seed, V.gait_ref(), lam=0.0, lamc=0.0, measure=True)()
    m = PPO.load(str(V.START) + '.zip', device='cpu')
    o, _ = mon.reset(seed=seed)
    n = 0
    while True:
        a, _ = m.predict(o, deterministic=True)
        o, r, term, trunc, info = mon.step(a)
        n += 1
        if term or trunc:
            break
    ln = info.get('line') or {}
    q = ln.get('v66') or {}
    return {'seed': seed, 'surf': surf, 'surface_class': q.get('surface'), 't': 0.02 * n, 'stop': ln.get('stop'), 'dist_m': ln.get('dist_m'),
            'pos_per_tick': q.get('pos_per_tick'), 'steps': q.get('steps') or [], 'drag_ticks': q.get('drag_ticks'), 'flight_ticks': q.get('flight_ticks'),
            'x': q.get('x') or [], 'pitch_mean': q.get('pitch_mean'), 'pitch_std': q.get('pitch_std')}


def main():
    import multiprocessing as mp
    T = [(63900000 + i, 'rug') for i in range(16)] + [(63910000 + i, 'hard') for i in range(16)]
    t0 = time.time()
    with mp.get_context('spawn').Pool(10, maxtasksperchild=4) as p:
        R = p.map(one, T, chunksize=1)
    print(f'{len(R)} walks in {time.time() - t0:.0f} s', flush=True)
    import v66 as V
    (HERE / 'results' / 'baseline_steps_v66.json').write_text(json.dumps([{k: r[k] for k in ('seed', 'surf', 'surface_class', 't', 'steps', 'x')} for r in R]))
    lam = float(np.median([r['pos_per_tick'] for r in R if r['pos_per_tick'] is not None]))
    ref, asym, f_s, rate = {}, {}, [], {}
    for cl in ('rug', 'hard'):
        X = [r for r in R if r['surface_class'] == cl]
        S = [s for r in X for s in r['steps'] if s[4] >= 3.0]
        ref[cl] = []
        for lg in (0, 1):
            li = np.array([s[1] for s in S if s[0] == lg])
            ap = np.array([s[2] for s in S if s[0] == lg])
            ai = np.array([s[3] for s in S if s[0] == lg])
            ref[cl].append({'lift_mean': float(li.mean()), 'lift_median': float(np.median(li)), 'lift_p10': float(np.percentile(li, 10)),
                            'lift_p25': float(np.percentile(li, 25)), 'lift_max': float(li.max()), 'lift_std': float(li.std()),
                            'apex_mean': float(ap.mean()), 'apex_median': float(np.median(ap)), 'apex_p10': float(np.percentile(ap, 10)),
                            'apex_p25': float(np.percentile(ap, 25)), 'apex_max': float(ap.max()), 'air_mean': float(ai.mean()), 'n': int(len(li))})
        asym[cl] = abs(ref[cl][0]['lift_mean'] - ref[cl][1]['lift_mean'])
        for r in X:
            f_s.append(len([s for s in r['steps'] if s[4] >= 3.0]) / max(r['t'] - 3.0, 1e-6))
        dur = sum(max(r['t'] - 0.5, 1e-6) for r in X)
        rate[cl] = {'drag_ticks_per_s': sum(r['drag_ticks'] or 0 for r in X) / dur, 'flight_ticks_per_s': sum(r['flight_ticks'] or 0 for r in X) / dur,
                    'drag_share': sum(r['drag_ticks'] or 0 for r in X) / (dur * 50.0)}
    f_steps = float(np.median(f_s))
    lamc = lam * 50.0 / f_steps
    rug_mean = float(np.mean(np.concatenate([np.asarray(r['x']) for r in R if r['x'] and r['surface_class'] == 'rug'])))
    cal = V.PHYS_REF - rug_mean
    cost = {}                                            # replay V60.2's own steps through the V66 tracker: what V60.2 itself would pay
    for cl in ('rug', 'hard'):
        X = [r for r in R if r['surface_class'] == cl]
        tot = np.zeros(4)
        ticks = 0
        dd = []
        for r in X:
            trk = V.ClearTracker(ref, asym, lamc)
            for s_ in r['steps']:
                c1, c2, c3, c4, d, _ = trk.touchdown(s_[0], s_[1], s_[2], s_[3], cl)
                tot += (c1, c2, c3, c4)
                dd.append(d)
            ticks += int(r['t'] / 0.02)
        xs = np.concatenate([np.asarray(r['x']) for r in X if r['x']]) + cal
        cost[cl] = {'clear_per_tick': float(tot[0] / ticks), 'premature_per_tick': float(tot[1] / ticks), 'high_per_tick': float(tot[2] / ticks),
                    'asym_per_tick': float(tot[3] / ticks), 'deficit_mm_mean': float(np.mean(dd)), 'deficit_share_gt_0p5mm': float(np.mean(np.asarray(dd) > 0.5)),
                    'pitch_mean_robot_eq': float(xs.mean()),
                    'pitch_per_tick_T10': float(np.mean([V.pitch_penalty(x, 10.0, lam) for x in xs])),
                    'pitch_per_tick_T11': float(np.mean([V.pitch_penalty(x, 11.0, lam) for x in xs]))}
    X = np.concatenate([np.asarray(r['x']) for r in R if r['x']])
    out = {'cal_train': cal, 'cal_rule': f'robot-equivalent pitch = sim pitch + 3.2 + cal_train; V60.2 rug mean in this env {rug_mean:.2f} -> {V.PHYS_REF:g} (physical)',
           'lambda_pitch': lam, 'lambda_clear': lamc, 'f_steps': f_steps, 'ref': ref, 'asym': asym, 'rates': rate, 'v60_2_cost_per_tick': cost,
           'v60_2_pitch_sim_plus_3p2': {'mean': float(np.mean(X)), 'median': float(np.median(X)), 'std': float(np.std(X)),
                                        'p5_p95': [float(np.percentile(X, 5)), float(np.percentile(X, 95))], 'rug_mean': rug_mean,
                                        'hard_mean': float(np.mean(np.concatenate([np.asarray(r['x']) for r in R if r['x'] and r['surface_class'] == 'hard'])))},
           'scale_check': {'pitch': {f'{d:g} deg off': V.pitch_penalty(10.0 + d, 10.0, lam) for d in (0.5, 1, 2, 3, 4)},
                           'clearance_per_step': {f'{d:g} mm low (running mean)': lamc * d * d for d in (0.5, 1, 2, 3)}},
           'units': 'pitch deg (math.degrees of the body-frame gravity angle + 3.2); lift / apex mm; air ticks of 20 ms',
           'walks': [{k: r[k] for k in ('seed', 'surf', 'surface_class', 't', 'stop', 'dist_m', 'pos_per_tick', 'pitch_mean', 'pitch_std', 'drag_ticks', 'flight_ticks')}
                     | {'n_steps': len(r['steps'])} for r in R]}
    (HERE / 'results').mkdir(exist_ok=True)
    (HERE / 'results' / 'baseline_v66.json').write_text(json.dumps(out, indent=1))
    print(json.dumps({k: v for k, v in out.items() if k != 'walks'}, indent=1))


if __name__ == '__main__':
    main()
