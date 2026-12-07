#!/usr/bin/env python3
"""V14 preflight (SIMULATION ONLY). Writes results/{calibration,push_probe,servo_delay,preflight}.json.
    PYTHONDONTWRITEBYTECODE=1 .venv/bin/python experiments/walk_v14/v14/preflight14.py [--workers 9]
1 parents      zip sha256 == config14 (both lanes)
2 calibration  each lane's parent on REF seeds (10 x 2 cover placements x low/normal grips, 15 s profile, 1.76 kg, no disturbance): steady speed,
               travel, step gap, forward pitch (p75 = its natural lean -> balance pitch_free), balance failures by reason
3 reference    the UNCHANGED CL clearance walker on the same episodes: per-foot median toe peak on completed forward steps (Lane A's target)
4 push probe   both parents, PROBE seeds, v7_cad, normal grip, forward kicks at 4 gait phases x a magnitude ladder -> balance-failure rate per
               magnitude; M1 = smallest magnitude failing >= 15 %, M2 = smallest failing >= 50 % (pooled parents); training range [0.5 M1, 1.25 M2]
5 servo delay  simulated command -> feedback delay per joint, measured exactly as on the Pi (command at its tick time vs each feedback reading at
               its own timestamp, best-fit lag) on a nominal 15 s walk; compared with the physical 70-90 ms. No delay is added.
6 smoke        each lane's training env (scorer = the lane's R14) runs one full episode with its parent; every V14 term is reported
"""
import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common14 as C14  # noqa: E402
import eval14 as E14  # noqa: E402

MAGS = [0.1, 0.2, 0.3, 0.4, 0.55, 0.7, 0.85, 1.0, 1.2]


def check(res, name, ok, detail):
    res['checks'][name] = {'ok': bool(ok), **detail}
    print(f"[{'PASS' if ok else 'FAIL'}] {name}: {json.dumps(detail, default=float)[:700]}", flush=True)


def servo_delay(cfg, cal):
    from stable_baselines3 import PPO
    from env_v14 import V14Env
    lane = 'A_straight'
    env = V14Env(C14.cfg_d_for(cfg, lane, cal, training=False, scorer_lane=None))
    C14.push_state(env)
    pol = PPO.load(str(C14.parent_stem(cfg, lane)) + '.zip', device='cpu')
    env.set_eval('v7_cad', C14.eval_kg(cfg), 'pi', 0.9)
    env.set_push(None)
    obs, _ = env.reset(seed=cfg['eval']['seeds']['CHECK'])
    e = env.env
    cmd_t, cmd_q, fb = [], [], [[] for _ in range(8)]
    while True:
        a = pol.predict(obs[None], deterministic=True)[0][0]
        t_cmd = float(e.data.time)
        obs, _, term, trunc, _ = env.step(a)
        if env._m.get('ret') is not None:
            break
        cmd_t.append(t_cmd)
        cmd_q.append(np.asarray(e.episode.target_buf[-1], float).copy())
        for j in range(8):
            if not fb[j] or fb[j][-1][0] != float(e.fb_t[j]):
                fb[j].append((float(e.fb_t[j]), float(e.fb_q[j])))
        if term or trunc:
            break
    cmd_t, cmd_q = np.array(cmd_t), np.array(cmd_q)
    names = ['L hip roll', 'L hip pitch', 'L knee', 'L ankle', 'R hip roll', 'R hip pitch', 'R knee', 'R ankle']
    out = {}
    for j in range(8):
        F = np.array(fb[j])
        F = F[F[:, 0] > cmd_t[0] + 0.5]
        best = (None, 1e9)
        for lag_ms in range(0, 205, 5):
            c = np.interp(F[:, 0] - lag_ms / 1000.0, cmd_t, cmd_q[:, j])
            r = float(np.sqrt(np.mean((F[:, 1] - c) ** 2)))
            if r < best[1]:
                best = (lag_ms, r)
        out[names[j]] = {'delay_ms': best[0], 'rms_deg_at_delay': math.degrees(best[1]), 'feedback_samples': int(len(F))}
    hw = {k: e.rb.get(k) for k in ('dead_ms', 'reads_per_tick', 'compute_ms', 'extrap_cap_s', 'slow_every')} if hasattr(e, 'rb') else {}
    sv = e.servo
    hw.update({'action_delay_steps': int(getattr(sv, 'action_delay', -1)), 'obs_delay_steps': int(getattr(sv, 'obs_delay', -1))})
    return out, hw


def smoke(cfg, cal, lane):
    from stable_baselines3 import PPO
    from env_v14 import V14Env
    env = V14Env(C14.cfg_d_for(cfg, lane, cal, training=True, scorer_lane=lane))
    C14.push_state(env)
    pol = PPO.load(str(C14.parent_stem(cfg, lane)) + '.zip', device='cpu')
    obs, _ = env.reset(seed=cfg['eval']['seeds']['CHECK'] + 1)
    R, n = 0.0, 0
    while True:
        a = pol.predict(obs[None], deterministic=True)[0][0]
        obs, r, term, trunc, info = env.step(a)
        R += r
        n += 1
        if term or trunc:
            break
    v = info['v9']
    return {'ticks': n, 'return': R, 'stop': v.get('stop'), 'kicks': v.get('kicks'), 'pitch_free_deg': v.get('pitch_free_deg'), 'travel_m': v.get('travel_m'),
            **{k: v[k] for k in v if str(k).startswith(('r14_', 'r13_pay', 'r13_pen'))}}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--workers', type=int, default=9)
    a = ap.parse_args()
    cfg = C14.load_config()
    res = {'built': time.strftime('%Y-%m-%dT%H:%M:%S'), 'checks': {}}
    t0 = time.time()
    # 1 parents
    for lane in C14.LANES:
        h = C14.sha(str(C14.parent_stem(cfg, lane)) + '.zip')
        check(res, f'1_parent_{lane}', h == cfg['lanes'][lane]['zip_sha256'], {'zip_sha256': h})
    pool = E14.pool(a.workers)
    # 2 + 3 calibration and reference (scorer env with no calibration yet: lane terms off; measurements only)
    pols = {f'PARENT_{ln}': (str(C14.parent_stem(cfg, ln)) + '.zip', ln) for ln in C14.LANES}
    rows = E14.evaluate(E14.tasks(pols, E14.GRIPS, E14.seeds(cfg, 'REF', 10), 15.0, cfg, set_name='ref'), pool)
    cal = {'built': res['built'], 'seed_block': cfg['eval']['seeds']['REF'], 'conditions': '1.76 kg, v7_shell + v7_cad, low + normal grips, 15 s profile, no disturbance',
           'lanes': {}}
    for ln in C14.LANES:
        R = [r for r in rows if r['name'] == f'PARENT_{ln}']
        pv = [p for r in R for (t, p) in r['pitch_trace'] if t >= 2.5]
        vss = [r['v_ss'] for r in R if np.isfinite(r['v_ss'])]
        gaps = [r['gap_weak_mm'] for r in R if r['gap_weak_mm'] > 0]
        cal['lanes'][ln] = {'v_ss': float(np.mean(vss)), 'v_ss_0p025': float(np.mean(vss)), 'travel_m': float(np.mean([r['travel_m'] for r in R])),
                            'gap_median_m': float(np.median(gaps)) / 1000 if gaps else 0.015, 'pitch_p50_deg': float(np.percentile(pv, 50)),
                            'pitch_p75_deg': float(np.percentile(pv, 75)), 'pitch_p95_deg': float(np.percentile(pv, 95)), 'pitch_max_deg': float(np.max([r['pitch_max_deg'] for r in R])),
                            'n': len(R), 'counts': E14.counts(R), 'toe_med_completed_mm_L': float(np.median([r['toe_med_completed_mm_L'] for r in R])),
                            'toe_med_completed_mm_R': float(np.median([r['toe_med_completed_mm_R'] for r in R]))}
    RB = [r for r in rows if r['name'] == 'PARENT_B_clearance']
    cal['reference_clearance'] = {'walker': cfg['lanes']['B_clearance']['label'], 'zip_sha256': cfg['lanes']['B_clearance']['zip_sha256'], 'episodes': len(RB),
                                  'toe_med_completed_mm_L': float(np.median([r['toe_med_completed_mm_L'] for r in RB])),
                                  'toe_med_completed_mm_R': float(np.median([r['toe_med_completed_mm_R'] for r in RB]))}
    for ln in C14.LANES:
        c = cal['lanes'][ln]
        check(res, f'2_calibration_{ln}', c['v_ss'] > 0.02 and c['n'] == 40,
              {k: c[k] for k in ('v_ss', 'travel_m', 'pitch_p50_deg', 'pitch_p75_deg', 'pitch_p95_deg', 'pitch_max_deg', 'toe_med_completed_mm_L', 'toe_med_completed_mm_R')}
              | {'balance_fail': c['counts']['balance_fail'], 'stops': c['counts']['stops_by_reason'], 'pitch_free_used_deg': C14.pitch_free(cfg, cal, ln)})
    rc = cal['reference_clearance']
    check(res, '3_reference_clearance', rc['toe_med_completed_mm_L'] > 5 and rc['toe_med_completed_mm_R'] > 5, rc)
    # 4 push probe
    ph = cfg['eval']['robust_phases']
    conds = {f'fwd_{m:.2f}_ph{p:.2f}': [{'phase': p, 'mag': m, 't_min': cfg['eval']['robust_t_min_s']}] for m in MAGS for p in ph}
    prows = E14.evaluate(E14.tasks(pols, ('normal',), E14.seeds(cfg, 'PROBE', 4), 15.0, cfg, placements=[('v7_cad', C14.eval_kg(cfg))], pushes=conds, set_name='probe'), pool)
    tab = {}
    for m in MAGS:
        for ln in C14.LANES + ('pooled',):
            R = [r for r in prows if r['cond'].startswith(f'fwd_{m:.2f}_') and (ln == 'pooled' or r['name'] == f'PARENT_{ln}')]
            tab.setdefault(f'{m:.2f}', {})[ln] = {'n': len(R), 'balance_fail_rate': float(np.mean([r['balance_fail'] for r in R])),
                                                   'kicked': int(sum(1 for r in R if r['kicks']))}
    rate = lambda m: tab[f'{m:.2f}']['pooled']['balance_fail_rate']   # noqa: E731
    M1 = next((m for m in MAGS if rate(m) >= 0.15), MAGS[-2])
    M2 = next((m for m in MAGS if m > M1 and rate(m) >= 0.5), MAGS[-1])
    cal['push'] = {'M1': M1, 'M2': M2, 'train_mag_rad_s': [round(0.5 * M1, 3), round(1.25 * M2, 3)], 'probe_table': tab,
                   'rule': 'M1 = smallest forward kick with pooled parent balance-failure >= 15 %; M2 = smallest larger kick >= 50 %; train U(0.5 M1, 1.25 M2)'}
    (C14.RESULTS / 'push_probe.json').write_text(json.dumps(cal['push'], indent=1) + '\n')
    check(res, '4_push_probe', all(t['pooled']['kicked'] == t['pooled']['n'] for t in tab.values()),
          {'M1': M1, 'M2': M2, 'train_range': cal['push']['train_mag_rad_s'], 'pooled_rates': {k: round(v['pooled']['balance_fail_rate'], 2) for k, v in tab.items()}})
    (C14.RESULTS / 'calibration.json').write_text(json.dumps(cal, indent=1, default=float) + '\n')
    pool.close()
    # 5 servo delay
    d, hw = servo_delay(cfg, cal)
    lags = [v['delay_ms'] for v in d.values()]
    sd = {'sim_per_joint': d, 'sim_hardware_model': hw, 'physical_2026_12_04_ms': [70, 90],
          'covers_physical': bool(min(lags) <= 90 and max(lags) >= 70), 'note': 'no delay added in V14 (the existing hardware model is used once)'}
    (C14.RESULTS / 'servo_delay.json').write_text(json.dumps(sd, indent=1, default=float) + '\n')
    check(res, '5_servo_delay', True, {'sim_delay_ms_range': [min(lags), max(lags)], 'physical_ms': [70, 90], 'covers_physical': sd['covers_physical'], 'hw': hw})
    # 6 smoke
    for ln in C14.LANES:
        s = smoke(cfg, cal, ln)
        check(res, f'6_smoke_{ln}', s['ticks'] > 100 and np.isfinite(s['return']), s)
    res['ok'] = all(c['ok'] for c in res['checks'].values())
    res['minutes'] = round((time.time() - t0) / 60, 1)
    (C14.RESULTS / 'preflight.json').write_text(json.dumps(res, indent=1, default=float) + '\n')
    print(f"PREFLIGHT {'PASSED' if res['ok'] else 'FAILED'} in {res['minutes']} min", flush=True)


if __name__ == '__main__':
    main()
