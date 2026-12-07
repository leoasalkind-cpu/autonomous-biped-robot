#!/usr/bin/env python3
"""V16 preflight (SIMULATION ONLY). Writes results/{parents_lift,calibration,feasibility,preflight}.json.
    PYTHONDONTWRITEBYTECODE=1 .venv/bin/python experiments/walk_v16/v16/preflight16.py [--workers 2]
1 parents      zip sha256 == config16 (both V14 checkpoints, unchanged)
2 parents_lift both UNCHANGED parents measured with the V16 ankle-lift definition on REF seeds (8 x 2 cover placements x low / normal grips, nominal 15 s):
               per foot mean ankle lift (primary), mean per-swing peak, toe clearance, swing duration, completed share -> the 3 cm decision
               (B_3cm is trained only if neither parent averages about 3 cm, config16 reference_3cm) + calibration (natural lean p75, steady speed, swing
               duration median, step gap)
3 feasibility  (a) STATIC kinematic bound: real geometry, joint limits, the existing action authority (+-0.25 rad residual around the reference), torso
               level: at each point of the scheduled swing the highest ankle centre above its flat-foot height; the mean of that profile over the swing
               is an upper bound on any swing-mean ankle lift with the existing joint limits (timing ignored).
               (b) DYNAMIC test with the existing timing and actuators: each parent walker + a scripted swing-leg lift synergy of size L (hip / knee raise
               the foot along the reference lift profile, ankle keeps the sole parallel), optionally timed ahead by the servo delay, clipped to the action
               limits, every protective stop on; FEAS seeds. The achieved mean ankle lift per foot (completed swings and all landed swings) is reported for
               every L; the 4 cm and 5 cm targets are tested explicitly and the best achieved value is reported if they fall short.
4 smoke        every active lane's training env (its scorer) runs one full episode with its parent; every V16 payment / cost is reported.
Disturbance sizes (M1 / M2 and the training range) are the V14 ones (same robot, same parents' families), recorded in calibration.json."""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common16 as C16  # noqa: E402
import eval16 as E16  # noqa: E402


def check(res, name, ok, detail):
    res['checks'][name] = {'ok': bool(ok), **detail}
    print(f"[{'PASS' if ok else 'FAIL'}] {name}: {json.dumps(detail, default=float)[:900]}", flush=True)


def provisional(cfg):
    """calibration used only to build envs before the real one exists (measurement scorer: nothing is paid)."""
    c14 = json.loads((C16.PKG / cfg['v14_calibration']).read_text())
    P = {k: {kk: vv for kk, vv in c14['lanes'][cfg['parents'][k]['v14lane']].items() if kk != 'counts'} for k in C16.PARENTS}
    for k in P:
        P[k].update({'swing_dur_med_s': 0.2, 'pitch_free_deg': 6.0})
    return {'parents': P, 'push': c14['push'], 'reference_clearance': c14['reference_clearance']}


def static_bound(cfg, cal):
    import mujoco
    import blue_bot_rl.v2.reference as REF
    from env_v16 import V16Env
    env = V16Env(C16.cfg_d_for(cfg, 'B', cal, training=False))
    C16.push_state(env)
    env.set_eval('v7_cad', C16.eval_kg(cfg), 'pi', 0.9)
    env.reset(seed=cfg['eval']['seeds']['CHECK'])
    e = env.env
    m, d = e.model, mujoco.MjData(e.model)
    corners = np.array([[sx, sy, sz] for sx in (-1, 1) for sy in (-1, 1) for sz in (-1, 1)], float)

    def pose(q):
        d.qpos[:] = m.qpos0
        d.qpos[3:7] = [1, 0, 0, 0]
        d.qpos[e.qpos_idx] = q + e.servo.joint_offset
        d.qpos[2] = 0.3
        mujoco.mj_kinematics(m, d)
        low = [min(float((d.geom_xpos[g] + (corners * m.geom_size[g]) @ d.geom_xmat[g].reshape(3, 3).T)[:, 2].min()) for g in e.foot_geoms[leg]) for leg in (0, 1)]
        ank = [float(d.xanchor[env._aj[leg]][2]) for leg in (0, 1)]
        return low, ank

    low0, ank0 = pose(np.asarray(e.home_joint if hasattr(e, 'home_joint') else e.reference.home, float))
    flat = [ank0[f] - low0[f] for f in (0, 1)]                      # ankle centre above its own sole with the foot flat (home crouch)
    rp = e.reference.p
    out = {'authority_rad': 0.25, 'swing_lift_mm': 0.0, 'ankle_above_sole_flat_mm': [round(1000 * x, 1) for x in flat], 'feet': {}}
    A = 0.25
    g = np.linspace(-A, A, 7)
    g5 = np.linspace(-A, A, 5)
    for f in (0, 1):
        ir, ip, ik, ia = REF.LEGS[f]
        jr, jp, jk, ja = REF.LEGS[1 - f]
        prof = []
        for u in np.linspace(0.0, 1.0, 11):
            ph = REF.SWING_CENTRE[f] + (u - 0.5) * rp.swing_frac
            q_ref = e.reference.targets(ph, speed=0.025, t=10.0, amplitude=1.0)
            best = (-1.0, None)
            for dh in g:                                               # swing hip pitch / knee / ankle + stance knee / hip pitch (stance ankle keeps the sole flat)
                for dk in g:
                    for da in g5:
                        for dks in g5:
                            for dhs in g5:
                                q = q_ref.copy()
                                q[ip] += dh
                                q[ik] += dk
                                q[ia] += da
                                q[jk] += dks
                                q[jp] += dhs
                                q[ja] -= dks + dhs
                                q = np.clip(q, e.joint_lo, e.joint_hi)
                                low, ank = pose(q)
                                h = ank[f] - low[1 - f] - flat[f]      # ankle centre above the floor (stance sole) minus its flat-foot height
                                if h > best[0]:
                                    best = (h, [round(float(np.degrees(x)), 1) for x in (dh, dk, da, dks, dhs)])
            prof.append({'u': round(float(u), 2), 'ankle_lift_mm': round(1000 * best[0], 1), 'offsets_deg_swing_hip_knee_ankle_stance_knee_hip': best[1]})
        mean_bound = float(np.trapezoid([p['ankle_lift_mm'] for p in prof], dx=0.1)) if hasattr(np, 'trapezoid') else float(np.trapz([p['ankle_lift_mm'] for p in prof], dx=0.1))
        out['feet'][C16.FOOT[f]] = {'max_ankle_lift_mm': max(p['ankle_lift_mm'] for p in prof), 'mean_over_swing_bound_mm': round(mean_bound, 1), 'profile': prof}
    out['note'] = ('static kinematic UPPER bound inside the action authority (torso level; no timing, no servo lag, no balance). The swing mean of a real swing '
                   'starts and ends at 0 at lift-off / touchdown and is limited further by servo speed and the 70-90 ms response.')
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--workers', type=int, default=2)
    ap.add_argument('--quick', action='store_true')
    a = ap.parse_args()
    cfg = C16.load_config()
    res = {'built': time.strftime('%Y-%m-%dT%H:%M:%S'), 'checks': {}}
    t0 = time.time()
    C16.RESULTS.mkdir(exist_ok=True)
    for k in C16.PARENTS:
        h = C16.sha(str(C16.parent_stem(cfg, k)) + '.zip')
        check(res, f'1_parent_{k}', h == cfg['parents'][k]['zip_sha256'], {'stem': cfg['parents'][k]['parent_stem'], 'zip_sha256': h})
    prov = C16.RESULTS / '_provisional_calibration.json'
    prov.write_text(json.dumps(provisional(cfg), indent=1) + '\n')
    pool = E16.pool(a.workers)
    # 2 parents: ankle lift + calibration
    pols = {f'PARENT_{k}': {'zip': str(C16.parent_stem(cfg, k)) + '.zip', 'who': k, 'target_m': 0.03} for k in C16.PARENTS}
    ns = 2 if a.quick else cfg['eval']['ref_seeds']
    rows = E16.evaluate(E16.tasks(pols, E16.GRIPS, E16.seeds(cfg, 'REF', ns), cfg, set_name='ref', cfg_path=str(C16.CONFIG), cal=str(prov), keep_samples=True), pool)
    c14 = json.loads((C16.PKG / cfg['v14_calibration']).read_text())
    cal = {'built': res['built'], 'seed_block': cfg['eval']['seeds']['REF'], 'conditions': '1.76 kg, v7_shell + v7_cad, low + normal grips, 15 s profile, no disturbance',
           'parents': {}, 'push': c14['push'], 'push_source': cfg['v14_calibration'] + ' (V14 preflight probe; same robot and parent families)',
           'reference_clearance': c14['reference_clearance']}
    plift = {}
    for k in C16.PARENTS:
        R = [r for r in rows if r['name'] == f'PARENT_{k}']
        pv = [p for r in R for (t, p) in r['pitch_trace'] if t >= 2.5]
        vss = [r['v_ss'] for r in R if np.isfinite(r['v_ss'])]
        gaps = [r['gap_weak_mm'] for r in R if r['gap_weak_mm'] > 0]
        durs = [x['dur'] for r in R for x in r['swings16'] if x['completed']]
        L = E16.lift_summary(R)
        p75 = float(np.percentile(pv, 75))
        B = cfg['balance']
        cal['parents'][k] = {'v_ss': float(np.mean(vss)), 'v_ss_0p025': float(np.mean(vss)), 'travel_m': float(np.mean([r['travel_m'] for r in R])),
                             'gap_median_m': float(np.median(gaps)) / 1000 if gaps else 0.015, 'pitch_p50_deg': float(np.percentile(pv, 50)), 'pitch_p75_deg': p75,
                             'pitch_p95_deg': float(np.percentile(pv, 95)), 'pitch_max_deg': float(np.max([r['pitch_max_deg'] for r in R])),
                             'pitch_free_deg': float(min(B['pitch_free_max_deg'], max(B['pitch_free_min_deg'], p75))), 'n': len(R),
                             'swing_dur_med_s': float(np.median(durs)) if durs else 0.2,
                             'toe_med_completed_mm_L': float(np.median([r['toe_med_completed_mm_L'] for r in R])),
                             'toe_med_completed_mm_R': float(np.median([r['toe_med_completed_mm_R'] for r in R]))}
        stops = {}
        for r in R:
            if r['stop']:
                stops[r['stop']] = stops.get(r['stop'], 0) + 1
        plift[k] = {'label': cfg['parents'][k]['label'], 'episodes': len(R), 'stops': stops, **{kk: L[kk] for kk in (
            'lift_mean_L', 'lift_mean_R', 'lift_peak_L', 'lift_peak_R', 'toe_peak_L', 'toe_peak_R', 'dur_L', 'dur_R', 'n_L', 'n_R', 'completed_share', 'pair_diff_LR',
            'pair_absdiff', 'meet_at')}}
        check(res, f'2_parent_lift_{k}', L['n_L'] > 20 and L['n_R'] > 20,
              {'mean_ankle_lift_cm_L_R': [round(100 * L['lift_mean_L'], 2), round(100 * L['lift_mean_R'], 2)],
               'mean_peak_cm_L_R': [round(100 * L['lift_peak_L'], 2), round(100 * L['lift_peak_R'], 2)],
               'toe_peak_mm_L_R': [round(1000 * L['toe_peak_L'], 1), round(1000 * L['toe_peak_R'], 1)], 'completed_share': round(L['completed_share'], 3),
               'swing_dur_med_s': cal['parents'][k]['swing_dur_med_s'], 'pitch_free_deg': cal['parents'][k]['pitch_free_deg'], 'stops': stops})
    lo, hi = cfg['reference_3cm']['band_m']
    about3 = {k: bool(lo <= plift[k]['lift_mean_L'] <= hi and lo <= plift[k]['lift_mean_R'] <= hi) for k in C16.PARENTS}
    cal['reference_3cm'] = {'parents_about_3cm': about3, 'train_B_3cm': not any(about3.values()), 'rule': cfg['reference_3cm']['rule']}
    check(res, '2_reference_3cm', True, cal['reference_3cm'])
    (C16.RESULTS / 'parents_lift.json').write_text(json.dumps(plift, indent=1, default=float) + '\n')
    (C16.RESULTS / 'calibration.json').write_text(json.dumps(cal, indent=1, default=float) + '\n')
    # 3 feasibility
    fz = {'built': res['built']}
    fz['static'] = static_bound(cfg, cal)
    check(res, '3a_static_bound', True, {ft: {k: v[k] for k in ('max_ankle_lift_mm', 'mean_over_swing_bound_mm')} for ft, v in fz['static']['feet'].items()})
    Ls = [0.0, 0.03, 0.05] if a.quick else [0.0, 0.02, 0.04, 0.06, 0.08]
    leads = [0.0, 0.08]
    fs = E16.seeds(cfg, 'FEAS', 1 if a.quick else 3)
    T = []
    for k in C16.PARENTS:
        for L in Ls:
            for ld in leads if L > 0 else [0.0]:
                T += E16.tasks({f'{k}|{L:.3f}|{ld:.2f}': {'zip': str(C16.parent_stem(cfg, k)) + '.zip', 'who': k, 'target_m': 0.05}}, ('normal',), fs, cfg,
                               placements=[('v7_cad', C16.eval_kg(cfg))], set_name='feas', cfg_path=str(C16.CONFIG), cal=str(C16.RESULTS / 'calibration.json'),
                               script={'L': L, 'lead_s': ld})
    frows = E16.evaluate(T, pool)
    dyn = {}
    for nm in sorted({r['name'] for r in frows}):
        R = [r for r in frows if r['name'] == nm]
        S = E16.lift_summary(R)
        k, L, ld = nm.split('|')
        dyn[nm] = {'parent': k, 'L_mm': 1000 * float(L), 'lead_s': float(ld), 'episodes': len(R), 'stops': [r['stop'] for r in R if r['stop']],
                   'travel_m': float(np.mean([r['travel_m'] for r in R])), 'completed_share': S['completed_share'],
                   'mean_ankle_lift_cm_L_R': [100 * S['lift_mean_L'], 100 * S['lift_mean_R']], 'mean_peak_cm_L_R': [100 * S['lift_peak_L'], 100 * S['lift_peak_R']],
                   'lower_foot_mean_cm': 100 * S['lift_lower'], 'meets_4cm_L_R': [S['meet_at']['40']['L'], S['meet_at']['40']['R']],
                   'meets_5cm_L_R': [S['meet_at']['50']['L'], S['meet_at']['50']['R']], 'action_saturation_share': float(np.mean([r['sat_share'] for r in R]))}
    fz['dynamic'] = dyn
    ok_runs = [v for v in dyn.values() if np.isfinite(v['lower_foot_mean_cm'])]
    best = max(ok_runs, key=lambda v: v['lower_foot_mean_cm']) if ok_runs else None
    best_clean = max([v for v in ok_runs if not v['stops']], key=lambda v: v['lower_foot_mean_cm'], default=None)
    fz['best_dynamic'] = best
    fz['best_dynamic_without_stops'] = best_clean
    for H in (4, 5):
        reach = best is not None and best['lower_foot_mean_cm'] >= H
        fz[f'{H}cm'] = {'reached_by_scripted_probe': bool(reach), 'best_lower_foot_mean_cm': None if best is None else round(best['lower_foot_mean_cm'], 2),
                        'best_lower_foot_mean_cm_without_stops': None if best_clean is None else round(best_clean['lower_foot_mean_cm'], 2),
                        'static_bound_mm_L_R': [fz['static']['feet']['L']['mean_over_swing_bound_mm'], fz['static']['feet']['R']['mean_over_swing_bound_mm']]}
    fz['note'] = ('The dynamic probe is a crude open-loop synergy on top of each walker (not an optimised policy): it shows what the existing timing, servo model '
                  'and action limits can deliver, not a ceiling for training. The static value is a ceiling for any swing mean under the existing joint limits.')
    (C16.RESULTS / 'feasibility.json').write_text(json.dumps(fz, indent=1, default=float) + '\n')
    check(res, '3b_dynamic_probe', bool(ok_runs), {'best': {k: best[k] for k in ('parent', 'L_mm', 'lead_s', 'mean_ankle_lift_cm_L_R', 'lower_foot_mean_cm', 'stops')} if best else None,
                                                   '4cm': fz['4cm'], '5cm': fz['5cm']})
    pool.close()
    # 4 smoke (training scorer of every active lane)
    from stable_baselines3 import PPO
    from env_v16 import V16Env
    for lane in C16.active_lanes(cfg, cal):
        env = V16Env(C16.cfg_d_for(cfg, lane, cal, training=True, scorer_lane=lane))
        C16.push_state(env)
        pol = PPO.load(str(C16.parent_stem(cfg, lane)) + '.zip', device='cpu')
        obs, _ = env.reset(seed=cfg['eval']['seeds']['CHECK'] + 1)
        Rt, n = 0.0, 0
        while True:
            act = pol.predict(obs[None], deterministic=True)[0][0]
            obs, r, term, trunc, info = env.step(act)
            Rt += r
            n += 1
            if term or trunc:
                break
        v = info['v9']
        s = v['v16']
        check(res, f'4_smoke_{lane}', n > 100 and np.isfinite(Rt), {'ticks': n, 'return': round(Rt, 1), 'stop': v.get('stop'), 'kicks': len(v.get('kicks') or []),
                                                                    'v16_pay': {k: round(x, 1) for k, x in s['pay'].items()},
                                                                    'v16_pen': {k: round(x, 1) for k, x in s['pen'].items()},
                                                                    'completed': sum(1 for x in s['swings'] if x['completed']), 'swings': len(s['swings'])})
    res['active_lanes'] = C16.active_lanes(cfg, cal)
    res['ok'] = all(c['ok'] for c in res['checks'].values())
    res['minutes'] = round((time.time() - t0) / 60, 1)
    (C16.RESULTS / 'preflight.json').write_text(json.dumps(res, indent=1, default=float) + '\n')
    print(f"PREFLIGHT {'PASSED' if res['ok'] else 'FAILED'} in {res['minutes']} min; active lanes {res['active_lanes']}", flush=True)


if __name__ == '__main__':
    main()
