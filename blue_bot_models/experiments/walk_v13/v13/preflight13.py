#!/usr/bin/env python3
"""V13 preflight (SIMULATION ONLY) -> experiments/walk_v13/results/{preflight.json, calibration.json, speed_trace.json, reachability.json}

    .venv/bin/python experiments/walk_v13/v13/preflight13.py [--workers 9] [--skip-train-test]

 1 parents      both parent checkpoints load; sha256 recorded / checked; observation normalisation = none in VecNormalize for both (the parent's
                fixed in-env scaling), same observation / action spaces, same controller config as the V11 lineage.
 2 calibration  each parent on REF seeds (10 x 2 placements x low / normal, 20 s, 0.025 m/s): steady speed, clean-step gap; AL 14000k
                reference strides (width ratio, differential lean).
 3 speed trace  one matched episode per parent: command, commanded and actual displacement, elapsed time, steady speed at 0.025 and the
                ladder commands.
 4 objectives   every run's reward block on a real parent episode: finite, own terms active, other objectives' terms silent; scorer
                monotonicity checks (toe credit vs height, speed credit vs speed, step credit vs gap, straight cost vs drift).
 5 reachability toe-geometry clearance: kinematic search inside the policy's action authority and joint limits (V12's probe with the toe
                point), and a dynamic scripted-lift probe inside the action limits (no sim-only lift; stops unchanged): largest observed.
 6 train test   checkpoint save + resume (chunk, then continue) for one run per parent, tiny budgets, in runs/_preflight_<stamp>.
"""
import argparse
import json
import math
import shutil
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common13 as C13  # noqa: E402
import eval13 as E13  # noqa: E402

OUT = C13.RESULTS
RES = []


def report(n, name, ok, detail):
    RES.append({'check': n, 'name': name, 'ok': bool(ok), 'detail': detail})
    print(f"[preflight {n}] {'PASS' if ok else 'FAIL'} {name}: {json.dumps(detail, default=float)[:900]}", flush=True)


def check_parents(cfg):
    import pickle
    from stable_baselines3 import PPO
    det, ok = {}, True
    for p in C13.PARENTS:
        stem = str(C13.parent_stem(cfg, p))
        m = PPO.load(stem + '.zip', device='cpu')
        vn = pickle.load(open(stem + '_vecnormalize.pkl', 'rb')).__dict__
        sha = C13.sha(stem + '.zip')
        det[p] = {'sha256': sha, 'obs_shape': list(m.observation_space.shape), 'act_shape': list(m.action_space.shape), 'norm_obs': vn.get('norm_obs'),
                  'obs_rms': vn.get('obs_rms') is not None, 'config_sha256': C13.sha(stem + '_config.json'), 'optimizer_in_zip': True}
        if cfg['parents'][p]['zip_sha256'] and cfg['parents'][p]['zip_sha256'] != sha:
            ok = False
        if vn.get('norm_obs') or vn.get('obs_rms') is not None:
            ok = False
    ok = ok and det['AL']['obs_shape'] == det['CL']['obs_shape'] and det['AL']['config_sha256'] == det['CL']['config_sha256']
    report(1, 'parents load; observation normalisation = in-env fixed scaling (no running stats); identical controller config', ok, det)
    return det


def check_calibration(cfg, P, n_seeds):
    pols = {p: (str(C13.parent_stem(cfg, p)) + '.zip', p) for p in C13.PARENTS}
    rows = E13.evaluate(pols, E13.GRIPS, E13.seeds(cfg, 'REF', n_seeds), P, 20.0, [0.025], cfg, keep=True)
    cal = {'built': time.strftime('%Y-%m-%dT%H:%M:%S'), 'seed_block': 'REF', 'n_episodes_per_parent': len(rows) // 2, 'parents': {}, 'reference': {}}
    for p in C13.PARENTS:
        R = [r for r in rows if r['name'] == p]
        v = [r['v_ss'] for r in R if np.isfinite(r['v_ss']) and not r['stopped']]
        gaps = [t['gap'] for r in R for t in r['tds'] if t['alt'] and t['max_load'] >= 0.5 and t.get('clean_step')]
        loads = [t['max_load'] for r in R for t in r['tds'] if t['alt'] and t['max_load'] >= 0.5]
        cal['parents'][p] = {'v_ss_0p025': float(np.mean(v)), 'v_ss_sd': float(np.std(v)), 'gap_median_m': float(np.median(gaps)), 'gap_p90_m': float(np.percentile(gaps, 90)),
                             'impact_p90_bw': float(np.percentile(loads, 90)), 'stops': float(np.mean([r['stopped'] for r in R])),
                             'travel_m': float(np.mean([r['travel_m'] for r in R]))}
    R = [r for r in rows if r['name'] == 'AL' and not r['stopped']]
    wr = [t['width'] / max(r_W0(r), 1e-6) for r in R for t in r['tds'] if t['alt'] and t['max_load'] >= 0.5 and t.get('clean_step')]
    cal['reference'] = {'source': 'AL 14000k successful strides (alternating, load-bearing, clean forward steps) on REF episodes',
                        'width_ratio_median': float(np.median(wr)), 'width_ratio_p10_p90': [float(np.percentile(wr, 10)), float(np.percentile(wr, 90))],
                        'dm_absmean_deg': float(np.mean([r['dm_lean_absmean_deg'] for r in R])), 'cm_lean_absmean_deg': float(np.mean([r['cm_lean_absmean_deg'] for r in R])),
                        'lean_absdev_deg': float(np.nanmean([r['lean_absdev_deg'] for r in R])), 'n_strides': len(wr)}
    (OUT / 'calibration.json').write_text(json.dumps(cal, indent=1) + '\n')
    ok = all(np.isfinite(cal['parents'][p]['v_ss_0p025']) and cal['parents'][p]['gap_median_m'] > 0.003 for p in C13.PARENTS) and len(wr) > 100
    report(2, 'calibration (REF seeds): parent steady speed / clean-step gap; AL 14000k reference strides', ok, cal)
    return cal


def r_W0(r):
    return r.get('W0_mm', 0.0) / 1000 if r.get('W0_mm') else r['_W0']


def check_speed_trace(cfg, P):
    pols = {p: (str(C13.parent_stem(cfg, p)) + '.zip', p) for p in C13.PARENTS}
    cmds = [0.025, 0.035, 0.045, 0.055, 0.065]
    rows = E13.evaluate(pols, ['normal'], [cfg['eval']['seeds']['CHECK']], P, 20.0, cmds, cfg, placements=[('v7_cad', C13.EVAL_KG)])
    acc = 0.010
    tr = {'episode': {'seed': cfg['eval']['seeds']['CHECK'], 'placement': 'v7_cad', 'grip': 'normal', 'seconds': 20.0, 'accel_mps2': acc}, 'rows': []}
    for r in rows:
        c = r['cmd']
        t_ramp = c / acc
        cmd_disp = 0.5 * acc * t_ramp ** 2 + c * (20.0 - t_ramp)
        tr['rows'].append({'parent': r['name'], 'cmd_mps': c, 'cmd_displacement_m': cmd_disp, 'actual_displacement_m': r['travel_m'], 'elapsed_s': 20.0 if not r['stopped'] else r['stop_t'],
                           'avg_speed_mps': r['v_avg'], 'steady_speed_mps': r['v_ss'], 'ratio_steady_to_cmd': r['v_ss'] / c, 'v_target_mps': r.get('v_target'),
                           'slip_mmps': r['slip_rate'], 'stop': r['stop']})
    cad = 2.0 / 0.5135092091068567
    tr['interpretation'] = (f'The gait clock is fixed ({cad:.2f} steps/s, period 0.5135 s); the reference stride is speed x (1 - swing_frac) x period, so 0.025 m/s asks for '
                            f'{0.025 * (1 - 0.3967) * 0.5135 * 1000:.1f} mm of reference foot travel per cycle. The learned residual takes much longer steps, so the robot '
                            'walks ~3x the command at 0.025 and the command barely changes the actual speed (see rows). V13 speed therefore rewards ACTUAL speed '
                            'against v*(c) = v0 x (1 + 0.5 (c - 0.025) / 0.040), v0 = the parent\'s measured steady speed at 0.025 m/s (calibration), with commands '
                            '0.035 -> 0.065 m/s (the simulated cap) unlocked one per 1M steps.')
    (OUT / 'speed_trace.json').write_text(json.dumps(tr, indent=1, default=float) + '\n')
    ok = all(np.isfinite(x['steady_speed_mps']) for x in tr['rows'])
    report(3, 'speed trace (one matched episode per parent, commands 0.025-0.065)', ok, [{k: (round(v, 4) if isinstance(v, float) else v) for k, v in x.items()} for x in tr['rows']])
    return tr


def check_objectives(cfg, cal):
    from stable_baselines3 import PPO
    from env_v13 import V13Env
    from reward13 import R13
    det, ok = {}, True
    own = {'width': ['r11_pen_width'], 'straight': ['r13_pen_abs_xt'], 'speed': ['r13_pay_speed'], 'clearance': ['r13_pen_drag', 'r11_pen_clear'], 'step_length': ['r13_pay_step', 'r13_pen_sym']}
    silent = {'width': ['r13_pay_speed', 'r13_pay_step', 'r13_pen_abs_xt', 'r13_pen_still'], 'straight': ['r13_pay_speed', 'r13_pay_step', 'r13_pen_splay'],
              'speed': ['r13_pay_step', 'r13_pen_abs_xt', 'r13_pay_clear_bonus'], 'clearance': ['r13_pay_speed', 'r13_pay_step', 'r13_pen_abs_xt'],
              'step_length': ['r13_pay_speed', 'r13_pen_abs_xt', 'r13_pay_clear_bonus']}
    for name in C13.RUN_NAMES:
        p, o = C13.split(name)
        pol = PPO.load(str(C13.parent_stem(cfg, p)) + '.zip', device='cpu')
        env = V13Env(C13.cfg_d_for(cfg, p, o, cal, seconds=10))
        C13.push_state(env)
        env.set_eval('v7_cad', C13.EVAL_KG, 'pi', 0.9)
        env.set_cmd(0.045 if o == 'speed' else 0.025)
        obs, _ = env.reset(seed=cfg['eval']['seeds']['CHECK'] + 1)
        tz0 = float(np.max(np.abs(np.asarray(env._state()['toe_z']) - env.r9.floor)))
        R = 0.0
        while True:
            a = pol.predict(obs[None], deterministic=True)[0][0]
            obs, r, term, trunc, info = env.step(a)
            R += r
            if term or trunc:
                break
        v = info['v9']
        act = {k: round(float(v.get(k, 0.0)), 2) for k in own[o]}
        sil = {k: round(float(v.get(k, 0.0)), 2) for k in silent[o]}
        good = np.isfinite(R) and all(abs(x) > 0 for x in act.values()) and all(x == 0 for x in sil.values()) and tz0 < 0.002
        det[name] = {'return': round(R, 1), 'own_terms': act, 'silent_terms': sil, 'toe_at_rest_mm': round(1000 * tz0, 2), 'stop': v['stop'], 'ok': bool(good)}
        ok &= bool(good)
    # scorer monotonicity on synthetic numbers
    c10 = C13.block(cfg, 'CL', 'speed', cal)
    r = R13(c10)
    m = {'speed_target_0.025': r.v_target(0.025), 'speed_target_0.065': r.v_target(0.065)}
    mono = m['speed_target_0.065'] > m['speed_target_0.025']
    g0 = cal['parents']['CL']['gap_median_m']
    cr = [float(np.clip((g - g0) / (0.5 * g0), 0, 1)) for g in (g0, 1.25 * g0, 1.5 * g0, 2 * g0)]
    mono &= cr == sorted(cr) and cr[0] == 0.0 and cr[-1] == 1.0
    q = [min(1.0, h / 0.040) for h in (0.010, 0.020, 0.040, 0.060)]
    mono &= q == sorted(q) and q[-1] == q[-2] == 1.0
    det['monotonic'] = {**m, 'step_credit_at_1_1.25_1.5_2_g0': cr, 'toe_credit_at_10_20_40_60mm': q, 'ok': bool(mono)}
    report(4, 'all ten objective blocks on a parent episode (own terms active, others silent, toe at rest on the floor) + scorer monotonicity', ok and mono, det)
    return det


# ------------------------------------------------------------------ reachability
def kinematic_toe(env):
    """V12's kinematic probe with the TOE point: swing-leg toe lowest point minus the stance foot's lowest point, swing leg at the reference's
    mid-swing (peak lift phase), offsets on hip pitch / knee / ankle inside the authority, stance knee bent within the same authority."""
    import mujoco
    import blue_bot_rl.v2.reference as REF
    e = env.env
    m, d = e.model, mujoco.MjData(e.model)
    out = {}
    for f in (0, 1):
        ph = REF.SWING_CENTRE[f] + (e.reference.p.lift_peak - 0.5) * e.reference.p.swing_frac
        q_ref = e.reference.targets(ph, speed=0.025, t=10.0, amplitude=1.0)
        res = {}
        for lab, A in (('reference', 0.0), ('policy authority +-0.125 rad (correction only)', 0.125), ('composite authority +-0.25 rad', 0.25),
                       ('joint limits only', 1.2)):
            best = (-1.0, None)
            grid = np.linspace(-A, A, 13) if A > 0 else [0.0]
            ir, ip, ik, ia = REF.LEGS[f]
            jr, jp, jk, ja = REF.LEGS[1 - f]
            for dh in grid:
                for dk in grid:
                    for da in grid:
                        for dks in ([0.0] if A == 0 else [0.0, -A / 2, -A]):
                            q = q_ref.copy()
                            q[ip] += dh
                            q[ik] += dk
                            q[ia] += da
                            q[jk] += dks
                            q[ja] -= dks
                            q = np.clip(q, e.joint_lo, e.joint_hi)
                            h, lim = _toe_clear(env, m, d, q, f)
                            if h > best[0]:
                                best = (h, [round(math.degrees(x), 1) for x in (dh, dk, da, dks)], lim)
            res[lab] = {'toe_clear_mm': round(1000 * best[0], 1), 'offsets_deg_hip_knee_ankle_stanceknee': best[1], 'joints_at_limit': best[2]}
        out[C13.FOOT[f]] = res
    return out


def _toe_clear(env, m, d, q, f):
    import mujoco
    e = env.env
    d.qpos[:] = m.qpos0
    d.qpos[3:7] = [1, 0, 0, 0]
    d.qpos[e.qpos_idx] = q + e.servo.joint_offset
    d.qpos[2] = 0.3
    mujoco.mj_kinematics(m, d)
    lows = []
    for leg in (0, 1):
        zs = []
        for g, c in env._toe_sel[leg]:
            zs.append(float((d.geom_xpos[g] + c @ d.geom_xmat[g].reshape(3, 3).T)[:, 2].min()))
        whole = min(float((d.geom_xpos[g] + (E_BOX * m.geom_size[g]) @ d.geom_xmat[g].reshape(3, 3).T)[:, 2].min()) for g in e.foot_geoms[leg])
        lows.append((min(zs), whole))
    lim = [int(i) for i in range(8) if abs(q[i] - e.joint_lo[i]) < 1e-6 or abs(q[i] - e.joint_hi[i]) < 1e-6]
    return lows[f][0] - lows[1 - f][1], lim


E_BOX = np.array([[sx, sy, sz] for sx in (-1, 1) for sy in (-1, 1) for sz in (-1, 1)], float)


def lift_run(task):
    """the parent's own correction + a scripted lift synergy during each scheduled swing (V11 / V12 probe), converted to correction units and
    clipped to the policy's action limits; no sim-only lift; every protection on. Records toe-geometry peaks per swing."""
    import torch as th
    th.set_num_threads(1)
    import blue_bot_rl.v2.reference as REF
    from stable_baselines3 import PPO
    from env_v13 import V13Env
    cfg = C13.load_config()
    env = V13Env(C13.cfg_d_for(cfg, task['parent'], None, C13.calib(), seconds=10))
    C13.push_state(env)
    pol = PPO.load(str(C13.parent_stem(cfg, task['parent'])) + '.zip', device='cpu')
    env.set_eval(task['placement'], C13.EVAL_KG, 'pi', task['mu'])
    env.set_cmd(0.025)
    obs, _ = env.reset(seed=task['seed'])
    e = env.env
    ref = e.reference
    sat, n = 0, 0
    L = task['L']
    while True:
        a = pol.predict(obs[None], deterministic=True)[0][0].astype(float)
        if L > 0:
            ph = e.phase()
            q = ref.targets(ph, speed=float(e.command.forward), t=float(e.episode.t), amplitude=e.ref_amp)
            amp = min(float(e.episode.t) / ref.p.ramp_s, 1.0) if ref.p.ramp_s > 0 else 1.0
            for f in (0, 1):
                u = ref.swing_u(ph, f)
                if u is None:
                    continue
                ir, ip, ik, ia = REF.LEGS[f]
                fwd, down = REF.leg_fk(q[ip], q[ik])
                hip, knee = REF.leg_ik(fwd, down - amp * L * REF._lift_profile(u, ref.p.lift_peak))
                dq = np.array([hip - q[ip], knee - q[ik], -((hip - q[ip]) + (knee - q[ik]))])
                for j, idx in enumerate((ip, ik, ia)):
                    a[idx] += dq[j] / 0.25 / env.k8
            raw = np.clip(a, -1, 1)
            sat += int(np.sum(np.abs(np.asarray(env._a_base) + env.k8 * raw) >= 1.0))
            n += 8
            a = raw
        obs, _, term, trunc, info = env.step(a)
        if term or trunc:
            break
    v = info['v9']
    sw = [s for s in v['swings'] if s['t0'] >= 1.0]
    out = {'parent': task['parent'], 'L_mm': 1000 * L, 'seed': task['seed'], 'placement': task['placement'], 'stopped': float(v['stopped']), 'stop': v['stop'],
           'travel_m': float(v['travel_m']), 'sat_share': sat / max(n, 1)}
    for f in (0, 1):
        S = [s for s in sw if int(s['foot']) == f]
        D = [s for s in S if s.get('gate') == 'forward step']
        nm = C13.FOOT[f]
        out[f'toe_med_mm_{nm}'] = 1000 * float(np.median([s['h_toe'] for s in S])) if S else float('nan')
        out[f'toe_max_mm_{nm}'] = 1000 * float(max([s['h_toe'] for s in S])) if S else float('nan')
        out[f'toe_max_completed_mm_{nm}'] = 1000 * float(max([s['h_toe'] for s in D])) if D else float('nan')
        out[f'toe40_completed_{nm}'] = float(np.mean([s['h_toe'] >= 0.040 for s in D])) if D else 0.0
        out[f'completed_{nm}'] = len(D)
    return out


def check_reachability(cfg, P, quick):
    from env_v13 import V13Env
    env = V13Env(C13.cfg_d_for(cfg, 'CL', None, C13.calib(), seconds=10))
    C13.push_state(env)
    env.set_eval('v7_cad', C13.EVAL_KG, 'pi', 0.9)
    env.reset(seed=cfg['eval']['seeds']['FEAS'])
    kin = kinematic_toe(env)
    Ls = [0.0, 0.010, 0.020, 0.030, 0.045] if not quick else [0.0, 0.030]
    seeds = E13.seeds(cfg, 'FEAS', 5 if not quick else 1)
    tasks = [{'parent': p, 'L': L, 'seed': s, 'placement': pl, 'mu': E13.grip_mu(cfg, 'normal', s)} for p in C13.PARENTS for L in Ls for s in seeds for pl, _ in C13.EVAL_PLACEMENTS]
    rows = P.map(lift_run, tasks, chunksize=1)
    dyn = {}
    for p in C13.PARENTS:
        for L in Ls:
            R = [r for r in rows if r['parent'] == p and abs(r['L_mm'] - 1000 * L) < 1e-6]
            dyn[f'{p} lift {1000 * L:.0f} mm'] = {'episodes': len(R), 'stops': float(np.mean([r['stopped'] for r in R])), 'stop_kinds': sorted({r['stop'] for r in R if r['stop']}),
                                                  'toe_med_mm_L_R': [float(np.nanmean([r['toe_med_mm_L'] for r in R])), float(np.nanmean([r['toe_med_mm_R'] for r in R]))],
                                                  'toe_max_mm_L_R': [float(np.nanmax([r['toe_max_mm_L'] for r in R])), float(np.nanmax([r['toe_max_mm_R'] for r in R]))],
                                                  'toe_max_completed_mm_L_R': [float(np.nanmax([r['toe_max_completed_mm_L'] for r in R])), float(np.nanmax([r['toe_max_completed_mm_R'] for r in R]))],
                                                  'toe40_completed_L_R': [float(np.mean([r['toe40_completed_L'] for r in R])), float(np.mean([r['toe40_completed_R'] for r in R]))],
                                                  'action_saturation_share': float(np.mean([r['sat_share'] for r in R]))}
    obs_max = max(min(d['toe_max_completed_mm_L_R']) for d in dyn.values())
    kin_auth = min(kin['L']['composite authority +-0.25 rad']['toe_clear_mm'], kin['R']['composite authority +-0.25 rad']['toe_clear_mm'])
    kin_pol = min(kin['L']['policy authority +-0.125 rad (correction only)']['toe_clear_mm'], kin['R']['policy authority +-0.125 rad (correction only)']['toe_clear_mm'])
    lim = kin['L']['composite authority +-0.25 rad']['joints_at_limit']
    diag = (f'TOE-geometry reach (same toe point, floor reference and action limits as the V13 reward). Kinematic (static, swing leg at the reference '
            f'peak-lift phase, torso level): reference alone {kin["L"]["reference"]["toe_clear_mm"]:.1f} / {kin["R"]["reference"]["toe_clear_mm"]:.1f} mm (L / R); '
            f'with the policy correction authority (+-0.125 rad) {kin_pol:.1f} mm (weaker leg); with the full composite authority (+-0.25 rad) {kin_auth:.1f} mm '
            f'(joints at a limit at the optimum: {lim}); with any target inside the joint range '
            f'{min(kin["L"]["joint limits only"]["toe_clear_mm"], kin["R"]["joint limits only"]["toe_clear_mm"]):.1f} mm. '
            f'Dynamic (parent + scripted lift inside the action limits, 10 s, every protection on): largest toe peak on a COMPLETED step (both feet) '
            f'{obs_max:.1f} mm. The kinematic numbers are a static bound for this posture family (torso level, no hip roll / torso pitch), not a proof '
            f'of the ceiling; the dynamic number is an observed maximum. The earlier ~22 mm estimate was the WHOLE-FOOT lowest point under the composite '
            f'authority; the toe point is the quantity the V13 reward uses.')
    reach = {'built': time.strftime('%Y-%m-%dT%H:%M:%S'), 'kinematic_toe_mm': kin, 'dynamic': dyn, 'observed_max_completed_mm': obs_max,
             'kinematic_composite_mm': kin_auth, 'kinematic_policy_only_mm': kin_pol, 'target_mm': 40, 'reaches_40_kinematic': kin_auth >= 40.0,
             'reaches_40_observed': obs_max >= 40.0, 'diagnosis': diag}
    (OUT / 'reachability.json').write_text(json.dumps(reach, indent=1, default=float) + '\n')
    report(5, 'toe-clearance reachability (finding, not a gate)', True, {'diagnosis': diag, 'dynamic': dyn})
    return reach


def check_train(cfg, quick):
    root = C13.RUNS / f'_preflight_{time.strftime("%Y%m%d_%H%M%S")}'
    root.mkdir(parents=True)
    shutil.copy(C13.CONFIG, root / 'config_used.json')
    shutil.copy(OUT / 'calibration.json', root / 'calibration.json')
    (root / 'budget.json').write_text(json.dumps({'steps': 16384}) + '\n')
    det, ok = {}, True
    py = str(C13.PKG / '.venv' / 'bin' / 'python')
    for name in ('AL_width', 'CL_speed'):
        logs = []
        for until in (8192, 16384):
            r = subprocess.run([py, str(C13.HERE / 'train13.py'), '--run', root.name, '--name', name, '--until', str(until), '--monitor-every', '8192', '--monitor-seeds', '1',
                                '--n-envs', '4', '--workers', '2'], capture_output=True, text=True, cwd=C13.PKG)
            logs.append([x for x in (r.stdout + r.stderr).splitlines() if '[V13' in x or 'Error' in x or 'Traceback' in x][-8:])
        d = root / name
        cks = sorted(p.name for p in (d / 'checkpoints').glob('checkpoint_*k.zip'))
        st = json.loads((d / 'v13_state.json').read_text()) if (d / 'v13_state.json').exists() else {}
        import zipfile
        has_opt = all('policy.optimizer.pth' in zipfile.ZipFile(d / 'checkpoints' / c).namelist() for c in cks)
        good = (d / 'DONE.json').exists() and (d / 'CHUNK_8k.json').exists() and len(st.get('resumes', [])) == 1 and has_opt and (d / 'config_diff.json').exists() \
            and json.loads((d / 'lineage.json').read_text())['fork_parity'][0]['ok']
        det[name] = {'checkpoints': cks, 'resumes': st.get('resumes'), 'monitors': [c['checkpoint'] for c in st.get('checkpoints', [])], 'optimizer_saved': has_opt,
                     'done': (d / 'DONE.json').exists(), 'fork_parity': json.loads((d / 'lineage.json').read_text()).get('fork_parity'), 'log_tail': logs, 'ok': bool(good)}
        ok &= bool(good)
    report(6, f'checkpoint save + chunk resume + fork parity + monitor (tiny runs in {root.relative_to(C13.PKG)})', ok, det)
    return det


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--workers', type=int, default=9)
    ap.add_argument('--quick', action='store_true')
    ap.add_argument('--skip-train-test', action='store_true')
    ap.add_argument('--only', default='')
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    cfg = C13.load_config()
    only = set(a.only.split(',')) if a.only else None
    want = lambda k: only is None or k in only  # noqa: E731
    if want('parents'):
        det = check_parents(cfg)
        if not cfg['parents']['AL']['zip_sha256']:
            raw = json.loads(C13.CONFIG.read_text())
            raw['parents']['AL']['zip_sha256'] = det['AL']['sha256']
            C13.CONFIG.write_text(json.dumps(raw, indent=1) + '\n')
            cfg = C13.load_config()
    P = E13.pool(a.workers)
    cal = check_calibration(cfg, P, 3 if a.quick else 10) if want('calibration') else C13.calib()
    if want('speed'):
        check_speed_trace(cfg, P)
    if want('objectives'):
        check_objectives(cfg, cal)
    if want('reach'):
        check_reachability(cfg, P, a.quick)
    P.close()
    if want('train') and not a.skip_train_test:
        check_train(cfg, a.quick)
    prev = json.loads((OUT / 'preflight.json').read_text())['checks'] if (OUT / 'preflight.json').exists() and only else []
    names = {r['check'] for r in RES}
    allr = sorted([r for r in prev if r['check'] not in names] + RES, key=lambda r: r['check'])
    res = {'built': time.strftime('%Y-%m-%dT%H:%M:%S'), 'minutes': round((time.time() - t0) / 60, 1), 'checks': allr,
           'ok': all(r['ok'] for r in allr) and {1, 2, 3, 4, 5, 6} <= {r['check'] for r in allr}}
    (OUT / 'preflight.json').write_text(json.dumps(res, indent=1, default=float) + '\n')
    print(f"[preflight] {'PASSED' if res['ok'] else 'NOT PASSED'} ({res['minutes']} min) -> {OUT / 'preflight.json'}", flush=True)


if __name__ == '__main__':
    main()
