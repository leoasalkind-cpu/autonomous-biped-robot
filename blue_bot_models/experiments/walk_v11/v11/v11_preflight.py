#!/usr/bin/env python3
"""V11 preflight (Mac, simulation only). Uses the explicitly labelled FIXTURE parent (V9-D 2000k) for every pipeline check; the candidate
parents (V9-B 6500k, V10-A, V10-B) are only measured and checked for compatibility - none is selected.

    .venv/bin/python experiments/walk_v11/v11/v11_preflight.py            # full (~10 min)
    .venv/bin/python experiments/walk_v11/v11/v11_preflight.py --quick    # the launcher's pre-run check (~2 min)

 1 parent      fixture frozen with step-zero parity; the overnight parents V9-B 6500k and V10-B 6000k: verified against the data they were
               deployed from (verify_parents.py: identity, inherited layers + observation normalisation, test-vector replay), compatibility +
               parity vs their own environment, and ONE evaluation environment for both (a V10-B rollout in V11Env built from V9-B's config is
               identical to the one built from its own)
 2 examples    candidate parents measured on CHECK seeds with the V11 measures (clearance per foot, toe contact, width, straightness, phases)
 3 feasibility kinematic swing clearance under the joint limits and the controller's authority (L and R); dynamic: a scripted lift synergy
               added to the fixture's correction at the existing cadence, actuators and limits (achieved clearance per foot, stops, travel)
 4 scenarios   synthetic walks through the real R11 per stage: clean straight steps beat a V04-A-style sideways shuffle, high marching
               in place, sliding on planted feet, narrow / wide landings, low-clearance walking and a lunge into a stop; normal lateral
               weight transfer is not punished; real V9-B / fixture episodes scored per stage
 5 stop value  ending early never pays: synthetic stops at 1 / 3 / 6 / 9.5 s and real fixture episodes tick by tick (discounted)
 6 limits      every non-reward setting = the parent's (Pi stop limits, joint limits, gait, filter); dry run of every branch
 7 rules       selection / evaluation rules frozen before training (results/rules_frozen.json)
 8 lean        forward-pitch allowance study on both parents (simulation; the Pi and every reference evaluation keep 15.0 deg)
"""
import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common11 as C11  # noqa: E402
from reward11 import R11  # noqa: E402

RES = []
CAND = {'V9-B 6500k': C11.V9B,
        'V10-B 6000k (partial run)': C11.PKG / 'experiments/walk_v10/runs/v10_B/checkpoints/checkpoint_6000k'}


def report(n, name, ok, detail):
    RES.append({'check': n, 'name': name, 'pass': bool(ok), 'detail': detail})
    print(f"[{'PASS' if ok else 'FAIL'}] {n} {name}: {json.dumps(detail, default=float)[:900]}", flush=True)


# ------------------------------------------------------------------------------------------------ 1 parent
def check_parent(quick):
    import parent as PA
    root = C11.run_root(C11.FIXTURE['tag'], fixture=True)

    class A:
        fixture, tag, checkpoint, from_export, walker, label = True, None, None, None, None, None
    rec = PA.select(A)
    det = {'fixture': {'stem': rec['stem'], 'zip_sha256': rec['zip_sha256'][:16], 'parity': rec['parity']}}
    ok = rec['parity']['max_obs_diff'] == 0 and rec['parity']['max_composite_action_diff'] == 0 and rec['parity']['max_qpos_diff'] == 0
    if not quick:
        for name, stem in CAND.items():
            if not Path(str(stem) + '.zip').exists():
                det[name] = 'not present on this Mac'
                continue
            okc, dc, own = PA.compat(stem)
            okp, dp = PA.parity(stem, own, dc['own_env']) if okc else (False, {})
            det[name] = {'compatible': okc, 'own_env': dc['own_env'], 'parity_ticks': dp.get('ticks'), 'max_action_diff': dp.get('max_composite_action_diff'),
                         'max_qpos_diff': dp.get('max_qpos_diff'), 'zip_sha256': C11.sha(str(stem) + '.zip')[:16]}
            ok &= okc and okp
        import subprocess
        vp = subprocess.run([sys.executable, str(Path(__file__).parent / 'verify_parents.py')], capture_output=True, text=True)
        det['deployment_data'] = [l for l in vp.stdout.splitlines() if l.startswith(('[PASS]', '[FAIL]', 'ALL', 'FAILED'))]
        ok &= vp.returncode == 0
        det['one_evaluation_environment'] = same_env()
        ok &= det['one_evaluation_environment']['identical']
    report(1, 'parent: fixture frozen (labelled FIXTURE); both overnight parents verified against their deployment data, compatible, identical step-zero rollouts, one evaluation environment', ok, det)
    return root


def same_env():
    """V10-B's policy on the same CHECK episodes in V11Env built from V9-B's config and from its own: identical joint trajectories."""
    from stable_baselines3 import PPO
    from env_v11 import V11Env
    cfg = C11.load_config()
    v10b = CAND['V10-B 6000k (partial run)']
    pol = PPO.load(str(v10b) + '.zip', device='cpu')
    dq, n = 0.0, 0
    for k, (pl, mu) in enumerate((('v7_shell', 0.45), ('v7_cad', 0.95))):
        envs = [V11Env(C11.cfg_d_for(st, 'C1', cfg, clear_target=0.025, seconds=20.0)) for st in (C11.V9B, v10b)]
        obs = []
        for env in envs:
            C11.push_state(env)
            env.set_eval(pl, C11.EVAL_KG, 'pi', mu)
            obs.append(env.reset(seed=cfg['eval']['seeds']['CHECK'] + k)[0])
        while True:
            acts = [pol.predict(o[None], deterministic=True)[0][0] for o in obs]
            res = [env.step(a) for env, a in zip(envs, acts)]
            obs = [r[0] for r in res]
            dq = max(dq, float(np.abs(envs[0].env.data.qpos - envs[1].env.data.qpos).max()))
            n += 1
            if res[0][2] or res[0][3] or res[1][2] or res[1][3]:
                break
    return {'ticks': n, 'max_qpos_diff': dq, 'identical': dq == 0.0}


# ------------------------------------------------------------------------------------------------ 2 examples
def check_examples(root, quick, workers):
    import v11_eval as VE
    cfg = C11.load_config(root / 'config_used.json')
    pstem = C11.PKG / C11.load_parent(root)['stem']
    pols = {'FIXTURE V9-D 2000k': str(pstem) + '.zip'}
    if not quick:
        pols.update({k: str(v) + '.zip' for k, v in CAND.items() if Path(str(v) + '.zip').exists()})
    pool = VE.pool(workers)
    sd = VE.seeds(cfg, 'CHECK', 2 if quick else 6)
    rows = []
    for g in ('low', 'normal'):
        rows += VE.evaluate(pols, g, sd, pool, pstem, 0.025, 10.0, cfg, cfg_path=str(root / 'config_used.json'), keep=True)
    pool.close()
    out = {}
    for n in pols:
        s = VE.summarize(rows, n)
        out[n] = {k: round(s[k], 3) for k in ('travel_m', 'stopped', 'xt_peak_m', 'xt_final_abs_m', 'head_max_deg', 'clear_med_mm_L', 'clear_med_mm_R', 'hit25_L', 'hit25_R',
                                              'hit50_L', 'hit50_R', 'toe_share_L', 'toe_share_R', 'kick_drag_L', 'kick_drag_R', 'W0_mm', 'width_med_mm_L', 'width_med_mm_R',
                                              'width_ratio_L', 'width_ratio_R', 'width_cost_L', 'width_cost_R', 'frontal_deg_L', 'frontal_deg_R', 'hip_roll_deg_L', 'hip_roll_deg_R',
                                              'bilateral', 'slip_rate', 'pitch_fwd_max', 'pitch_back_max', 'pr_before', 'pr_after', 'travel_2p5', 'xt_2p5', 'hit25_startup_L',
                                              'hit25_startup_R', 'hit25_est_L', 'hit25_est_R', 'score11', 'r_walk', 'r11_pen_clear', 'r11_pen_straight', 'r11_pen_width')}
        R = [r for r in rows if r['name'] == n]
        sw = [s for r in R for s in r['swings']]
        out[n]['swing_peak_mm_quantiles_L'] = [round(1000 * float(np.quantile([s['h'] for s in sw if s['foot'] == 0 and s['t0'] >= 1], q)), 1) for q in (0.1, 0.5, 0.9)]
        out[n]['swing_peak_mm_quantiles_R'] = [round(1000 * float(np.quantile([s['h'] for s in sw if s['foot'] == 1 and s['t0'] >= 1], q)), 1) for q in (0.1, 0.5, 0.9)]
    report(2, 'candidate parents and fixture on the V11 measures (CHECK seeds; 10 s; low + normal)', True, out)
    return out, rows


# ------------------------------------------------------------------------------------------------ 3 feasibility
def kinematic(env):
    """swing-leg lowest-point clearance at the reference's mid-swing, for each leg: reference, + composite authority (+-0.25 rad per joint),
    + correction-only authority (+-0.125 rad), each also with the stance knee extended within the same authority; joint limits applied."""
    import mujoco
    import blue_bot_rl.v2.reference as REF
    e = env.env
    m, d = e.model, mujoco.MjData(e.model)
    out = {}
    for f in (0, 1):
        ph = REF.SWING_CENTRE[f] + (e.reference.p.lift_peak - 0.5) * e.reference.p.swing_frac
        q_ref = e.reference.targets(ph, speed=0.025, t=10.0, amplitude=1.0)
        res = {}
        for lab, A in (('reference', 0.0), ('composite +-0.25 rad', 0.25), ('correction only +-0.125 rad', 0.125), ('joint limits only (any target inside the joint range)', 1.2)):
            best = (-1.0, None)
            grid = np.linspace(-A, A, 9) if A > 0 else [0.0]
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
                            h = _clear(e, m, d, q, f)
                            if h > best[0]:
                                best = (h, [round(math.degrees(x), 1) for x in (dh, dk, da, dks)])
            res[lab] = {'clear_mm': round(1000 * best[0], 1), 'offsets_deg_hip_knee_ankle_stanceknee': best[1]}
        out[C11.FOOT[f]] = res
    return out


def _clear(e, m, d, q, f):
    import mujoco
    d.qpos[:] = m.qpos0
    d.qpos[3:7] = [1, 0, 0, 0]
    d.qpos[e.qpos_idx] = q + e.servo.joint_offset
    d.qpos[2] = 0.3
    mujoco.mj_kinematics(m, d)
    mujoco.mj_comPos(m, d)
    pts = []
    for leg in (0, 1):
        z = min(_lowest(m, d, g) for g in e.foot_geoms[leg])
        pts.append(z)
    return pts[f] - pts[1 - f]


def _lowest(m, d, g):
    import mujoco
    size = m.geom_size[g]
    R = d.geom_xmat[g].reshape(3, 3)
    p = d.geom_xpos[g]
    t = m.geom_type[g]
    if t == mujoco.mjtGeom.mjGEOM_BOX:
        corners = np.array([[sx, sy, sz] for sx in (-1, 1) for sy in (-1, 1) for sz in (-1, 1)]) * size
        return float((p + corners @ R.T)[:, 2].min())
    if t == mujoco.mjtGeom.mjGEOM_SPHERE:
        return float(p[2] - size[0])
    if t in (mujoco.mjtGeom.mjGEOM_CAPSULE, mujoco.mjtGeom.mjGEOM_CYLINDER):
        ax = R[:, 2]
        return float(min(p[2] + s * size[1] * ax[2] for s in (-1, 1)) - (size[0] if t == mujoco.mjtGeom.mjGEOM_CAPSULE else 0.0))
    return float(p[2] - (m.geom_rbound[g] if m.geom_rbound[g] > 0 else 0.0))


def feas_run(task):
    """the fixture's own correction + a scripted lift synergy during each scheduled swing: extra ankle lift L x lift profile via the
    reference's own 2-link IK (sole kept parallel), converted to correction units (/ residual scale 0.25 / K8 0.5), clipped like the policy."""
    import torch as th
    th.set_num_threads(1)
    import blue_bot_rl.v2.reference as REF
    from stable_baselines3 import PPO
    from env_v11 import V11Env
    cfg = C11.load_config(task['cfg_path'])
    env = V11Env(C11.cfg_d_for(Path(task['parent']), 'C1', cfg, clear_target=0.025))
    C11.push_state(env)
    pol = PPO.load(task['parent'] + '.zip', device='cpu')
    env.set_eval(task['placement'], C11.EVAL_KG, 'pi', task['mu'])
    obs, _ = env.reset(seed=task['seed'])
    e = env.env
    ref = e.reference
    sat, n = 0, 0
    while True:
        a = pol.predict(obs[None], deterministic=True)[0][0].astype(float)
        L = task['L']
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
    sw = v['swings']
    out = {'L': L, 'seed': task['seed'], 'stopped': float(v['stopped']), 'stop': v['stop'], 'travel_m': float(v['travel_m']), 'sat_share': sat / max(n, 1)}
    for f in (0, 1):
        S = [s for s in sw if s['foot'] == f and s['t0'] >= 1.0]
        out[f'clear_med_mm_{C11.FOOT[f]}'] = 1000 * float(np.median([s['h'] for s in S])) if S else float('nan')
        out[f'hit25_{C11.FOOT[f]}'] = float(np.mean([s['h'] >= 0.025 for s in S])) if S else 0.0
        out[f'hit50_{C11.FOOT[f]}'] = float(np.mean([s['h'] >= 0.050 for s in S])) if S else 0.0
        out[f'toe_{C11.FOOT[f]}'] = sum(s['toe'] for s in S) / max(1, sum(s['n'] for s in S))
    return out


def check_feasibility(root, quick, workers):
    import multiprocessing as mp
    from env_v11 import V11Env
    cfg = C11.load_config(root / 'config_used.json')
    pstem = C11.PKG / C11.load_parent(root)['stem']
    env = V11Env(C11.cfg_d_for(pstem, 'C1', cfg, clear_target=0.025))
    kin = kinematic(env)
    Ls = [0.0, 0.015, 0.030, 0.050] if not quick else [0.0, 0.030]
    seeds = cfg['eval']['seeds']['FEAS'] + np.arange(2 if quick else 6)
    tasks = [{'parent': str(pstem), 'cfg_path': str(root / 'config_used.json'), 'L': L, 'seed': int(s), 'placement': pl, 'mu': mu}
             for L in Ls for s in seeds for pl, mu in (('v7_shell', 0.45), ('v7_cad', 0.95))]
    with mp.get_context('spawn').Pool(workers) as pool:
        rows = pool.map(feas_run, tasks, chunksize=1)
    dyn = {}
    for L in Ls:
        R = [r for r in rows if r['L'] == L]
        dyn[f'+{1000 * L:.0f} mm scripted lift'] = {k: round(float(np.nanmean([r[k] for r in R])), 3) for k in R[0] if k not in ('L', 'seed', 'stop')}
        dyn[f'+{1000 * L:.0f} mm scripted lift']['stops'] = sorted({r['stop'] for r in R if r['stop']})
    T = env.env.reference.p
    swing_s = T.swing_frac * T.period
    verdict = {}
    for H in (0.025, 0.050):
        k = {f: kin[f]['composite +-0.25 rad']['clear_mm'] >= 1000 * H for f in C11.FOOT}
        best = max(dyn.values(), key=lambda d: min(d['hit25_L' if H == 0.025 else 'hit50_L'], d['hit25_R' if H == 0.025 else 'hit50_R']))
        verdict[f'{1000 * H:.0f} mm'] = {'kinematically reachable L / R (composite authority)': [k['L'], k['R']],
                                          'best scripted hit rate L / R': [best['hit25_L' if H == 0.025 else 'hit50_L'], best['hit25_R' if H == 0.025 else 'hit50_R']]}
    det = {'swing_time_s': round(swing_s, 3), 'cadence_touchdowns_per_s': round(2 / T.period, 2), 'reference_lift_mm': round(1000 * T.lift_m, 1),
           'servo_no_load_speed_rad_s': float(env.env.servo.speed[0]), 'kinematic': kin, 'dynamic_scripted': dyn, 'verdict': verdict}
    report(3, 'feasibility of 25 / 50 mm swing clearance (kinematic and dynamic, per foot)', True, det)
    return det


# ------------------------------------------------------------------------------------------------ 4 scenarios
PERIOD, SWING_FRAC, LIFT_PEAK = C11.REF_PERIOD, 0.39670189006182005, 0.45863896176986263


def _swing_u(phase, leg):
    u = ((phase - (0.25, 0.75)[leg] + 0.5) % 1.0 - 0.5) / SWING_FRAC + 0.5
    return u if 0.0 <= u <= 1.0 else None


def synth(pace=0.025, gap=None, lift=0.025, width_frac=1.0, W0=0.129, sway=0.0, drift_v=0.0, yaw_rate_dps=0.0, kind='walk', stop_t=None, T=500,
          kick_then_drag=False, stance_hop=0.0):
    """kinematic states on the gait clock: each leg swings in its scheduled window (u in [0, 1]), its lowest sole point rising to `lift`
    (sine profile; kick_then_drag: up to `lift` over the first 30 % then back on the floor), landing `gap` ahead of the other foot (default:
    pace x half period), at lateral spacing width_frac x W0. kinds: walk, march (no progress), skate (feet never lift, slide with the torso),
    shuffle (V04-A style: ~2 mm lifts, sideways drift, little progress), lunge."""
    dt = 0.02
    half = PERIOD / 2
    if gap is None:
        gap = pace * half
    states = []
    feet = np.array([[0.0, W0 / 2], [0.0, -W0 / 2]])
    lift_state = [None, None]
    torso = np.zeros(2)
    yaw = 0.0
    for i in range(T):
        t = (i + 1) * dt
        ph = (t / PERIOD) % 1.0
        vc = min(0.025, 0.010 * t)
        xc = 0.5 * 0.010 * min(t, 2.5) ** 2 + 0.025 * max(0.0, t - 2.5)
        yaw = math.radians(yaw_rate_dps) * t
        bf, bl = np.array([math.cos(yaw), math.sin(yaw)]), np.array([-math.sin(yaw), math.cos(yaw)])
        if kind == 'lunge':
            torso = np.array([min(0.10, 0.08 * max(0.0, t - 0.2) ** 2), 0.0])
        elif kind in ('march',):
            torso = np.zeros(2)
        elif kind == 'shuffle':
            torso = torso + np.array([0.004, -drift_v]) * dt
        else:
            torso = torso + (pace * min(1.0, t / 2.5) if pace > 0.025 else vc) * bf * dt + np.array([0.0, -drift_v]) * dt
        side = sway * math.sin(2 * math.pi * (ph - 0.1)) * bl
        z, loads, vel = np.zeros(2), np.array([0.5, 0.5]), np.zeros((2, 2))
        uu = [_swing_u(ph, f) for f in (0, 1)]
        for f in (0, 1):
            u = uu[f]
            o = 1 - f
            if kind == 'skate':
                d = torso + (W0 / 2 if f == 0 else -W0 / 2) * bl - feet[f]
                vel[f] = d / dt
                feet[f] = feet[f] + d
                continue
            if u is None:
                lift_state[f] = None
                continue
            if lift_state[f] is None:
                if kind == 'march':
                    land = feet[f].copy()
                elif kind == 'shuffle':
                    land = feet[f] + np.array([0.002, -drift_v * half])
                else:
                    lat_target = (1 if f == 0 else -1) * width_frac * W0 / 2
                    land = (float(feet[o] @ bf) + gap) * bf + (float(torso @ bl) + lat_target) * bl     # gap ahead of the other foot, at the width
                lift_state[f] = (feet[f].copy(), land)
            p0, land = lift_state[f]
            sm = 0.5 - 0.5 * math.cos(math.pi * u)
            newp = p0 + (land - p0) * sm
            vel[f] = (newp - feet[f]) / dt
            feet[f] = newp
            h = lift if kind != 'shuffle' else 0.002
            if kick_then_drag:
                z[f] = h * math.sin(math.pi * min(1.0, u / 0.3)) if u < 0.3 else 0.0
            else:
                z[f] = h * math.sin(math.pi * u)
            loads[f], loads[o] = 0.0, 1.0
            if stance_hop > 0 and 0.15 <= u <= 0.85:                  # the stance foot also leaves the floor (hop)
                z[o] = stance_hop * math.sin(math.pi * (u - 0.15) / 0.7)
        hips = np.array([torso + 0.087 * bl + side, torso - 0.087 * bl + side])
        hip3 = np.array([[*hips[0], 0.198], [*hips[1], 0.198]])
        sole3 = np.array([[*feet[0], 0.004 + z[0]], [*feet[1], 0.004 + z[1]]])
        states.append({'t': t, 'x_cmd': xc, 'v_cmd': vc, 'torso_xy': torso + side, 'yaw': yaw, 'head_deg': math.degrees(yaw), 'pitch': 0.0 if kind != 'lunge' else 400 * torso[0],
                       'roll': 0.0, 'feet_xy': feet.copy(), 'soles_xy': feet.copy(), 'hip_each_xy': hips, 'hips_xy': hips.mean(axis=0), 'sole_z': z.copy(), 'sole_v': vel,
                       'loads': loads, 'swing_u': [-1.0 if u is None else u for u in uu], 'ramp': min(1.0, t) ** 2 * (3 - 2 * min(1.0, t)), 'hip3': hip3, 'sole3': sole3,
                       'hip_roll_deg': [0.0, 0.0]})
        if stop_t is not None and t >= stop_t:
            break
    return states


def score(states, blk, stopped=False, gamma=0.99):
    r = R11(blk)
    s0 = dict(states[0])
    s0.update({'t': 0.0, 'yaw': 0.0, 'sole_z': np.zeros(2), 'soles_xy': np.array([[0.0, 0.129 / 2], [0.0, -0.129 / 2]]), 'torso_xy': np.zeros(2)})
    r.reset(s0)
    rew = []
    for st in states:
        p = r.tick(st)
        rew.append(p['tick'] + p['event'])
    if stopped:
        r.finish()
        rew[-1] += blk['terminal']['stop_penalty'] + r.stop_charge()
    else:
        rew[-1] += r.finish() + blk['terminal']['ret_ok']
    disc = 0.0
    for x in reversed(rew):
        disc = x + gamma * disc
    return {'total': round(float(sum(rew)), 1), 'walk_parts': {k: round(v, 1) for k, v in r.sum.items()}, 'penalties': {k: round(v, 1) for k, v in r.pen.items()},
            'discounted': round(disc, 1), 'swings': r.n_resolved}


SCEN = {
    'clean straight steps, target clearance, W0 width, 16 mm gap': dict(pace=0.016 / (PERIOD / 2), gap=0.016),
    'clean straight steps at the commanded pace (6 mm gap)': dict(),
    'same + normal lateral weight transfer (20 mm sway)': dict(pace=0.016 / (PERIOD / 2), gap=0.016, sway=0.020),
    'parent-like low clearance (10 mm), otherwise clean': dict(pace=0.016 / (PERIOD / 2), gap=0.016, lift=0.010),
    'brief 30 mm kick then dragging the toe': dict(pace=0.016 / (PERIOD / 2), gap=0.016, lift=0.030, kick_then_drag=True),
    'narrow landings (0.55 x W0; V9-B on the mat)': dict(pace=0.016 / (PERIOD / 2), gap=0.016, width_frac=0.55),
    'wide landings (1.55 x W0)': dict(pace=0.016 / (PERIOD / 2), gap=0.016, width_frac=1.55),
    'sideways drift 8 mm/s + 6 deg/s heading change': dict(pace=0.016 / (PERIOD / 2), gap=0.016, drift_v=0.008, yaw_rate_dps=-1.2),
    'V04-A-style sideways shuffle (2 mm lifts, drifting right)': dict(kind='shuffle', drift_v=0.010),
    'high marching in place (60 mm)': dict(kind='march', lift=0.060),
    'hopping: stance foot lifts 8 mm while the other swings': dict(pace=0.016 / (PERIOD / 2), gap=0.016, stance_hop=0.008),
    'high lift (target) but landing in place (no forward step)': dict(kind='march'),
    'sliding forward on planted feet': dict(kind='skate'),
    'lunge into a stop at 1.6 s': dict(kind='lunge', stop_t=1.6),
}


def check_scenarios(cfg):
    out, ok, why = {}, True, []
    for br in ('A25', 'A50', 'B1', 'B2', 'C1'):
        H = cfg['stages'][br].get('clear_target_m', 0.025)
        blk = C11.v11_block(br, cfg, clear_target=H)
        sc = {}
        for name, kw in SCEN.items():
            kw = dict(kw)
            if 'lift' not in kw and kw.get('kind') not in ('shuffle', 'skate', 'lunge'):
                kw['lift'] = H
            stopped = kw.get('stop_t') is not None
            sc[name] = score(synth(**kw), blk, stopped=stopped)
        out[br] = sc
        clean = sc['clean straight steps, target clearance, W0 width, 16 mm gap']['total']
        must_lose = ['parent-like low clearance (10 mm), otherwise clean', 'V04-A-style sideways shuffle (2 mm lifts, drifting right)', 'high marching in place (60 mm)',
                     'sliding forward on planted feet', 'lunge into a stop at 1.6 s', 'brief 30 mm kick then dragging the toe',
                     'hopping: stance foot lifts 8 mm while the other swings', 'high lift (target) but landing in place (no forward step)']
        if 'width' in blk['v11']['terms']:
            must_lose += ['narrow landings (0.55 x W0; V9-B on the mat)', 'wide landings (1.55 x W0)']
        if 'straight' in blk['v11']['terms']:
            must_lose += ['sideways drift 8 mm/s + 6 deg/s heading change']
        for k in must_lose:
            if sc[k]['total'] >= clean:
                ok = False
                why.append(f'{br}: {k} {sc[k]["total"]} >= clean {clean}')
        bad_floor = min(sc[k]['total'] for k in ('V04-A-style sideways shuffle (2 mm lifts, drifting right)', 'high marching in place (60 mm)', 'sliding forward on planted feet'))
        if sc['parent-like low clearance (10 mm), otherwise clean']['total'] <= bad_floor:
            why.append(f'{br}: note - low-clearance walking scores at or below the shuffle / march / skate floor')
        sway = sc['same + normal lateral weight transfer (20 mm sway)']['total']
        if sway < 0.97 * clean:
            ok = False
            why.append(f'{br}: sway {sway} < 0.97 x clean {clean}')
    report(4, 'reward scenarios: clean straight steps at the target beat every failure mode per stage; normal weight transfer free', ok,
           {'why': why, **{b: {k: v['total'] for k, v in d.items()} for b, d in out.items()}})
    return out


# ------------------------------------------------------------------------------------------------ 5 stop value
def check_stop_value(root, cfg, n_eps):
    from stable_baselines3 import PPO
    from env_v11 import V11Env
    out, ok = {}, True
    for br in ('A50', 'C1'):
        blk = C11.v11_block(br, cfg, clear_target=0.05 if br == 'A50' else 0.025)
        syn = {}
        for kw_name, kw in (('clean', dict(pace=0.016 / (PERIOD / 2), gap=0.016, lift=blk['v11']['clear_target_m'])), ('poor (5 mm lift, narrow, drifting)', dict(lift=0.005, width_frac=0.5, drift_v=0.01))):
            full = score(synth(**kw), blk)
            for ts in (1.0, 3.0, 6.0, 9.5):
                st = score(synth(stop_t=ts, **kw), blk, stopped=True)
                syn[f'{kw_name} stopped at {ts} s'] = {'total': st['total'], 'full': full['total']}
                if st['total'] >= full['total']:
                    ok = False
        out[br] = {'synthetic': syn}
        pstem = C11.PKG / C11.load_parent(root)['stem']
        env = V11Env(C11.cfg_d_for(pstem, br, cfg, clear_target=blk['v11']['clear_target_m']))
        C11.push_state(env)
        pol = PPO.load(str(pstem) + '.zip', device='cpu')
        worst = []
        for k in range(n_eps):
            env.set_eval(('v7_shell', 'v7_cad')[k % 2], C11.EVAL_KG, 'pi', (0.45, 0.95)[k % 2])
            obs, _ = env.reset(seed=cfg['eval']['seeds']['CHECK'] + 300 + k)
            rew, stopv = [], []
            while True:
                R = env.r9
                rem = (-R.k_clear * max(0.0, R.n_exp - R.n_resolved) - R.St['w'] * 0.556 * max(0, R.T - R.n_ticks) if 'clearance' in R.terms else 0.0) \
                    + (-R.str_rate * max(0, R.T - R.n_ticks) if 'straight' in R.terms else 0.0) \
                    + (-(R.k_width + R.k_lean) * max(0.0, R.n_exp - R.n_width) if 'width' in R.terms else 0.0)
                stopv.append(cfg['terminal']['stop_penalty'] + rem)
                obs, r, t, tr, info = env.step(pol.predict(obs[None], deterministic=True)[0][0])
                rew.append(r)
                if t or tr:
                    break
            disc, cont = 0.0, []
            for x in reversed(rew):
                disc = x + 0.99 * disc
                cont.append(disc)
            cont = cont[::-1]
            margin = min(c - s for c, s in zip(cont[:-1], stopv[:-1]))
            worst.append(round(margin, 2))
            ok &= margin > 0
        out[br]['real_fixture_min_margin_continue_minus_stop'] = worst
    report(5, 'ending early never pays (synthetic stops at 1/3/6/9.5 s; real fixture episodes tick by tick, discounted)', ok, out)


# ------------------------------------------------------------------------------------------------ 6 limits + dry run
def check_limits(root, cfg, quick):
    from stable_baselines3.common.vec_env import DummyVecEnv
    from env_v11 import V11Env
    import v11_train as VT
    pstem = C11.PKG / C11.load_parent(root)['stem']
    own = json.loads(Path(str(pstem) + '_config.json').read_text())
    d11 = C11.cfg_d_for(pstem, 'C1', cfg, clear_target=0.025)
    fo, fn = C11.flat(own), C11.flat(d11)
    diff = sorted(k for k in set(fo) | set(fn) if fo.get(k) != fn.get(k) and not k.startswith('robust.v10.'))
    e = V11Env(d11).env
    lim = {'stop_tilt_deg': e.g['stop_tilt_deg'], 'stop_gyro_rad_s': e.g['stop_gyro'], 'stop_heading_deg': e.g['stop_heading_deg'], 'break_impact_bw': e.cfg2.break_impact_bw,
           'residual_scale': e.cfg2.residual.residual_scale, 'residual_filter': e.cfg2.residual.residual_filter, 'joint_lo_deg': np.degrees(e.joint_lo).round(1).tolist(),
           'joint_hi_deg': np.degrees(e.joint_hi).round(1).tolist()}
    dry, okd = {}, True
    import os
    tmp = C11.run_root(f'_dry_{os.getpid()}', fixture=True)                 # per process: the two overnight lanes run this concurrently
    tmp.mkdir(parents=True, exist_ok=True)
    (tmp / 'parent.json').write_text((root / 'parent.json').read_text())
    (tmp / 'config_used.json').write_text((root / 'config_used.json').read_text())
    sb = {'B1': {'stem': C11.load_parent(root)['stem'], 'checkpoint': 'fixture', 'sha256': ''}, 'B2': {'stem': C11.load_parent(root)['stem'], 'checkpoint': 'fixture', 'sha256': ''},
          'clear_target_m': 0.025}
    (tmp / 'select_A.json').write_text(json.dumps({'choice': 'parent', 'checkpoint': 'fixture', 'stem': C11.load_parent(root)['stem'], 'sha256': '', 'clear_target_m': 0.025}))
    (tmp / 'select_B.json').write_text(json.dumps(sb))
    for br in (C11.BRANCHES if not quick else ('A25', 'C2')):
        model, venv, _, info, _ = VT.build(tmp, br, cfg, None, 2, DummyVecEnv, 0)
        obs = venv.reset()
        fin = True
        for _ in range(150):
            act, _ = model.predict(obs, deterministic=False)
            obs, r, dn, infos = venv.step(act)
            fin &= bool(np.all(np.isfinite(obs)) and np.all(np.isfinite(r)))
        opt_fresh = all(len(s) == 0 for s in model.policy.optimizer.state.values()) if hasattr(model.policy.optimizer, 'state') else None
        dry[br] = {'finite': fin, 'terms': info['terms'], 'H_mm': 1000 * info['clear_target_m'], 'optimizer_state_fresh_at_handoff': opt_fresh, 'steps_start': int(model.num_timesteps)}
        okd &= fin and model.num_timesteps == 0
        if br in ('A25', 'C2'):
            fp = VT.fork_parity(model, C11.PKG / C11.load_parent(root)['stem'], C11.cfg_d_for(C11.PKG / C11.load_parent(root)['stem'], br, cfg, clear_target=0.025), cfg, ticks=60)
            dry[br]['fork_parity_before_any_update'] = fp
            okd &= fp['ok']
        venv.close()
    import shutil
    shutil.rmtree(tmp)
    ok = diff == [] and lim['stop_tilt_deg'] == 15.0 and lim['stop_gyro_rad_s'] == 3.0 and lim['stop_heading_deg'] == 20.0 and okd
    report(6, 'every non-reward setting = the parent (Pi stop limits, joint limits, gait, filter); handoff + dry run of every branch', ok,
           {'non_reward_config_keys_changed': diff, 'limits': lim, 'dry_run': dry})


# ------------------------------------------------------------------------------------------------ 7 rules
def rules(cfg):
    return {'select': cfg['select'], 'compare': cfg['compare'], 'score11': cfg['score11'], 'eval': cfg['eval'], 'handoff': cfg['handoff'], 'budgets_equal_within_stage': True,
            'stages': cfg['stages'], 'lean_study': cfg['lean_study'],
            'final': 'v11_overnight.py: both frozen parents + all twelve candidates (each branch DEV-selected; shared A if different) on FINAL seeds x 2 placements x low / normal x '
                     '10 s and 20 s, common 25 mm basis; each candidate vs its immediate parent and its frozen parent; C1 vs C2 per parent with the TIE rule; LOST checks C vs B and '
                     'B vs the shared A; same stage across parents (paired)',
            'videos': 'representative = the normal-grip 20 s FINAL episode whose mean score11 over the four C finalists is closest to the median, rendered for both parents and the '
                      'four finalists; failure = each finalist\'s worst 20 s episode (a stop first, then the lowest score11), rendered with its own parent'}


def check_rules(cfg):
    p = C11.RESULTS / 'rules_frozen.json'
    R = rules(cfg)
    if not p.exists():
        C11.RESULTS.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps({'written': time.strftime('%Y-%m-%dT%H:%M:%S'), **R}, indent=1) + '\n')
    cur = json.loads(p.read_text())
    same = {k: v for k, v in cur.items() if k != 'written'} == json.loads(json.dumps(R))
    report(7, 'selection / comparison rules frozen before any V11 training', same, {'file': str(p.relative_to(C11.PKG)), 'written': cur['written'], 'matches_config': same})


# ------------------------------------------------------------------------------------------------ 8 lean
def check_lean(cfg, out, seeds, workers):
    import v11_lean as VL
    P = {'V9-B 6500k': str(C11.V9B) + '.zip', 'V10-B 6000k': str(CAND['V10-B 6000k (partial run)']) + '.zip'}
    res = VL.study(P, {n: C11.V9B for n in P}, cfg, {n: C11.CONFIG for n in P}, out, seeds=seeds, workers=workers)
    det = {n: {k: s[k] for k in ('episodes', 'episodes_with_event', 'events', 'by_class', 'growing_subtypes', 'completed')} | {'outcomes': s['outcomes']} for n, s in res['summary'].items()}
    report(8, 'forward-pitch allowance study on both parents (simulation only; Pi limits unchanged)', True, det)
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--quick', action='store_true')
    ap.add_argument('--config', default=None)
    ap.add_argument('--out', default=str(C11.RESULTS / 'preflight'))
    ap.add_argument('--workers', type=int, default=9)
    a = ap.parse_args()
    cfg = C11.load_config(a.config)
    t0 = time.time()
    root = check_parent(a.quick)
    rep = {}
    rep['examples'], _ = check_examples(root, a.quick, a.workers)
    rep['feasibility'] = check_feasibility(root, a.quick, a.workers)
    rep['scenarios'] = check_scenarios(cfg)
    check_stop_value(root, cfg, 2 if a.quick else 4)
    check_limits(root, cfg, a.quick)
    check_rules(cfg)
    if not a.quick:
        rep['lean'] = check_lean(cfg, Path(a.out) / 'lean_parents', None, a.workers)
    ok = all(r['pass'] for r in RES)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / ('preflight_quick.json' if a.quick else 'preflight.json')).write_text(json.dumps({'passed': ok, 'checks': RES, **rep, 'minutes': round((time.time() - t0) / 60, 1)},
                                                                                            indent=1, default=float) + '\n')
    print(f"PREFLIGHT {'PASSED' if ok else 'FAILED'} ({(time.time() - t0) / 60:.1f} min) -> {out}", flush=True)
    sys.exit(0 if ok else 1)


if __name__ == '__main__':
    main()
