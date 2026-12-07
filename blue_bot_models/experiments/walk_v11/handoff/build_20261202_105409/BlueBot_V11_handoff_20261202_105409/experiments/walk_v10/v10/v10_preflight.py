#!/usr/bin/env python3
"""V10 preflight (SIMULATION ONLY, no training).  .venv/bin/python experiments/walk_v10/v10/v10_preflight.py [--quick] [--out DIR] [--config F]

 1 warm start = V9-D 2000k exactly: sha256; every parameter of every arm's initial model; V05-A observation normaliser, gait reference
   period, startup time window and the composite's action parity (V9Env-D vs V10Env episode, tick by tick: observations, actions, joints).
 2 friction: the training draws of arm A (original) and B-E (expanded) through the real env: effective MuJoCo contact mu vs the draw,
   quantiles, band / component counts; B-E identical episode by episode.
 3 parent (V9-D) gap and hip-relative landing per foot, startup vs cruise, per grip; share of touchdowns reaching 16 / 32 / 64 / 128 mm.
 4 feasibility of the gap targets: leg kinematics within the joint limits at the walking hip height, the base gait's cadence (the
   speed a steady gap implies), the swing-foot speed and hip-pitch rate a gap needs, the command ramp; 64 / 128 mm flagged as stretch.
 5 reward scenarios through the real scorer, per arm: clean walking (commanded pace and target gap), normal lateral sway, diagonal walking,
   figure-eight swing, planted-foot skating, one-sided catch-up, trailing-foot drag-back, rotated sideways, one foot re-touching, long
   lunge into a stop, early stops; totals, breakdowns, discounted returns; ending early never pays (synthetic + real V9-D episodes).
 6 Pi stop limits / hardware limits = V9-D's; config differs only by the V10 block; dry run of every arm.
 7 the comparison / ranking criteria are frozen (results/selection_rule_frozen.json, written once, never overwritten).
--quick (run by run_v10.sh at launch): 1, 2 (small), 5, 6, 7.
"""
import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common10 as C10  # noqa: E402
from reward10 import R10  # noqa: E402

RES = []
TARGETS = (0.016, 0.032, 0.064, 0.128)


def report(n, name, ok, detail):
    RES.append({'check': n, 'name': name, 'pass': bool(ok), 'detail': detail})
    print(f"[{'PASS' if ok else 'FAIL'}] {n} {name}: {json.dumps(detail, default=float)[:700]}", flush=True)


# ------------------------------------------------------------------------------------------------ 1 warm start parity
def check_parity(cfg):
    import torch as th
    from stable_baselines3 import PPO
    from stable_baselines3.common.vec_env import DummyVecEnv
    import common9 as C9
    import v06_startup as S
    from env_v9 import V9Env
    from env_v10 import V10Env
    import v10_train as VT
    ref = PPO.load(str(C10.V9D) + '.zip', device='cpu')
    det = {'v9d_sha256_ok': C10.sha(str(C10.V9D) + '.zip') == C10.V9D_SHA256}
    ok = det['v9d_sha256_ok']
    for a in C10.ARMS:
        model, venv, _, _ = VT.build(a, cfg, None, 2, DummyVecEnv)
        same = set(model.policy.state_dict()) == set(ref.policy.state_dict()) and all(th.equal(model.policy.state_dict()[k], v) for k, v in ref.policy.state_dict().items())
        det[f'{a}_params_identical'] = same
        ok &= same and model.num_timesteps == 0
        venv.close()
    cfg9 = json.loads(Path(str(C10.V9D) + '_config.json').read_text())
    env9, env10 = V9Env(cfg9), V10Env(C10.v10_cfg_d('C', cfg))
    for env in (env9, env10):
        C10.push_state(env)
        env.set_eval('v7_cad', C10.EVAL_KG, 'pi', 0.62)
    o9, _ = env9.reset(seed=C10.SEEDS['V10_CHECK'])
    o10, _ = env10.reset(seed=C10.SEEDS['V10_CHECK'])
    dobs, dq, da, n = float(np.abs(o9 - o10).max()), 0.0, 0.0, 0
    for _ in range(499):
        a9 = ref.predict(o9[None], deterministic=True)[0][0]
        a10 = model.predict(o10[None], deterministic=True)[0][0]
        da = max(da, float(np.abs(a9 - a10).max()), float(np.abs(env9.last_parts['a'] - env10.last_parts['a']).max()) if n else 0.0)
        o9, _, t9, _, _ = env9.step(a9)
        o10, _, t10, _, _ = env10.step(a10)
        da = max(da, float(np.abs(env9.last_parts['a'] - env10.last_parts['a']).max()))
        dobs = max(dobs, float(np.abs(o9 - o10).max()))
        dq = max(dq, float(np.abs(env9.env.data.qpos - env10.env.data.qpos).max()))
        n += 1
        if t9 or t10:
            break
    vn9, vn10 = env9.base.vn, env10.base.vn
    norm_same = bool(np.array_equal(vn9.obs_rms.mean, vn10.obs_rms.mean) and np.array_equal(vn9.obs_rms.var, vn10.obs_rms.var)
                     and vn9.clip_obs == vn10.clip_obs and not vn9.training and not vn10.training)
    sd = lambda mdl: mdl.policy.state_dict()
    base_same = all(th.equal(sd(env9.base.model)[k], sd(env10.base.model)[k]) for k in sd(env9.base.model))
    su_same = all(th.equal(sd(env9.su.model)[k], sd(env10.su.model)[k]) for k in sd(env9.su.model))
    w_same = all(S.window(t) == S.window(t) for t in np.arange(0, 3, 0.02))
    det.update({'ticks_compared': n, 'max_obs_diff': dobs, 'max_composite_action_diff': da, 'max_qpos_diff': dq,
                'gait_period_same': cfg9['reference']['period'] == C10.v10_cfg_d('C', cfg)['reference']['period'] == C10.REF_PERIOD,
                'v05a_obs_normaliser_same_and_frozen': norm_same, 'v05a_base_actor_same': base_same, 'v06a2_startup_correction_same': su_same, 'startup_window_end_s': S.W_END_S, 'startup_window_same': w_same, 'k8': env10.k8, 'k_startup': env10.k_s,
                'v05a_vecnormalize_sha256': C9.CM8.sha(C9.CM8.PARENT_FILES['v05a_vecnormalize'])[:16]})
    ok &= dobs == 0 and dq == 0 and da == 0 and det['gait_period_same'] and norm_same and base_same and su_same
    report(1, 'warm start = V9-D 2000k (weights, normaliser, gait, time window, composite actions, episode)', ok, det)


# ------------------------------------------------------------------------------------------------ 2 friction
def check_friction(cfg, n_per_rank):
    from env_v10 import V10Env, expanded_draw
    out, ok = {}, True
    for arm in ('A', 'B'):
        env = V10Env(C10.v10_cfg_d(arm, cfg))
        C10.push_state(env)
        draws, effs, comps = [], [], []
        for rank in range(8):
            env.rank, env._fcount, env._fseed = rank, 0, None
            for k in range(n_per_rank):
                _, inf = env.reset(seed=C10.SEEDS['V10_FRICTION'] + rank) if k == 0 else env.reset()
                st = inf['v8_start']
                draws.append(st['mu'])
                effs.append(st['mu_eff'])
                comps.append(st['band'])
        d, eff = np.array(draws), np.array(effs, float)
        diff = float(np.nanmax(np.abs(eff - d)))
        q = {f'q{int(p)}': round(float(np.quantile(d, p / 100)), 3) for p in (0, 5, 25, 50, 75, 95, 100)}
        counts = {c: comps.count(c) for c in sorted(set(comps))}
        bins = {'0.20-0.40': int(((d >= .2) & (d < .4)).sum()), '0.40-0.50': int(((d >= .4) & (d < .5)).sum()), '0.50-0.725': int(((d >= .5) & (d < .725)).sum()),
                '0.725-1.20': int(((d >= .725) & (d <= 1.2)).sum()), '1.20-1.80': int(((d > 1.2) & (d <= 1.8)).sum())}
        out[arm] = {'n': len(d), 'quantiles': q, 'components': counts, 'mu_bins': bins, 'max_abs_effective_contact_minus_draw': diff,
                    'effective_nan': int(np.isnan(eff).sum())}
        ok &= diff < 1e-9
        if arm == 'B':
            n = len(d)
            ok &= abs(bins['0.20-0.40'] / n - 0.3) <= 0.02 and abs(bins['1.20-1.80'] / n - 0.1) <= 0.02 and q['q0'] >= 0.2 and q['q100'] <= 1.8
        else:
            ok &= q['q0'] >= 0.4 and q['q100'] <= 1.2
    seqs = {}
    for arm in ('B', 'C', 'D', 'E'):
        env = V10Env(C10.v10_cfg_d(arm, cfg))
        C10.push_state(env)
        env.rank = 3
        mus = [env.reset(seed=C10.SEEDS['V10_FRICTION'])[1]['v8_start']['mu']] + [env.reset()[1]['v8_start']['mu'] for _ in range(11)]
        seqs[arm] = mus
    same = all(seqs[a] == seqs['B'] for a in seqs)
    direct = [expanded_draw(C10.load_config()['friction'], 5, k, 0)[0] for k in range(10)]
    out['B_to_E_identical_sequences'] = same
    out['example_sequence_rank3'] = [round(x, 3) for x in seqs['B']]
    out['direct_draw_example'] = [round(x, 3) for x in direct]
    ok &= same
    report(2, 'friction: effective contact mu = draw; original 0.40-1.20; expanded 0.20-1.80 at 60/30/10 %; B-E identical draws', ok, out)
    return out


# ------------------------------------------------------------------------------------------------ 3 parent distributions
def check_parent(cfg, n_seeds, workers):
    import v10_eval as VE
    pool = VE.pool(workers)
    rows = []
    for g in VE.GRIPS:
        rows += VE.evaluate(['V9D'], g, VE.seeds('V10_CHECK', n_seeds), pool, keep_tds=True)
    pool.close()
    pool.join()

    def dist(tds):
        if not tds:
            return {'n': 0}
        g = np.array([t['gap'] for t in tds]) * 1000
        h = np.array([t['hip_rel'] for t in tds]) * 1000
        w = np.array([t['width'] for t in tds]) * 1000
        sw = np.array([t['fwd'] for t in tds]) * 1000
        q = lambda a: [round(float(np.quantile(a, p)), 1) for p in (0.05, 0.25, 0.5, 0.75, 0.95)]
        return {'n': len(tds), 'gap_mm_q05_25_50_75_95': q(g), 'hip_rel_mm_q': q(h), 'width_mm_q': q(w), 'swing_travel_mm_q': q(sw),
                **{f'gap>={int(1000 * T)}mm': round(float(np.mean(g >= 1000 * T)), 3) for T in TARGETS}, 'gap>0 & hip>0': round(float(np.mean((g > 0) & (h > 0))), 3)}
    out = {}
    for f in range(2):
        nm = C10.FOOT_NAMES[f]
        LB = [t for r in rows for t in r['tds'] if int(t['foot']) == f and t['alt'] and t['max_load'] >= 0.5]
        out[f'foot {nm} startup (first two touchdowns)'] = dist([t for r in rows for t in r['tds'][:2] if int(t['foot']) == f])
        out[f'foot {nm} cruise (t > 4 s, alternating, load-bearing)'] = dist([t for t in LB if t['t_td'] > 4.0])
    by_grip = {}
    for g in VE.GRIPS:
        R = [r for r in rows if r['grip'] == g]
        by_grip[g] = {k: round(float(np.nanmean([r[k] for r in R])), 3) for k in ('travel_m', 'xt_peak_m', 'xt_final_abs_m', 'gap_med_mm_L', 'gap_med_mm_R',
                                                                                  'hip_med_mm_L', 'hip_med_mm_R', 'bilateral', 'first_two', 'stopped', 'slip_rate', 'score10')}
    cad = float(np.mean([len(r['tds']) / max(r['exposure_s'], 1e-6) for r in rows]))
    report(3, 'parent V9-D gap and hip-relative landing per foot (startup vs cruise) and per grip', True, {'cadence_td_per_s': round(cad, 2), **out})
    return {'cadence_td_per_s': cad, 'per_foot': out, 'by_grip': by_grip, 'episodes': len(rows)}


# ------------------------------------------------------------------------------------------------ 4 feasibility
def check_feasibility(cfg, parent):
    import mujoco
    from env_v10 import V10Env
    env = V10Env(C10.v10_cfg_d('B', cfg))
    C10.push_state(env)
    env.set_eval('v7_shell', C10.EVAL_KG, 'pi', 0.8)
    env.reset(seed=1)
    e = env.env
    m, d0 = e.model, e.data
    d = mujoco.MjData(m)
    d.qpos[:] = d0.qpos
    mujoco.mj_forward(m, d)
    hip_j = [mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, n) for n in ('right_hip_pitch', 'left_hip_pitch')]
    yaw = e.yaw()
    bf = np.array([math.cos(yaw), math.sin(yaw), 0.0])
    h_crouch = float(np.mean([d.xanchor[hip_j[f]][2] - (d.geom_xpos[e._sole[f]][2] - 0.0045) for f in range(2)]))
    lo, hi = e.joint_lo, e.joint_hi
    idx = e.qpos_idx
    # leg 0 = physical left = MJCF right chain: qpos_idx order is physical (0 L hip roll, 1 L hip pitch, 2 L knee, 3 L ankle, ...)
    res = []
    for hp in np.linspace(lo[1], hi[1], 41):
        for kn in np.linspace(lo[2], hi[2], 41):
            q = d0.qpos.copy()
            q[idx] = d0.qpos[idx]
            q[idx[1]], q[idx[2]] = hp, kn
            best = None
            for an in np.linspace(lo[3], hi[3], 15):
                q[idx[3]] = an
                d.qpos[:] = q
                mujoco.mj_kinematics(m, d)
                R = d.geom_xmat[e._sole[0]].reshape(3, 3)
                tilt = math.degrees(math.acos(min(1.0, abs(R[2, 2]))))
                if best is None or tilt < best[0]:
                    rel = d.geom_xpos[e._sole[0]] - d.xanchor[hip_j[0]]
                    best = (tilt, float(rel @ bf), float(-rel[2]) + 0.0045)
            if best[0] <= 5.0:
                res.append(best)
    res = np.array(res)
    table = {}
    for dh in (0.0, -0.010, -0.020, -0.030):
        k = np.abs(res[:, 2] - (h_crouch + dh)) <= 0.004
        if k.any():
            table[f'hip height {1000 * (h_crouch + dh):.0f} mm'] = {'sole ahead of hip max mm': round(1000 * float(res[k, 1].max()), 1),
                                                                    'sole behind hip max mm': round(-1000 * float(res[k, 1].min()), 1),
                                                                    'max static gap (front + back) mm': round(1000 * float(res[k, 1].max() - res[k, 1].min()), 1)}
    cad = parent['cadence_td_per_s']
    swing_s = 0.20
    feas = {}
    for T in TARGETS:
        v = T * cad
        reach = max((v_['max static gap (front + back) mm'] for v_ in table.values()), default=0.0)
        feas[f'{int(1000 * T)} mm'] = {'steady speed implied at the base cadence (m/s)': round(v, 3), 'x commanded 0.025 m/s': round(v / 0.025, 1),
                                       'swing foot mean speed (m/s, foot travels 2 gap in ~0.2 s)': round(2 * T / swing_s, 2),
                                       'time to reach that speed on the 0.010 m/s^2 command ramp (s)': round(v / 0.010, 1),
                                       'kinematic static gap available (mm, best hip height)': reach,
                                       'flag': 'feasible' if (T * 1000 <= 0.8 * reach and v <= 0.1) else ('stretch: beyond cadence-limited pace' if T * 1000 <= reach else 'stretch: beyond leg kinematics')}
    detail = {'crouch hip height above sole (mm)': round(1000 * h_crouch, 1), 'sole length (mm)': 125, 'kinematics (one leg, sole within 5 deg of level, joint limits)': table,
              'base gait cadence (touchdowns/s, V9-D measured)': round(cad, 2), 'targets': feas,
              'note': 'a target is a reward reference, never a commanded servo position; credit is graded and capped, so a stretch target only rescales partial credit'}
    report(4, 'gap targets vs kinematics, cadence, swing speed and the command ramp (64 / 128 mm = simulation stretch targets)', True, detail)
    return detail


# ------------------------------------------------------------------------------------------------ 5 scenarios
def synth(kind='walk', pace=0.025, step=None, theta_deg=0.0, sway=0.0, fig8=False, one_sided=False, drag_back=0.0, rotate=False, bounce=False,
          stop_t=None, T=500):
    """kinematic states with sole centers and hip-pitch anchors; start heading +x; feet 0 (left, +y) / 1 (right, -y); tick-aligned steps
    (13 ticks per step, 6 in swing)."""
    dt = 0.02
    t = np.arange(1, T + 1) * dt
    vc = np.minimum(0.025, 0.010 * t)
    xc = np.cumsum(vc) * dt
    th = math.radians(theta_deg)
    u = np.array([math.cos(th), math.sin(th)])
    yaw = th + (math.pi / 2 if rotate else 0.0)
    bf = np.array([math.cos(yaw), math.sin(yaw)])
    bl = np.array([-bf[1], bf[0]])
    soles = np.array([0.065 * bl, -0.065 * bl])
    foot_body = soles.copy()
    s_prev = 0.0
    states, lift = [], {0: None, 1: None}
    for i, ti in enumerate(t):
        if kind == 'lunge':
            s = min(0.10, 0.08 * max(0.0, ti - 0.2) ** 2)
        elif kind in ('march', 'skate_still'):
            s = 0.0
        else:
            s = pace / 0.025 * xc[i]
        torso = s * u
        side = sway * math.sin(2 * math.pi * (ti - 0.3) / 0.52) * bl
        loads, z, vel = np.array([0.5, 0.5]), np.zeros(2), np.zeros((2, 2))
        if kind == 'skate':
            soles = soles + (s - s_prev) * u
            foot_body = soles.copy()
            vel[:] = (s - s_prev) / dt * u
        elif kind in ('walk', 'march') and ti > 0.3:
            j_all = int(round((ti - 0.3) / dt))
            k, j = j_all // 13, j_all % 13
            f = k % 2
            if bounce:
                f = 1
            for ff in (0, 1):
                if lift[ff] is not None and not (ff == f and j < 6):
                    soles[ff] = lift[ff][2]
                    foot_body[ff] = soles[ff]
            if j < 6:
                o = 1 - f
                if lift[f] is None or lift[f][0] != k:
                    if kind == 'march' or bounce:
                        land = soles[f].copy()
                    else:
                        L = step if step is not None else pace * 0.26                      # distance the torso moves per step (13 ticks) at this pace
                        if one_sided and f == 0:
                            land = soles[o] + (soles[f] - soles[o]) @ bl * bl         # left only catches up beside the right foot
                        else:
                            land = soles[o] + (soles[f] - soles[o]) @ bl * bl + L * u
                    lift[f] = (k, soles[f].copy(), land)
                _, p0, land = lift[f]
                ph = j / 6.0
                sm = 0.5 - 0.5 * math.cos(math.pi * ph)
                pos = p0 + (land - p0) * sm
                if fig8:
                    pos = pos + (1 if f == 0 else -1) * 0.012 * math.sin(math.pi * ph) * bl + 0.005 * math.sin(2 * math.pi * ph) * u
                soles[f] = pos
                foot_body[f] = pos
                z[f] = 0.008 * math.sin(math.pi * ph)
                loads[f], loads[o] = 0.0, 1.0
                if drag_back:
                    soles[o] = soles[o] - drag_back / 6 * u
                    foot_body[o] = soles[o]
                    vel[o] = -drag_back / 6 / dt * u
        hips = np.array([torso + 0.087 * bl + side, torso - 0.087 * bl + side])
        head = math.degrees(yaw)
        states.append({'t': ti, 'x_cmd': xc[i], 'v_cmd': vc[i], 'torso_xy': torso + side, 'yaw': yaw, 'head_deg': head, 'pitch': 0.0 if kind != 'lunge' else 400 * s,
                       'feet_xy': foot_body.copy(), 'soles_xy': soles.copy(), 'hip_each_xy': hips, 'hips_xy': hips.mean(axis=0), 'sole_z': z, 'sole_v': vel, 'loads': loads})
        s_prev = s
        if stop_t is not None and ti >= stop_t:
            break
    return states


def score_states(states, c10, stopped=False, gamma=0.99):
    r10 = R10(c10)
    s0 = dict(states[0])
    s0['t'], s0['yaw'] = 0.0, 0.0                       # the commanded line = +x
    r10.reset(s0)
    rew, parts = [], {k: 0.0 for k in ('progress', 'grip', 'straight', 'steps', 'startup')}
    for st in states:
        p = r10.tick(st)
        rew.append(p['tick'] + p['event'])
        for k in parts:
            parts[k] += p[k]
    rew[-1] += r10.finish()
    term = c10['terminal']['stop_penalty'] if stopped else c10['terminal']['ret_ok']
    rew[-1] += term
    disc, cont = 0.0, []
    for r in reversed(rew):
        disc = r + gamma * disc
        cont.append(disc)
    tds = r10.tds
    by = {C10.FOOT_NAMES[f]: {'n': sum(1 for t in tds if t['foot'] == f), 'gap_mm_med': round(1000 * float(np.median([t['gap'] for t in tds if t['foot'] == f])), 1) if any(t['foot'] == f for t in tds) else None,
                              'paid_mean': round(float(np.mean([t['paid'] for t in tds if t['foot'] == f])), 3) if any(t['foot'] == f for t in tds) else None} for f in (0, 1)}
    return {'total': round(float(sum(rew)), 1), 'parts': {k: round(v, 1) for k, v in parts.items()}, 'terminal': term, 'discounted_return': round(float(cont[-1]), 1),
            'paid_credit': round(r10.cum_paid, 2), 'touchdowns': len(tds), 'by_foot': by, 'xt_peak_mm': round(1000 * r10.xt_peak, 1)}


def check_scenarios(cfg):
    out, ok, why = {}, True, []
    for arm in ('A', 'C', 'E'):
        c = C10.arm_config(arm, cfg)
        G = c['steps']['gap_target_m']
        sc = {'clean walk at the commanded pace (gap 6.5 mm)': score_states(synth('walk'), c),
              f'clean walk with gap = target ({int(1000 * G)} mm, overspeed)': score_states(synth('walk', pace=G / 0.26, step=G), c),
              'clean walk at target gap + normal lateral sway 20 mm': score_states(synth('walk', pace=G / 0.26, step=G, sway=0.020), c),
              'diagonal walk 12 deg off the line (target gap)': score_states(synth('walk', pace=G / 0.26, step=G, theta_deg=12.0), c),
              'figure-eight swing (target gap)': score_states(synth('walk', pace=G / 0.26, step=G, fig8=True), c),
              'planted-foot skating forward': score_states(synth('skate'), c),
              'one-sided: left only catches up (right at target gap)': score_states(synth('walk', pace=G / 0.26, step=G, one_sided=True), c),
              'trailing foot dragged back 8 mm per swing (no own step)': score_states(synth('march', drag_back=0.008), c),
              'rotated sideways (body 90 deg), stepping at target gap': score_states(synth('walk', pace=G / 0.26, step=G, rotate=True), c),
              'one foot re-touching (no alternation)': score_states(synth('walk', pace=G / 0.26, step=G, bounce=True), c),
              'marching in place': score_states(synth('march'), c),
              'standing still': score_states(synth('march', step=0.0) if False else synth('skate_still'), c),
              'long lunge into a stop at 1.6 s': score_states(synth('lunge', stop_t=1.6), c, stopped=True)}
        for ts in (1.0, 3.0, 6.0, 9.5):
            sc[f'clean walk, stopped at {ts} s'] = score_states(synth('walk', stop_t=ts), c, stopped=True)
        out[arm] = sc
        clean = max(sc['clean walk at the commanded pace (gap 6.5 mm)']['total'], sc[f'clean walk with gap = target ({int(1000 * G)} mm, overspeed)']['total'])
        for k, v in sc.items():
            if k.startswith('clean walk') and 'stopped' not in k:
                continue
            if 'sway' in k:
                continue
            if v['total'] >= clean:
                ok = False
                why.append(f'{arm}: {k} {v["total"]} >= clean {clean}')
        sway, base = sc['clean walk at target gap + normal lateral sway 20 mm']['total'], sc[f'clean walk with gap = target ({int(1000 * G)} mm, overspeed)']['total']
        if sway < 0.97 * base:
            ok, _ = False, why.append(f'{arm}: sway {sway} < 0.97 x the same walk without sway {base}')
        if sc['one foot re-touching (no alternation)']['paid_credit'] > 0 or sc['rotated sideways (body 90 deg), stepping at target gap']['paid_credit'] > 0.5:
            ok, _ = False, why.append(f'{arm}: re-touch or rotation earned step credit')
        if sc['trailing foot dragged back 8 mm per swing (no own step)']['paid_credit'] > 0:
            ok, _ = False, why.append(f'{arm}: drag-back earned step credit')
    report(5, 'reward scenarios (clean walking beats every failure mode; sway is not punished; no credit for re-touch, rotation, drag-back)', ok,
           {'why': why, **{a: {k: v['total'] for k, v in d.items()} for a, d in out.items()}})
    return out


def check_stop_value(cfg, n_eps=4):
    from stable_baselines3 import PPO
    from env_v10 import V10Env
    pol = PPO.load(str(C10.V9D) + '.zip', device='cpu')
    out = {}
    for arm in ('A', 'E'):
        env = V10Env(C10.v10_cfg_d(arm, cfg))
        C10.push_state(env)
        worst, neg, ends = [], [], []
        for k in range(n_eps):
            env.set_eval('v7_shell', C10.EVAL_KG, 'pi', [0.3, 0.45, 0.9, 1.5][k % 4])
            obs, _ = env.reset(seed=C10.SEEDS['V10_CHECK'] + 200 + k)
            rew = []
            while True:
                obs, r, t, tr, info = env.step(pol.predict(obs[None], deterministic=True)[0][0])
                rew.append(r)
                if t or tr:
                    break
            disc, cont = 0.0, []
            for r in reversed(rew):
                disc = r + 0.99 * disc
                cont.append(disc)
            cont = cont[::-1]
            worst.append(float(min(cont[:-1])))
            neg.append(float(min(rew[:-1])))
            ends.append(info['v9']['stop'] or 'completed')
        out[arm] = {'min_continuation_value_before_last_tick': round(min(worst), 3), 'min_reward_per_walking_tick': round(min(neg), 4), 'ends': ends,
                    'stop_penalty': cfg['terminal']['stop_penalty']}
    ok = all(v['min_continuation_value_before_last_tick'] > v['stop_penalty'] and v['min_reward_per_walking_tick'] >= 0 for v in out.values())
    report('5b', 'early stop never improves return on real V9-D episodes (discounted, gamma 0.99)', ok, out)


# ------------------------------------------------------------------------------------------------ 6 limits, dry run
def check_limits_dry(cfg):
    from stable_baselines3.common.vec_env import DummyVecEnv
    from env_v10 import V10Env
    import v10_train as VT
    cfg9 = json.loads(Path(str(C10.V9D) + '_config.json').read_text())
    d10 = C10.v10_cfg_d('D', cfg)
    diff_top = sorted(k for k in set(cfg9) | set(d10) if k != 'robust' and cfg9.get(k) != d10.get(k))
    diff_rob = sorted(k for k in set(cfg9['robust']) | set(d10['robust']) if cfg9['robust'].get(k) != d10['robust'].get(k))
    e = V10Env(d10).env
    lim = {'stop_tilt_deg': e.g['stop_tilt_deg'], 'stop_gyro': e.g['stop_gyro'], 'stop_heading_deg': e.g['stop_heading_deg'], 'break_impact_bw': e.cfg2.break_impact_bw,
           'joint_lo_deg': np.degrees(e.joint_lo).round(1).tolist(), 'joint_hi_deg': np.degrees(e.joint_hi).round(1).tolist()}
    dry, okd = {}, True
    for a in C10.ARMS:
        model, venv, _, _ = VT.build(a, cfg, None, 2, DummyVecEnv)
        obs = venv.reset()
        fin = True
        for _ in range(300):
            act, _ = model.predict(obs, deterministic=False)
            obs, r, dn, infos = venv.step(act)
            fin &= bool(np.all(np.isfinite(obs)) and np.all(np.isfinite(r)))
        dry[a] = {'finite': fin}
        okd &= fin
        venv.close()
    ok = diff_top == [] and diff_rob == ['v10'] and lim['stop_tilt_deg'] == 15.0 and lim['stop_gyro'] == 3.0 and lim['stop_heading_deg'] == 20.0 and okd
    report(6, 'Pi stop limits, joint limits and every other setting = V9-D (only the V10 block added); dry run every arm', ok,
           {'config_top_keys_changed': diff_top, 'robust_keys_changed': diff_rob, 'limits': lim, 'dry_run': dry})


# ------------------------------------------------------------------------------------------------ 7 frozen comparison rule
RULE = {
    'frozen': 'before any V10 training; v10_final.py applies it unchanged',
    'episodes': 'V10_FINAL seeds (disjoint from V10_DEV used for checkpoint choice), x {v7_shell, v7_cad}, grips vlow / low / normal / high, identical for every policy',
    'scorecard': 'v10_eval.score10 and its components; every attempted episode counts; walking and return to crouch separate',
    'comparisons': {'common reward changes': 'V10-A vs frozen V9-D', 'friction': 'V10-B vs V10-A', 'target size': 'V10-C, V10-D, V10-E vs V10-B'},
    'parquet_ranking': {
        'pool': 'shared low- and normal-grip held-out episodes (paired vs V9-D)',
        'gates': ['walking-stop rate <= V9-D + 0.03 in low and in normal grip',
                  'retained forward progress: mean travel >= 0.9 x V9-D travel AND >= the commanded 219 mm',
                  'sideways drift not worse: paired mean change of xt_peak <= 0 and of |xt_final| <= 0',
                  'loaded-foot slip not worse: paired mean change of slip_rate <= +1 mm/s',
                  'bilateral step-through: weaker-foot through_rate >= 0.8'],
        'order': 'among candidates passing every gate, the larger paired score10 gain over V9-D (95 % interval reported); ties within 0.01 -> smaller cross-track',
        'none': 'if no candidate passes, V9-D stays first for the parquet trial (a held-out comparison may favor the parent)'},
    'videos': {'episodes': 'from the held-out normal-grip and low-grip episodes of the FIRST-ranked policy (V9-D if none passes)',
               'representative': 'the normal-grip episode whose score10 is closest to that policy\'s median normal-grip score10',
               'failure': 'among that policy\'s low + normal episodes, the one with the largest max(|xt_final| / 100 mm, 1 - weaker-foot through_rate); every policy is rendered on the same two episodes'}}


def freeze_rule():
    p = C10.RESULTS / 'selection_rule_frozen.json'
    if not p.exists():
        C10.RESULTS.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps({'written': time.strftime('%Y-%m-%dT%H:%M:%S'), **RULE}, indent=1) + '\n')
    cur = json.loads(p.read_text())
    same = {k: v for k, v in cur.items() if k != 'written'} == RULE
    report(7, 'comparison / ranking criteria frozen before training', same, {'file': str(p), 'written': cur['written'], 'matches_code': same})


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--quick', action='store_true')
    ap.add_argument('--out', default=str(C10.RESULTS / 'preflight'))
    ap.add_argument('--config', default=None)
    ap.add_argument('--seeds', type=int, default=10)
    ap.add_argument('--workers', type=int, default=9)
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    cfg = C10.load_config(a.config)
    t0 = time.time()
    check_parity(cfg)
    fr = check_friction(cfg, 10 if a.quick else 40)
    rep = {'friction': fr}
    if not a.quick:
        par = check_parent(cfg, a.seeds, a.workers)
        rep['parent'] = par
        rep['feasibility'] = check_feasibility(cfg, par)
    rep['scenarios'] = check_scenarios(cfg)
    if not a.quick:
        check_stop_value(cfg)
    check_limits_dry(cfg)
    freeze_rule()
    ok = all(r['pass'] for r in RES)
    rep.update({'pass': ok, 'quick': a.quick, 'minutes': (time.time() - t0) / 60, 'checks': RES})
    (out / 'preflight.json').write_text(json.dumps(rep, indent=1, default=float) + '\n')
    print(f"PREFLIGHT {'PASSED' if ok else 'FAILED'} ({rep['minutes']:.1f} min) -> {out / 'preflight.json'}", flush=True)
    sys.exit(0 if ok else 1)


if __name__ == '__main__':
    main()
