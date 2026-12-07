#!/usr/bin/env python3
"""V9 preflight (SIMULATION ONLY, no training).  .venv/bin/python experiments/walk_v9/v9/v9_preflight.py [--quick] [--out DIR]

 1 step-zero parity: every branch's initial model == the Pi's V8-C 8.5M checkpoint (sha256, every parameter, deterministic actions),
   and V9Env reproduces V8Env (V8-C's own env) tick for tick on the same episode (observations, joint states).
 2 the exact reward formula, shares and branch differences (A vs B = exactly the three targets; C / D / E as specified); equal
   maximum reward (T per episode) in every branch.
 3 scenarios through the real scorer: clean forward walk, marching in place, sliding forward on planted feet, lunging into a stop:
   totals, term breakdowns, discounted returns; ending early never pays (every continuation value >= 0 > the stop penalty), also
   checked tick by tick on real V8-C simulator episodes.
 4 swing path: a direct and a figure-eight swing with the same clearance, landing point and torso progress; ordinary pelvis sway
   (amplitude measured on V8-C) with a straight foot path must not look like a loop.
 5 frozen V8-C on V9_DEV seeds at the Pi profile (3 grips): share of swings meeting each old / doubled threshold and all three,
   overall and for the first two steps; cadence, travel; inherited reward audit (what every inherited term contributes) vs V9 terms.
 6 the Pi stop limits and hardware limits are V8-C's (unchanged); dry-run of every branch (finite rewards, bands balanced).
--quick (used by run_v9.sh at launch): checks 1, 2, 6 and the scenario checks 3 / 4 (no V8-C replay).
"""
import argparse
import copy
import json
import math
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common9 as C9  # noqa: E402
from reward9 import R9, swing_path  # noqa: E402

RES = []


def report(n, name, ok, detail):
    RES.append({'check': n, 'name': name, 'pass': bool(ok), 'detail': detail})
    print(f"[{'PASS' if ok else 'FAIL'}] {n} {name}: {json.dumps(detail, default=float)[:600]}", flush=True)


# ------------------------------------------------------------------------------------------------ 1 parity
def check_parity(cfg):
    import torch as th
    from stable_baselines3 import PPO
    from stable_baselines3.common.vec_env import DummyVecEnv
    import env_v8 as E8
    from env_v9 import V9Env
    import v9_train as VT
    ref = PPO.load(str(C9.V8C) + '.zip', device='cpu')
    sha_ok = C9.sha(str(C9.V8C) + '.zip') == C9.V8C_SHA256
    det = {'v8c_sha256_matches_pi_log': sha_ok}
    params_ok = True
    for b in C9.BRANCHES:
        model, venv, _, _ = VT.build(b, cfg, None, 2, DummyVecEnv)
        sd, rd = model.policy.state_dict(), ref.policy.state_dict()
        same = all(th.equal(sd[k], rd[k]) for k in rd) and set(sd) == set(rd)
        det[f'{b}_params_identical'] = same
        det[f'{b}_num_timesteps'] = int(model.num_timesteps)
        params_ok &= same and model.num_timesteps == 0
        venv.close()
    # V9Env vs V8Env (V8-C's own config) on the same episode, V8-C acting deterministically
    cfg8 = json.loads(Path(str(C9.V8C) + '_config.json').read_text())
    env8, env9 = E8.V8Env(cfg8), V9Env(C9.v9_cfg_d('B', cfg))
    for env in (env8, env9):
        C9.push_state(env)
        env.set_eval('v7_shell', C9.EVAL_KG, 'pi', 0.55)
    o8, _ = env8.reset(seed=C9.SEEDS['V9_CHECK'])
    o9, _ = env9.reset(seed=C9.SEEDS['V9_CHECK'])
    dobs, dq, da, n = float(np.abs(o8 - o9).max()), 0.0, 0.0, 0
    for _ in range(249):
        a8 = ref.predict(o8[None], deterministic=True)[0][0]
        a9 = model.predict(o9[None], deterministic=True)[0][0]
        da = max(da, float(np.abs(a8 - a9).max()))
        o8, _, t8, _, _ = env8.step(a8)
        o9, _, t9, _, _ = env9.step(a9)
        dobs = max(dobs, float(np.abs(o8 - o9).max()))
        dq = max(dq, float(np.abs(env8.env.data.qpos - env9.env.data.qpos).max()))
        n += 1
        if t8 or t9:
            break
    det.update({'ticks_compared': n, 'max_obs_diff': dobs, 'max_qpos_diff': dq, 'max_action_diff': da, 'obs_dim': int(o9.shape[0])})
    report(1, 'step-zero parity with the Pi V8-C 8.5M (weights, actions, V8Env vs V9Env episode)', sha_ok and params_ok and dobs == 0 and dq == 0 and da == 0, det)


# ------------------------------------------------------------------------------------------------ 2 formula / branches
FORMULA = """r(tick) = [ s_prog * q_prog + s_grip * q_grip + s_str * q_str ] * exp(-hardware)          (tick part, <= s_prog + s_grip + s_str)
        + s_steps * T / N_exp * credit(touchdown)        once per touchdown, summed credit capped at N_exp
        + s_start * T * startup credit                   one-time: w_transfer + w_second + w_pitch <= 1
        + stop_penalty                                   walking stop (fall / tilt 15 deg / rotation 3 rad/s / heading 20 deg / 3 BW): episode ends
        + ret_ok | ret_fail                              return to crouch after a COMPLETED walk only (separate, small)
T = 500 walking ticks (10 s), N_exp = 2 / 0.5135 s * 10 s = 38.9 touchdowns; max walking reward per episode = T = 500 in every branch.
q_prog = clip(torso advance along the start heading over the last gait cycle / commanded advance over that cycle, 0, 1)
q_grip = 1 - min(1, sum_loaded feet min(1, (contact speed / 40 mm/s)^2) [not within 40 ms of touchdown] + 0.5 * scraping toes)
q_str  = 1 - min(1, c(sustained yaw rate; 1, 4 deg/s) + c(heading; 3, 12 deg) + c(lateral; 10 mm + 5 % of travel, 30 mm)),  c(v; free, scale) = min(1, (max(0, |v| - free) / scale)^2)
credit = g_fwd * (0.4 g_clear + 0.3 g_air + 0.3 g_load) * g_prog * g_slip * g_path   (0 if the same foot touched down last)
   g_clear = min(1, peak clearance / clear_target)   g_air = min(1, unloaded time / air_target)   g_load = min(1, max load within 0.2 s / 0.5 BW)
   g_fwd = clip(foot travel lift-off -> touchdown along the start heading / (fwd_target * max(0.4, v_cmd / 0.025)), 0, 1)   (ramp-up partial credit)
   g_prog = clip(torso advance since the previous touchdown / (0.5 * commanded advance), 0, 1)
   g_slip = 1 - clip((opposite planted-foot slip during the swing - 2 mm) / 6 mm, 0, 1)
   g_path = 1 (A, B, D) | 1 - min(1, max(0, lateral excursion - 6 mm) / 10 mm + 0.5 * fore-aft reversals (> 2 mm))   (C, E; hip-relative, heading frame)
startup = 0.4 * g_load * g_fwd (first touchdown) + 0.4 * credit(next, opposite-foot touchdown) + 0.2 * g_fwd * g_prog * (1 - clip((max |pitch change| in that swing - 3) / 5, 0, 1));
   an event earns 0 after 4 s or if the torso has moved > 20 mm ahead of the mean of both feet (lunge with both feet behind)
hardware = sum of the parent's exponents (impact, servo_overload, servo_load, joint_limits, leg_collision, backdrive) + V04 hard-landing cost + 0.02 mean((e - e_prev)^2)"""


def check_formula(cfg):
    rows = {}
    ok = True
    for b in C9.BRANCHES:
        c = C9.branch_config(b, cfg)
        rows[b] = {'shares': {k: round(v, 4) for k, v in c['shares'].items()}, 'targets': [c['steps']['clear_target_m'], c['steps']['air_target_s'], c['steps']['fwd_target_m']],
                   'path_on': c['steps']['path']['on'], 'diff_vs_A': C9.branch_diff(b, cfg)}
    keysB = sorted(k for k, _, _ in rows['B']['diff_vs_A'])
    ok &= keysB == ['steps.air_target_s', 'steps.clear_target_m', 'steps.fwd_target_m']
    ok &= rows['B']['targets'] == [0.006, 0.08, 0.016] and rows['A']['targets'] == [0.003, 0.04, 0.008]
    diffCB = [k for k in C9.flat(C9.branch_config('C', cfg)) if C9.flat(C9.branch_config('C', cfg))[k] != C9.flat(C9.branch_config('B', cfg)).get(k) and k != 'branch']
    diffDB = [k for k in C9.flat(C9.branch_config('D', cfg)) if C9.flat(C9.branch_config('D', cfg))[k] != C9.flat(C9.branch_config('B', cfg)).get(k) and k != 'branch']
    E, Cc, D = C9.flat(C9.branch_config('E', cfg)), C9.flat(C9.branch_config('C', cfg)), C9.flat(C9.branch_config('D', cfg))
    e_ok = E['steps.path.on'] == Cc['steps.path.on'] and all(E[f'shares.{k}'] == D[f'shares.{k}'] for k in cfg['shares'])
    ok &= diffCB == ['steps.path.on'] and sorted(diffDB) == sorted(f'shares.{k}' for k in cfg['shares']) and e_ok
    ok &= all(abs(sum(r['shares'].values()) - 1) < 1e-9 for r in rows.values())
    report(2, 'reward formula and branch differences (A vs B exactly the 3 targets; C = B + path; D = B + startup share; E = C + D)', ok,
           {'C_vs_B': diffCB, 'D_vs_B': diffDB, 'E_is_C_plus_D': e_ok, **{b: {'shares': r['shares'], 'targets': r['targets'], 'path': r['path_on']} for b, r in rows.items()}})
    return rows


# ------------------------------------------------------------------------------------------------ 3 / 4 synthetic scenarios
def profile(T=500, dt=0.02, v=0.025, acc=0.010):
    t = np.arange(1, T + 1) * dt
    vc = np.minimum(v, acc * t)
    xc = np.cumsum(vc) * dt
    return t, vc, xc


def synth(kind, c9, path='direct', sway=0.0, stop_t=None, pace=1.0, step_scale=1.0):
    """kinematic states for R9 (feet 0 / 1 alternate; swing = 46 % of a step; start heading +x)."""
    dt, period = 0.02, C9.REF_PERIOD
    t, vc, xc = profile()
    Ts = period / 2
    sw = 0.46 * Ts
    feet = np.array([[0.0, -0.04], [0.0, 0.04]])
    states, x_t = [], 0.0
    lift = {0: None, 1: None}
    for i, ti in enumerate(t):
        st_t = (ti - 0.3)                                    # stepping starts 0.3 s in
        x_prev = x_t
        if kind == 'walk':
            x_t = pace * xc[i]
        elif kind == 'march':
            x_t = 0.002 * math.sin(2 * math.pi * ti / period)
        elif kind == 'slide':
            x_t = xc[i]
        elif kind == 'lunge':
            x_t = min(0.06, 0.05 * max(0.0, ti - 0.2) ** 2)
        loads, z, vel = np.array([0.5, 0.5]), np.zeros(2), np.zeros((2, 2))
        if kind == 'slide':
            feet[:, 0] = x_t
            vel[:, 0] = (x_t - x_prev) / dt
        elif kind in ('walk', 'march') and st_t > 0:
            for ff in (0, 1):                                # a finished swing ends exactly on its landing point
                if lift[ff] is not None:
                    feet[ff] = [lift[ff][2], lift[ff][1][1]]
            j_all = int(round(st_t / dt))                    # tick-aligned steps: 13 ticks per step (0.26 s ~ the reference), 6 in swing
            k, j = j_all // 13, j_all % 13
            ph = j / 6.0
            f = k % 2
            if ph < 1.0:
                if lift[f] is None or lift[f][0] != k:
                    # landing target: half a step ahead of where the torso will be at touchdown (walk), or where it is (march)
                    land = (pace * np.interp(ti + 0.12 * (1 - ph), t, xc) + step_scale * 0.5 * (2 * np.interp(ti + Ts, t, vc) * Ts)) if kind == 'walk' else feet[f, 0]
                    lift[f] = (k, feet[f].copy(), land)
                _, p0, land = lift[f]
                s = 0.5 - 0.5 * math.cos(math.pi * ph)
                fx = p0[0] + (land - p0[0]) * s
                fy = p0[1]
                if path == 'fig8':                           # out sideways 12 mm and back, with a fore-aft back-and-forth of 5 mm
                    fy += (1 if f else -1) * 0.012 * math.sin(math.pi * ph)
                    fx += 0.005 * math.sin(2 * math.pi * ph)
                feet[f] = [fx, fy]
                z[f] = 0.008 * math.sin(math.pi * ph)
                loads[f], loads[1 - f] = 0.0, 1.0
        hip_y = sway * math.sin(2 * math.pi * (ti - 0.3) / period - math.pi / 2) if sway else 0.0
        torso = np.array([x_t, 0.0])
        states.append({'t': ti, 'x_cmd': xc[i], 'v_cmd': vc[i], 'torso_xy': torso, 'yaw': 0.0, 'head_deg': 0.0, 'pitch': 0.0 if kind != 'lunge' else 40 * x_t,
                       'feet_xy': feet.copy() + (np.array([[0.0, hip_y], [0.0, hip_y]]) * 0.0), 'sole_z': z, 'sole_v': vel, 'loads': loads,
                       'hips_xy': torso + np.array([0.0, hip_y])})
        if stop_t is not None and ti >= stop_t:
            break
    return states


def score_states(states, c9, gamma=0.99, stopped=False):
    r9 = R9(c9)
    s0 = dict(states[0])
    s0['t'] = 0.0
    r9.reset(s0)
    rew = []
    parts = {k: 0.0 for k in ('progress', 'grip', 'straight', 'steps', 'startup')}
    for st in states:
        p = r9.tick(st)
        rew.append(p['tick'] + p['event'])
        for k in parts:
            parts[k] += p[k]
    fin = r9.finish()
    rew[-1] += fin
    term = c9['terminal']['stop_penalty'] if stopped else c9['terminal']['ret_ok']
    rew[-1] += term
    disc = 0.0
    cont = []
    for r in reversed(rew):
        disc = r + gamma * disc
        cont.append(disc)
    cont = cont[::-1]
    return {'total': float(sum(rew)), 'walk_part': float(sum(rew) - term), 'terminal': term, 'parts': {k: round(v, 2) for k, v in parts.items()},
            'discounted_return': float(cont[0]), 'min_continuation_value': float(min(c - (term if stopped else 0) for c in cont)),
            'touchdowns': len(r9.tds), 'credit': round(r9.cum_credit, 2), 'tds': r9.tds}


def check_scenarios(cfg):
    out, ok = {}, True
    for b in ('A', 'B', 'C', 'D'):
        c9 = C9.branch_config(b, cfg)
        sc = {'clean walk (at the 0.025 pace)': score_states(synth('walk', c9), c9),
              'clean walk, 2x step length / 2x pace': score_states(synth('walk', c9, pace=2.0, step_scale=2.0), c9),
              'marching in place': score_states(synth('march', c9), c9),
              'sliding forward on planted feet': score_states(synth('slide', c9), c9),
              'lunge into a stop at 1.2 s': score_states(synth('lunge', c9, stop_t=1.2), c9, stopped=True)}
        out[b] = {k: {kk: vv for kk, vv in v.items() if kk != 'tds'} for k, v in sc.items()}
        walk = sc['clean walk (at the 0.025 pace)']['total']
        ok &= all(walk > v['total'] for k, v in sc.items() if k in ('marching in place', 'sliding forward on planted feet', 'lunge into a stop at 1.2 s'))
        ok &= sc['lunge into a stop at 1.2 s']['total'] < 0
    # ending early never pays: stopping at any tick of the clean walk vs continuing (discounted)
    c9 = C9.branch_config('B', cfg)
    st = synth('walk', c9)
    full = score_states(st, c9)
    stop_pen = c9['terminal']['stop_penalty']
    worst = None
    for k in (25, 100, 250, 400, 490):
        early = score_states(st[:k], c9, stopped=True)
        worst = early['total'] if worst is None else max(worst, early['total'])
    ok &= full['min_continuation_value'] >= 0 and worst < full['total']
    report(3, 'scenario scores (clean walk > marching / sliding / lunge-stop; a stop never pays)', ok,
           {b: {k: round(v['total'], 1) for k, v in out[b].items()} for b in out} | {'B_min_continuation_value_clean_walk': full['min_continuation_value'],
                                                                                       'stop_penalty': stop_pen, 'best_total_when_stopping_early_B': worst})
    return out


def check_path(cfg, sway_mm):
    c9 = C9.branch_config('C', cfg)
    direct = score_states(synth('walk', c9, path='direct'), c9)
    fig8 = score_states(synth('walk', c9, path='fig8'), c9)
    sway = score_states(synth('walk', c9, path='direct', sway=sway_mm / 1000), c9)
    cB = C9.branch_config('B', cfg)
    fig8B = score_states(synth('walk', cB, path='fig8'), cB)

    def stats(r):
        tds = [t for t in r['tds'] if t['t_td'] > 2.0]
        return {'lat_dev_mm_med': round(1000 * float(np.median([t['lat_dev'] for t in tds])), 2), 'reversals_mean': round(float(np.mean([t['rev'] for t in tds])), 2),
                'g_path_mean': round(float(np.mean([t['g']['path'] for t in tds])), 3), 'credit_mean': round(float(np.mean([t['credit'] for t in tds])), 3),
                'landing_fwd_mm_med': round(1000 * float(np.median([t['fwd'] for t in tds])), 2), 'clear_mm_med': round(1000 * float(np.median([t['peak'] for t in tds])), 2),
                'total': round(r['total'], 1)}
    # raw (unfiltered) hips: the same sway WOULD look like a loop
    rel = []
    for k in range(40):
        tt = k / 39 * 0.12
        rel.append([0.016 * k / 39 - 0.0, 0.0 - (sway_mm / 1000) * math.cos(2 * math.pi * (tt - 0.06) / C9.REF_PERIOD)])
    raw_lat, raw_rev = swing_path(np.array(rel), 0.0, 0.002)
    d = {'direct': stats(direct), 'figure_eight': stats(fig8), f'direct + pelvis sway {sway_mm:.1f} mm (filtered hips)': stats(sway),
         'figure_eight scored by B (no path term)': stats(fig8B), 'sway relative to UNFILTERED hips, one swing: lateral mm': round(1000 * raw_lat, 2)}
    ok = (d['figure_eight']['g_path_mean'] < 0.5 and d['direct']['g_path_mean'] == 1.0
          and d[f'direct + pelvis sway {sway_mm:.1f} mm (filtered hips)']['g_path_mean'] >= 0.99
          and abs(d['direct']['landing_fwd_mm_med'] - d['figure_eight']['landing_fwd_mm_med']) < 0.5
          and abs(d['direct']['clear_mm_med'] - d['figure_eight']['clear_mm_med']) < 0.1)
    report(4, 'swing path: figure eight penalized, direct swing and ordinary pelvis sway not', ok, d)
    return d


# ------------------------------------------------------------------------------------------------ 5 V8-C replay
def check_v8c(cfg, n_seeds, workers):
    import v9_eval as VE
    pool = VE.pool(workers)
    rows = []
    for g in VE.GRIPS:
        rows += VE.evaluate(['V8C'], g, VE.seeds('V9_DEV', n_seeds), pool, keep_tds=True)
    pool.close()
    pool.join()

    def frac(tds):
        if not tds:
            return {}
        out = {}
        for nm, key, lo, hi in (('clearance', 'peak', 0.003, 0.006), ('unloaded', 'air', 0.040, 0.080), ('fwd_travel', 'fwd', 0.008, 0.016)):
            out[f'{nm} >= old'] = float(np.mean([t[key] >= lo - 1e-9 for t in tds]))
            out[f'{nm} >= doubled'] = float(np.mean([t[key] >= hi - 1e-9 for t in tds]))
        out['all three >= old'] = float(np.mean([t['peak'] >= .003 and t['air'] >= .04 - 1e-9 and t['fwd'] >= .008 for t in tds]))
        out['all three >= doubled'] = float(np.mean([t['peak'] >= .006 and t['air'] >= .08 - 1e-9 and t['fwd'] >= .016 for t in tds]))
        out['n_swings'] = len(tds)
        out['median clearance mm / unloaded ms / fwd mm'] = [round(1000 * float(np.median([t[k] for t in tds])), 1) for k in ('peak', 'air', 'fwd')]
        return {k: (round(v, 3) if isinstance(v, float) else v) for k, v in out.items()}
    alltds = [t for r in rows for t in r['tds']]
    first2 = [t for r in rows for t in r['tds'][:2]]
    ramp = [t for r in rows for t in r['tds'] if t['t_td'] <= 2.5]
    by_grip = {g: frac([t for r in rows if r['grip'] == g for t in r['tds']]) for g in VE.GRIPS}
    per = {k: float(np.mean([r[k] for r in rows])) for k in ('travel_m', 'stopped', 'clean_A', 'clean_B', 'slide_rate', 'loop_frac', 'rev_per_swing', 'lat_dev_med_mm',
                                                          'first_two', 'head_max_deg', 'ret_success', 'swings', 'walk_score9', 'r_total', 'hw_factor_mean')}
    audit = {}
    for k in sorted({k for r in rows for k in r if k.startswith(('inh_', 'r9_', 'r_'))}):
        vals = [r[k] for r in rows if k in r and isinstance(r[k], (int, float))]
        audit[k] = round(float(np.mean(vals)), 2) if vals else None
    d = {'episodes': len(rows), 'swing thresholds, all swings': frac(alltds), 'first two touchdowns (startup)': frac(first2), 'touchdowns before 2.5 s (ramp)': frac(ramp),
         'by grip': by_grip, 'per-episode means': {k: round(v, 3) for k, v in per.items()},
         'cadence touchdowns/s': round(float(np.mean([r['swings'] / (r['n_ticks9'] * 0.02) for r in rows])), 2), 'stops': VE.summarize(rows, 'V8C')['stop_reasons']}
    report(5, 'frozen V8-C replay at the Pi profile (threshold shares, startup, audit)', True, {k: d[k] for k in ('episodes', 'swing thresholds, all swings', 'first two touchdowns (startup)')})
    return d, audit, rows


def check_stop_value(cfg, n_eps=4):
    """ending early never pays on REAL V8-C episodes: per tick discounted continuation value (actual V9 rewards) vs the stop penalty."""
    from stable_baselines3 import PPO
    from env_v9 import V9Env
    pol = PPO.load(str(C9.V8C) + '.zip', device='cpu')
    out = {}
    for b in ('A', 'E'):
        env = V9Env(C9.v9_cfg_d(b, cfg))
        C9.push_state(env)
        worst, sway, neg, ends = [], [], [], []
        for k in range(n_eps):
            env.set_eval('v7_shell', C9.EVAL_KG, 'pi', [0.45, 0.6, 0.9, 1.1][k % 4], trace=True)
            obs, _ = env.reset(seed=C9.SEEDS['V9_CHECK'] + 100 + k)
            rew = []
            while True:
                obs, r, t, tr, info = env.step(pol.predict(obs[None], deterministic=True)[0][0])
                rew.append(r)
                if t or tr:
                    break
            hy = np.array([(np.asarray(x['hips_xy']) - np.asarray(env.trace9[0]['torso_xy'])) @ env.r9.lat for x in env.trace9])
            W = int(round(C9.REF_PERIOD / 0.02))
            if len(hy) > 3 * W:
                hp = hy[W:] - np.convolve(hy, np.ones(W) / W, 'valid')[:len(hy) - W]
                sway.append(0.5 * float(np.percentile(hp, 95) - np.percentile(hp, 5)))
            disc, cont = 0.0, []
            for r in reversed(rew):
                disc = r + 0.99 * disc
                cont.append(disc)
            cont = cont[::-1]
            worst.append(float(min(cont[:-1])))                # value of continuing from every tick BEFORE the last one
            neg.append(float(min(rew[:-1])))
            ends.append(info['v9']['stop'] or 'completed')
        out[b] = {'min_continuation_value_before_last_tick': round(min(worst), 3), 'min_reward_per_walking_tick': round(min(neg), 4), 'episode_ends': ends,
                  'stop_penalty': cfg['terminal']['stop_penalty'],
                  'pelvis_sway_amplitude_mm': round(1000 * float(np.mean(sway)), 2) if sway else None}
    ok = all(v['min_continuation_value_before_last_tick'] > v['stop_penalty'] and v['min_reward_per_walking_tick'] >= 0 for v in out.values())
    report('3b', 'ending early never pays on real V8-C episodes (discounted, gamma 0.99)', ok, out)
    return out['A']['pelvis_sway_amplitude_mm']


# ------------------------------------------------------------------------------------------------ 6 limits / dry run
def check_limits_dry(cfg):
    from stable_baselines3.common.vec_env import DummyVecEnv
    import v9_train as VT
    cfg8 = json.loads(Path(str(C9.V8C) + '_config.json').read_text())
    d9 = C9.v9_cfg_d('A', cfg)
    diff_top = sorted(k for k in set(cfg8) | set(d9) if k != 'robust' and cfg8.get(k) != d9.get(k))
    diff_rob = sorted(k for k in set(cfg8['robust']) | set(d9['robust']) if cfg8['robust'].get(k) != d9['robust'].get(k))
    diff_v8 = sorted(k for k in set(cfg8['robust']['v8']) | set(d9['robust']['v8']) if cfg8['robust']['v8'].get(k) != d9['robust']['v8'].get(k))
    from env_v9 import V9Env
    env = V9Env(d9)
    e = env.env
    lim = {'stop_tilt_deg': e.g['stop_tilt_deg'], 'stop_gyro': e.g['stop_gyro'], 'stop_heading_deg': e.g['stop_heading_deg'], 'break_impact_bw': e.cfg2.break_impact_bw,
           'friction_same_bands_as_v8c': d9['robust']['v8']['friction'] == cfg8['robust']['v8']['friction']}
    dry = {}
    okd = True
    for b in C9.BRANCHES:
        model, venv, _, _ = VT.build(b, cfg, None, 2, DummyVecEnv)
        obs = venv.reset()
        fin, eps = True, 0
        for _ in range(300):
            act, _ = model.predict(obs, deterministic=False)
            obs, r, dn, infos = venv.step(act)
            fin &= bool(np.all(np.isfinite(obs)) and np.all(np.isfinite(r)))
            eps += int(sum(1 for i in infos if 'v9' in i))
        dry[b] = {'finite': fin, 'episodes_done': eps}
        okd &= fin
        venv.close()
    w = V9Env(d9)
    bands = []
    for k in range(30):
        _, inf = w.reset(seed=500 + k)
        bands.append(inf['v8_start']['band'])
    bc = {x: bands.count(x) for x in sorted(set(bands))}
    ok = (diff_top == [] and diff_rob == ['v8', 'v9'] and set(diff_v8) <= {'episodes'} and lim['stop_tilt_deg'] == 15.0 and lim['stop_gyro'] == 3.0
          and lim['stop_heading_deg'] == 20.0 and lim['friction_same_bands_as_v8c'] and okd and max(bc.values()) - min(bc.values()) <= 1)
    report(6, 'Pi stop limits / hardware limits = V8-C; only the episode profile and the V9 block differ; dry run every branch', ok,
           {'config_top_keys_changed': diff_top, 'robust_keys_changed': diff_rob, 'robust.v8 keys changed': diff_v8, 'limits': lim, 'dry_run': dry, 'training_bands_30_resets': bc})


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--quick', action='store_true')
    ap.add_argument('--out', default=str(C9.RESULTS / 'preflight'))
    ap.add_argument('--config', default=None)
    ap.add_argument('--seeds', type=int, default=12)
    ap.add_argument('--workers', type=int, default=9)
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    cfg = C9.load_config(a.config)
    t0 = time.time()
    print(FORMULA, flush=True)
    check_parity(cfg)
    rows = check_formula(cfg)
    sc = check_scenarios(cfg)
    sway_mm = 8.0
    extra = {}
    if not a.quick:
        v8c, audit, vrows = check_v8c(cfg, a.seeds, a.workers)
        extra.update({'v8c_replay': v8c, 'audit_mean_per_episode': audit})
        meas = check_stop_value(cfg)
        if meas:
            sway_mm = max(sway_mm, meas)
    path = check_path(cfg, sway_mm)
    check_limits_dry(cfg)
    ok = all(r['pass'] for r in RES)
    rep = {'pass': ok, 'quick': a.quick, 'minutes': (time.time() - t0) / 60, 'checks': RES, 'formula': FORMULA, 'branches': rows,
           'scenarios': sc, 'path': path, **extra}
    (out / 'preflight.json').write_text(json.dumps(rep, indent=1, default=float) + '\n')
    print(f"PREFLIGHT {'PASSED' if ok else 'FAILED'} ({rep['minutes']:.1f} min) -> {out / 'preflight.json'}", flush=True)
    sys.exit(0 if ok else 1)


if __name__ == '__main__':
    main()
