#!/usr/bin/env python3
"""V05 preflight - NO TRAINING (no PPO update anywhere). Writes only to --out.

    .venv/bin/python v05_safe_acceleration/v05_preflight.py --out /tmp/v05_preflight

 1 parent = V04-A 500K: zip / VecNormalize / curriculum / config present, sha256 == the V04 registry entry, the V04 locked
   review selected exactly this checkpoint and found it V05-eligible; 137-input observation (actor 106), 8-D action
 2 no training process running; disk; new run directories; V05 locked final set unused; protected directories refused
   (incl. both V04 runs); V05 seed sets disjoint from each other and from every V04 set (V04_FINAL never reused)
 3 environment: class chain; reference == Goal V2's SteppingReference (12.8 mm) at every phase and at 0.05 / 0.065 / 0.08;
   unchanged safety (15 deg tilt, 3 BW / 5 ms, impact penalty, ankle floor -19.8, joint limits, stall torque, dead <= 70 ms)
   and unchanged V04 objective parameters
 4 at speed cap 0.05 and pace 0 the V05 env IS the V04 env: bit-identical physics and reward vs V04Env(V04-A config)
 5 speed mechanics: v_ep in [0.05, cap], ~30 % at 0.05, 5 s ramps, progress normaliser = v_ep; the evaluator's target hook
   gives the ideal 1 m profile (1 / v + 5 s)
 6 randomization kept (V03 actuator corner ~30 %, stiffness >= 1.15 x, kicks, CoM, mass, 15 % startup episodes)
 7 reward budget / anti-exploit at the full cap with pace on: V04-A walking beats standing still; pace bounded; V04 costs small
 8 checkpoint + VecNormalize + curriculum + config round trip through the evaluator's loader
 9 evaluator end to end (V05_DEV, 1 seed/cell) at 0.05 and 0.08: reloaded checkpoint == V04-A on identical episodes
10 guard (A / B, WARN freeze, refusing to walk, 2-consecutive stop) and promotion-gate rules on synthetic numbers;
   speed-cap schedule (A linear, B frozen while unhealthy)
11 v05_post.py --selftest on mock runs (development seeds only; no lock / registry / pointer)
12 step time
"""
import argparse
import json
import math
import shutil
import subprocess
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import v05_train as T  # noqa: E402  (sets sys.path)

RES = {}


def check(name, ok, detail=''):
    RES[name] = {'ok': bool(ok), 'detail': detail}
    print(f"{'PASS' if ok else 'FAIL'}  {name}  {detail}", flush=True)


def rollout(env, policy, vn, seeds, stand=False, max_steps=None):
    R, C, TASK, PACE, steps = [], [], [], [], 0
    for s in seeds:
        o, _ = env.reset(seed=s)
        if stand:
            env.ref_amp = 0.0
        n = 0
        while True:
            a = np.zeros(8) if stand else policy.predict(vn.normalize_obs(o[None]), deterministic=True)[0][0]
            o, r, te, tr, info = env.step(a)
            R.append(r); C.append(info.get('v04/cost', 0.0)); PACE.append(info.get('rew/ss_pace', 0.0)); n += 1
            TASK.append(sum(info.get(f'rew/{k}', 0.0) for k in ('step_event', 'tracking', 'progress', 'success', 'clearance', 'contact_match', 'step_advance')))
            if te or tr or (max_steps and n >= max_steps):
                break
        steps += n
    return np.array(R), np.array(C), np.array(TASK), np.array(PACE), steps


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', required=True)
    ap.add_argument('--workers', type=int, default=8)
    a = ap.parse_args()
    out = Path(a.out)
    if out.exists() and any(out.iterdir()):
        raise SystemExit(f'{out} exists and is not empty')
    out.mkdir(parents=True, exist_ok=True)
    import multiprocessing as mp
    import pickle
    from stable_baselines3 import PPO
    from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize
    import v05_eval as V
    import v04_eval as W
    import v03_eval as VE
    from v05_env import V05Env
    from v04_env import V04Env
    from v05_post import sha256
    from blue_bot_rl.v2.env_goal import GoalController

    # 1 parent
    mz, vz, cz, fz = T.source_files()
    m = PPO.load(str(mz), device='cpu')
    vn = pickle.load(open(vz, 'rb'))
    reg = json.loads((T.ROOT / 'model_registry' / 'V04_impact_robust.json').read_text())
    rA = reg.get('results', {}).get('V04-A_v2', {})
    h = sha256(mz)
    check('1 parent V04-A 500K: files, sha256 == V04 registry, obs 137 / actor 106 / action 8, VecNormalize 137',
          all(f.exists() for f in (mz, vz, cz, fz)) and h == rA.get('sha256') and Path(rA.get('checkpoint', '')).resolve() == mz.resolve()
          and m.observation_space.shape == vn.obs_rms.mean.shape == (137,) and m.policy_kwargs['actor_obs_dim'] == 106 and m.action_space.shape == (8,),
          f'sha256 {h[:16]}.. (registry {str(rA.get("sha256"))[:16]}..)')
    rev = Path((T.ROOT / 'v04_impact_robust' / 'results' / 'LATEST_REVIEW.txt').read_text().strip())
    R4 = json.loads((rev / 'review.json').read_text())
    check('1 V04 locked review: V04-A selected (checkpoint_500k) and V05-eligible; V04-B not eligible',
          R4['lock']['best']['A_v2']['checkpoint'] == 'checkpoint_500k' and R4['v05_eligible'] == ['A_v2'] and R4['advance']['A_v2']['pass'], str(rev))
    # 2 processes, disk, run dirs, lock, protection, seeds
    ps = subprocess.run(['ps', '-Ao', 'command'], capture_output=True, text=True).stdout
    busy = [l for l in ps.splitlines() if any(k in l for k in ('train_ss10m.py', 'ji_train.py', 'v03_train.py --arm', 'v04_train.py --arm', 'v05_train.py --arm',
                                                               'v4_train.py', 'su_train.py')) and '--dry-run' not in l]
    check('2 no training process running', not busy, '; '.join(busy)[:200])
    free = shutil.disk_usage(T.ROOT).free / 1e9
    check('2 disk space >= 20 GB', free >= 20, f'{free:.0f} GB')
    new = [T.ROOT / 'runs_v2' / f'v05_{arm}' for arm in T.ARMS]
    check('2 run directories are new', not any(d.exists() and any(d.iterdir()) for d in new), ', '.join(str(d) for d in new))
    check('2 V05 locked final set unused (results/FINAL_LOCK.json absent)', not (HERE / 'results' / 'FINAL_LOCK.json').exists())
    refused = []
    for n in ('walk_v2_goal2_5m', 'juan_50m_measured', 'v04_A_v2', 'v04_B_j500', 'v03_att_v2_pilot'):
        try:
            T.check_args(T.parser().parse_args(['--arm', 'A_cons', '--run-dir', str(T.ROOT / 'runs_v2' / n / 'x')]))
        except SystemExit:
            refused.append(n)
    check('2 protected run directories are refused (incl. both V04 runs)', len(refused) == 5, ', '.join(refused))
    ss = {k: set(s for c in V.seed_set(k, 60).values() for s in c) for k in V.SEEDS}
    old = {k: set(s for c in W.seed_set(k, 60).values() for s in c) for k in W.SEEDS}
    disj = all(not (ss[x] & ss[y]) for x in ss for y in ss if x < y) and all(not (ss[x] & old[y]) for x in ss for y in old)
    check('2 V05 seed sets disjoint from each other and from V04_DEV / V04_SELECT / V04_FINAL', disj, json.dumps(V.SEEDS))
    # 3 environment
    cfg = {arm: T.v05_config(arm) for arm in T.ARMS}
    parent_cfg = json.loads(fz.read_text())
    eA, eB = V05Env(cfg['A_cons']), V05Env(cfg['B_fast'])
    mro = [c.__name__ for c in type(eA).__mro__[:8]]
    check('3 class chain', mro == ['V05Env', 'V04Env', 'V03Env', 'SS10MEnv', 'GoalSSEnv', 'BlueBotJuanEnv', 'BlueBotStartupEnv', 'BlueBotGoal31Env'], str(mro))
    from blue_bot_rl.v2 import gait_lab as G
    from blue_bot_rl.v2.env_goal3 import BlueBotGoal3Env
    eg = BlueBotGoal3Env(G.variant_config({}))
    e4 = V04Env(parent_cfg)
    grid = [(ph, s, t) for ph in np.linspace(0, 1, 101) for s in (0.0, 0.05, 0.065, 0.08) for t in (0.2, 0.6, 5.0)]
    d = max(float(np.abs(e.reference.targets(ph, speed=s, t=t, amplitude=0.7325) - eg._ref_targets(ph, speed=s, t=t, amplitude=0.7325)).max())
            for e in (eA, eB, e4) for ph, s, t in grid)
    check("3 reference == Goal V2's SteppingReference (12.8 mm crouch) at all phases and 0 / 0.05 / 0.065 / 0.08 m/s (both arms and V04-A's env)",
          d == 0.0 and all(type(e.reference).__name__ == 'SteppingReference' and abs(e.reference.p.crouch_m - 0.012805535206633172) < 1e-12 for e in (eA, eB)),
          f'max diff {d}')
    for e in (eA, eB):
        w = e.cfg2.rewards
        check(f"3 unchanged safety + V04 objective (cap {e.v05['cap_max']}): tilt 15, gyro 3, heading 20, 3 BW / 5 ms, impact penalty, ankle -19.8, limits, stall, dead <= 70 ms",
              e.g['stop_tilt_deg'] == 15.0 and e.g['stop_gyro'] == 3.0 and e.g['stop_heading_deg'] == 20.0 and e.cfg2.break_impact_bw == 3.0
              and e.cfg2.impact_filter_ms == 5 and w.impact == 2.0 and w.impact_threshold == 1.5 and w.termination == -10.0
              and abs(float(np.degrees(e._ankle_lo).min()) + 19.8) < 0.05 and np.array_equal(e.joint_lo, e4.joint_lo) and np.array_equal(e.joint_hi, e4.joint_hi)
              and np.array_equal(e.servo.stall, e4.servo.stall) and max(e.rb['dead_ms']) <= 70 and max(e.v03['corner_dead_ms']) <= 70
              and e.v04 == e4.v04 and e.v03 == e4.v03,
              f"tilt {e.g['stop_tilt_deg']}, broke {e.cfg2.break_impact_bw} BW, ankle {float(np.degrees(e._ankle_lo).min()):.2f}")
    # 4 level-0 identity vs V04Env
    cur = json.loads(cz.read_text())
    x4, x5 = V04Env(json.loads(fz.read_text())), V05Env(json.loads(json.dumps(cfg['B_fast'])))
    for x in (x4, x5):
        x.set_curriculum_state(cur); x.set_ss_state({'stage': 1, 'su': 1.0, 'v31': 0.0, 'pace': 0.0}); x.set_v04_level(1.0)
    x5.set_speed_cap(0.05)
    vnA = VecNormalize.load(str(vz), DummyVecEnv([lambda: V04Env(json.loads(fz.read_text()))])); vnA.training = False
    qd = rd = 0.0
    for seed in (11, 12, 13):
        o4, _ = x4.reset(seed=seed); o5, _ = x5.reset(seed=seed)
        for _ in range(300):
            act = m.predict(vnA.normalize_obs(o4[None]), deterministic=True)[0][0]
            o4, r4, t4, u4, _ = x4.step(act); o5, r5, t5, u5, _ = x5.step(act)
            qd, rd = max(qd, float(np.abs(x4.data.qpos - x5.data.qpos).max())), max(rd, abs(r4 - r5))
            if t4 or u4 or t5 or u5:
                break
    check('4 cap 0.05 + pace 0: V05Env == V04Env(V04-A config): bit-identical physics and reward', qd == 0.0 and rd < 1e-12, f'max |dq| {qd}, max |dr| {rd}')
    # 5 speed mechanics
    e = eB
    e.set_curriculum_state(cur); e.set_ss_state({'stage': 1, 'su': 1.0, 'v31': 0.0, 'pace': 1.0}); e.set_speed_cap(0.08)
    vs, acc, norm = [], [], []
    for i in range(300):
        e.reset(seed=50000 + i)
        if e.mode == 'goal':
            vs.append(e.ctrl.g['v_max']); acc.append(e.ctrl.g['accel'] / e.ctrl.g['v_max']); norm.append(e.g['v_max'] == e.ctrl.g['v_max'])
    vs = np.array(vs)
    check('5 training targets at cap 0.08: v_ep in [0.05, 0.08], ~30 % at 0.05, rest spread; 5 s ramps; progress normaliser = v_ep',
          vs.min() >= 0.05 - 1e-12 and vs.max() <= 0.08 + 1e-12 and 0.2 < np.mean(np.abs(vs - 0.05) < 1e-12) < 0.4 and vs.max() > 0.075
          and np.allclose(acc, 0.2) and all(norm), f'n {len(vs)}, at 0.05 {np.mean(np.abs(vs - 0.05) < 1e-12):.2f}, max {vs.max():.4f}, accel/v {np.mean(acc):.3f}')
    prof = {}
    for v in (0.05, 0.065, 0.08):
        gc = GoalController({**e.g, 'v_max': v, 'accel': V.accel_for(v), 'decel': V.accel_for(v)}, 1.0)
        t = 0.0
        while gc.est < 0.998 and t < 60:
            gc.step(0.02); t += 0.02
        prof[v] = t
    check('5 evaluator target profile: 1 m commanded in ~1/v + 5 s minus the braking overlap (24.3 / 19.8 / 16.9 s); ideal_1m_s == the controller',
          all(abs(prof[v] - (1.0 / v + 5.0)) < 1.0 and abs(prof[v] - V.ideal_1m_s(v)) < 0.03 for v in prof),
          ', '.join(f'{v}: {t:.2f} s (1/v + 5 s = {1 / v + 5:.1f}; ideal_1m_s {V.ideal_1m_s(v):.2f})' for v, t in prof.items()))
    # 6 randomization
    kp, dead, corner, kick, com, mass, short = [], [], [], [], [], [], []
    for i in range(300):
        e.reset(seed=40000 + i)
        kp.append(float(np.mean(e.servo.kp) / e.cfg.robot.kp)); dead.append(1000 * e.bus['dead']); corner.append(e.v03_phys['corner'])
        kick.append(e.v03_phys['kick_dps']); com.append(e.phys.get('com_mm', np.nan)); mass.append(float(e.model.body_subtreemass[e.root])); short.append(e.short)
    kp, dead, corner, kick, com = np.array(kp), np.array(dead), np.array(corner), np.array(kick), np.array(com, float)
    check('6 randomization kept: stiffness >= 1.15 x, stiff-and-slow corner ~30 % (55-70 ms), dead <= 70 ms, kicks ~50 %, CoM -35..+25, mass 1.66-1.76, short ~15 %',
          kp.max() >= 1.15 and 0.2 < corner.mean() < 0.4 and dead.max() <= 70 + 1e-6 and dead[corner].min() >= 55 - 1e-6 and 0.35 < np.mean(kick != 0) < 0.65
          and np.nanmax(com) > 20 and np.nanmin(com) < -25 and 1.64 < min(mass) and max(mass) < 1.80 and 0.08 < np.mean(short) < 0.22,
          f'kp max {kp.max():.2f}; corner {corner.mean():.2f}; dead {dead.min():.0f}..{dead.max():.0f}; kick {np.mean(kick != 0):.2f}; CoM {np.nanmin(com):+.0f}..{np.nanmax(com):+.0f}; short {np.mean(short):.2f}')
    # 7 reward budget / anti-exploit
    budget = {}
    for arm in T.ARMS:
        env = V05Env(cfg[arm]); env.set_curriculum_state(cur); env.set_ss_state({'stage': 1, 'su': 1.0, 'v31': 0.0, 'pace': 1.0}); env.set_v04_level(1.0)
        env.set_speed_cap(T.ARMS[arm]['target'])
        Rw, Cw, Tw, Pw, nw = rollout(env, m, vnA, range(300, 308))
        Rs, Cs, Ts, Ps, ns = rollout(env, None, None, range(300, 304), stand=True, max_steps=600)
        b = budget[arm] = {'walk_reward_per_step': float(Rw.mean()), 'v04_cost_per_step': float(Cw.mean()), 'pace_per_step': float(Pw.mean()),
                           'cost_share_of_stepping_reward': float(Cw.sum() / max(Tw.sum(), 1e-9)), 'stand_reward_per_step': float(Rs.mean()),
                           'stand_pace_per_step': float(Ps.mean()), 'steps': [nw, ns]}
        check(f'7 {arm} (cap {T.ARMS[arm]["target"]}, pace on): V04-A walking beats standing still; pace <= 0.25 and ~0 when standing; V04 costs < 15 % of stepping reward',
              b['walk_reward_per_step'] > b['stand_reward_per_step'] + 0.3 and Pw.max() <= 0.25 + 1e-9 and b['stand_pace_per_step'] < 0.02
              and b['cost_share_of_stepping_reward'] < 0.15,
              f"walk {b['walk_reward_per_step']:.2f}/step (pace {b['pace_per_step']:.3f}, V04 cost {b['v04_cost_per_step']:.3f}), stand {b['stand_reward_per_step']:.2f}/step (pace {b['stand_pace_per_step']:.3f})")
    # 8 checkpoint round trip
    args = T.parser().parse_args(['--arm', 'B_fast', '--run-dir', str(out / 'unused')])
    model, venv, cfg_d, info, _ = T.build(args, None, 1, DummyVecEnv)
    venv.env_method('set_speed_cap', 0.07)
    st = out / 'roundtrip' / 'checkpoints' / 'checkpoint_0k'
    st.parent.mkdir(parents=True)
    model.save(str(st) + '.zip', exclude=['train']); venv.save(str(st) + '_vecnormalize.pkl')
    Path(str(st) + '_curriculum.json').write_text(json.dumps(venv.env_method('curriculum_state')[0], indent=1))
    Path(str(st) + '_config.json').write_text(json.dumps(cfg_d, indent=1))
    VE._install('base')
    m2, vn2 = G.load_policy((str(st) + '.zip', str(st) + '_vecnormalize.pkl'), G.variant_config({}))
    venv.training = False
    ee = V05Env(cfg_d); o, _ = ee.reset(seed=5); ad = 0.0
    for _ in range(60):
        a1 = model.predict(venv.normalize_obs(o[None]), deterministic=True)[0][0]
        a2 = m2.predict(vn2.normalize_obs(o[None]), deterministic=True)[0][0]
        ad = max(ad, float(np.abs(a1 - a2).max()))
        o, *_ = ee.step(a1)
    stat = max(float(np.abs(venv.obs_rms.mean - vn2.obs_rms.mean).max()), float(np.abs(venv.obs_rms.var - vn2.obs_rms.var).max()))
    stat0 = max(float(np.abs(vn.obs_rms.mean - vn2.obs_rms.mean).max()), float(np.abs(vn.obs_rms.var - vn2.obs_rms.var).max()))
    cj = json.loads(Path(str(st) + '_curriculum.json').read_text())
    check("8 checkpoint + VecNormalize (== V04-A's own statistics) + curriculum + config round trip: identical actions and statistics",
          ad == 0.0 and stat == 0.0 and stat0 == 0.0 and abs(cj.get('v05_speed_cap', 0) - 0.07) < 1e-12 and 'v04_level' in cj, f'action diff {ad}, stat diff {stat}, vs V04-A {stat0}')
    venv.close()
    # 9 evaluator end to end
    seeds = V.seed_set('V05_DEV', 1)
    pols = {'roundtrip': ((str(st) + '.zip', str(st) + '_vecnormalize.pkl'), 'v2'), 'v04a_500k': ((str(mz), str(vz)), 'v2')}
    with mp.get_context('spawn').Pool(a.workers) as pool:
        res = V.evaluate(pols, seeds, pool, targets=(0.05, 0.08))
    keys = ('unsafe', 'stop', 'seconds', 'forward_m', 'td', 'hard25', 'cruise_mps')
    same = all(x[k] == y[k] or (isinstance(x[k], float) and not np.isfinite(x[k]) and not np.isfinite(y[k]))
               for t in res for c in res[t]['roundtrip'] for x, y in zip(res[t]['roundtrip'][c], res[t]['v04a_500k'][c]) for k in keys)
    S = V.summarize(res)
    check('9 evaluator: reloaded checkpoint == V04-A on identical episodes at 0.05 (13 cells) and 0.08 (12 goal cells); the 0.08 target is applied',
          same and len(res['0.050']['roundtrip']) == 13 and len(res['0.080']['roundtrip']) == 12 and S['0.080']['v04a_500k']['cruise_mps'] > S['0.050']['v04a_500k']['cruise_mps']
          and S['0.080']['v04a_500k']['vmax'] == 0.08,
          '; '.join(f"{t}: unsafe {S[t]['v04a_500k']['unsafe_goal']:.3f}, cruise {S[t]['v04a_500k']['cruise_mps']:.3f} m/s, hard/td {S[t]['v04a_500k']['hard25_per_td']:.4f}, "
                    f"joint speed p99 {S[t]['v04a_500k']['speed_ratio_p99']:.2f}" for t in S))
    # 10 rules
    pb = {'unsafe_all': 0.14, 'unsafe_goal': 0.14, 'unsafe_stiff_slow': 0.2, 'unsafe_stiff_only': 0.03, 'unsafe_slow_only': 0.15, 'unsafe_early': 0.08,
          'unsafe_late': 0.06, 'broke_rate': 0.0, 'hard25_per_td': 0.002, 'forward_m': 1.09, 'cadence_steps_s': 3.2, 'cruise_mps': 0.055, 'sat_frac': 0.0,
          'speed_ratio_p99': 0.76, 'reached_1m': 0.41, 'time_to_1m_s': 17.2, 'first_step_success': 0.83}
    good_t = {**pb, 'cruise_mps': 0.075, 'reached_1m': 0.50, 'time_to_1m_s': 14.0}
    gA = T.guard_decision('A_cons', pb, good_t, pb, False)
    gB_warn = T.guard_decision('B_fast', pb, {**good_t, 'unsafe_goal': 0.14 + 0.05}, pb, False)
    gA_ref = T.guard_decision('A_cons', {**pb, 'forward_m': 0.3, 'cadence_steps_s': 1.0}, {**good_t, 'cadence_steps_s': 1.0, 'cruise_mps': 0.01}, pb, False)
    gA_ref2 = T.guard_decision('A_cons', {**pb, 'forward_m': 0.3}, good_t, pb, True)
    gB_hard = T.guard_decision('B_fast', pb, {**good_t, 'hard25_per_td': 0.015}, pb, False)
    gB_act = T.guard_decision('B_fast', pb, {**good_t, 'speed_ratio_p99': 0.90}, pb, False)
    gA_unsafe_t = T.guard_decision('A_cons', pb, {**good_t, 'unsafe_goal': 0.30}, pb, False)
    check('10 guard: healthy = OK; B: half-margin = WARN (cap freeze) not BAD; refusing to walk = BAD, stops on the 2nd; hard landings / joint speed / unsafe at target = BAD',
          not gA[0] and not gA[1] and gB_warn[1] and not gB_warn[0] and gA_ref[0] and not gA_ref[4] and gA_ref2[4] and gB_hard[0] and gB_act[0] and gA_unsafe_t[0],
          f'{gA_ref[2]}')
    z = {'mean': 0.0, 'lo': -0.02, 'hi': 0.02, 'n': 480}
    ci_ok = {k: z for k in ('b_vs_v04a_b', 't_vs_v04a_b', 't_vs_v2_b', 't_ss_vs_v04a_b')}
    ci_ok.update({'t_cruise_vs_v04a_b': {'mean': 0.02, 'lo': 0.015, 'hi': 0.025, 'n': 480}, 't_reached_vs_v04a_b': {'mean': 0.0, 'lo': -0.05, 'hi': 0.05, 'n': 480}})
    p_ok = V.promotion_decision(pb, good_t, pb, ci_ok)[0]
    p_unsafe = V.promotion_decision(pb, good_t, pb, {**ci_ok, 't_vs_v04a_b': {'mean': 0.04, 'lo': 0.01, 'hi': 0.07, 'n': 480}})[0]
    p_noimp = V.promotion_decision(pb, {**good_t, 'cruise_mps': 0.056, 'reached_1m': 0.41, 'time_to_1m_s': 17.0}, pb,
                                   {**ci_ok, 't_cruise_vs_v04a_b': {'mean': 0.001, 'lo': -0.002, 'hi': 0.004, 'n': 480}})[0]
    p_hard = V.promotion_decision(pb, {**good_t, 'hard25_per_td': 0.012}, pb, ci_ok)[0]
    p_base = V.promotion_decision(pb, good_t, pb, {**ci_ok, 'b_vs_v04a_b': {'mean': 0.03, 'lo': 0.005, 'hi': 0.055, 'n': 520}})[0]
    p_act = V.promotion_decision(pb, {**good_t, 'speed_ratio_p99': 0.93}, pb, ci_ok)[0]
    check('10 promotion gate: passes a faster, equally safe walker; fails credibly-less-safe at target, no meaningful gain, > 1 % hard landings, '
          'robustness lost at 0.05, actuator limit', p_ok and not p_unsafe and not p_noimp and not p_hard and not p_base and not p_act)
    caps = {}
    for arm in T.ARMS:
        sch = T.V05Schedule(out / 'sched', {}, arm, guard=False)
        calls = []
        venv_stub = SimpleNamespace(env_method=lambda *x: calls.append(x))
        sch.model = SimpleNamespace(get_env=lambda: venv_stub, logger=SimpleNamespace(record=lambda *x: None))
        sch.origin, seq = 0, []
        for n in range(0, 500_001, 20_480):
            if arm == 'B_fast':
                sch.gate_open = not (150_000 <= n < 250_000)          # an unhealthy stretch
            sch.num_timesteps = n
            sch._push()
            seq.append((n, sch.cap))
        caps[arm] = seq
    capA = dict(caps['A_cons']); capB = dict(caps['B_fast'])
    nA = lambda k: min(capA, key=lambda n: abs(n - k))
    frozen = [c for n, c in caps['B_fast'] if 155_000 <= n < 250_000]
    check('10 speed-cap schedule: A 0.05 until 50k, linear to 0.065 at 300k; B rises after 50k, FROZEN while unhealthy, reaches <= 0.08',
          capA[nA(40_000)] == 0.05 and abs(capA[nA(500_000)] - 0.065) < 1e-12 and 0.055 < capA[nA(175_000)] < 0.06
          and max(frozen) - min(frozen) < 1e-12 and frozen[0] > 0.05 and max(c for _, c in caps['B_fast']) <= 0.08 + 1e-12,
          f"A @175k {capA[nA(175_000)]:.4f}, @500k {capA[nA(500_000)]:.4f}; B frozen at {frozen[0]:.4f} (150-250k), final {caps['B_fast'][-1][1]:.4f}")
    # 11 post selftest on mock runs
    mock = []
    for arm in T.ARMS:
        dd = out / f'mock_{arm}'
        (dd / 'checkpoints').mkdir(parents=True)
        for k in ('50k', '100k'):
            for src, suf in ((mz, '.zip'), (vz, '_vecnormalize.pkl')):
                shutil.copy(src, dd / 'checkpoints' / f'checkpoint_{k}{suf}')
            (dd / 'checkpoints' / f'checkpoint_{k}_config.json').write_text(json.dumps(cfg[arm]))
        (dd / 'run_info_0.json').write_text(json.dumps({'arm': arm, 'target_mps': T.ARMS[arm]['target']}))
        (dd / 'metrics.csv').write_text('checkpoint,score,bad,warn\ncheckpoint_50k,-1.0,False,False\ncheckpoint_100k,-1.2,False,True\n')
        (dd / 'DONE.json').write_text(json.dumps({'stopped': None, 'new_steps': 0, 'final_speed_cap': T.ARMS[arm]['target']}))
        mock.append(str(dd))
    regp = T.ROOT / 'model_registry' / 'V05_safe_acceleration.json'
    reg_before = regp.read_text() if regp.exists() else None
    r = subprocess.run([sys.executable, str(HERE / 'v05_post.py'), *mock, '--selftest', '--select-n', '1', '--final-n', '1', '--workers', str(a.workers),
                        '--out', str(out / 'post_selftest')], capture_output=True, text=True)
    rv = out / 'post_selftest' / 'review.json'
    reg_after = regp.read_text() if regp.exists() else None
    okp = r.returncode == 0 and rv.exists() and (out / 'post_selftest' / 'REVIEW.md').exists() and not (HERE / 'results' / 'FINAL_LOCK.json').exists() and reg_before == reg_after
    if okp:
        R = json.loads(rv.read_text())
        okp = set(R['promotion']) == set(T.ARMS) and R['lock']['strongest'] in T.ARMS and set(R['final']) == {'0.050', '0.065', '0.080'} \
            and abs(R['paired']['A_cons']['b_vs_v04a_b']['mean']) < 1e-12
    check('11 v05_post.py --selftest: selection, 3 targets x 5 policies, paired CIs, gate, REVIEW.md + review.json; no lock / registry write', okp,
          (r.stderr or '')[-300:] if not okp else str(out / 'post_selftest' / 'REVIEW.md'))
    # 12 timing
    t4, t5 = V04Env(json.loads(fz.read_text())), V05Env(cfg['B_fast'])
    t5.set_speed_cap(0.08); t5.set_ss_state({'stage': 1, 'su': 1.0, 'v31': 0.0, 'pace': 1.0})
    tt = {}
    for nm, x in (('V04Env', t4), ('V05Env', t5)):
        x.reset(seed=1); t0 = time.perf_counter()
        for _ in range(400):
            _, _, te, tr, _ = x.step(np.zeros(8))
            if te or tr:
                x.reset(seed=2)
        tt[nm] = (time.perf_counter() - t0) / 400 * 1000
    check('12 V05 step time within 30 % of V04', tt['V05Env'] < 1.3 * tt['V04Env'], f"V04Env {tt['V04Env']:.2f} ms, V05Env {tt['V05Env']:.2f} ms per step")
    (out / 'v05_preflight.json').write_text(json.dumps({'checks': RES, 'reward_budget': budget}, indent=1, default=str))
    bad = [k for k, v in RES.items() if not v['ok']]
    print(f'PREFLIGHT: ALL {len(RES)} PASS' if not bad else f'PREFLIGHT: FAILED {bad}')
    sys.exit(0 if not bad else 1)


if __name__ == '__main__':
    main()
