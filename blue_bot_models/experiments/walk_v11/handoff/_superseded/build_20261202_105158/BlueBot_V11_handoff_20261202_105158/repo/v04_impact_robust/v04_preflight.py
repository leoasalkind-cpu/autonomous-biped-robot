#!/usr/bin/env python3
"""V04 preflight - NO TRAINING (no PPO update anywhere). Writes only to --out.

    .venv/bin/python v04_impact_robust/v04_preflight.py --out /tmp/v04_preflight

 1 parents: Goal V2 / Juan 500K files (+ sha256), 137-input observation (actor 106), 8-D action, VecNormalize shape,
   identical mirror maps -> compatible, no migration
 2 no training process running; disk; new run directories; locked final set unused; protected directories refused
 3 environment: class chain; Arm A reference == Goal V2's own reference (all phases / speeds), Arm B == Juan's (9 mm);
   unchanged safety: 15 deg tilt, 3 BW stop, 5 ms impact filter, Goal V2 impact penalty, ankle floor -19.8 deg, joint
   limits, servo stall torque, bus dead time <= 70 ms
 4 the touchdown monitor is read-only: V04Env and V03Env give bit-identical trajectories for the same seed and actions;
   with V04 level 0 the rewards are identical too
 5 touchdown monitor on synthetic traces (exact peak / double support / descent) and the cost calibration points
 6 randomization over 300 training resets (V03 actuator corner, kicks, CoM, mass) + short startup episodes ~15 %
 7 reward budget / anti-exploit: parents walking under the V04 objective; V04 costs vs stepping reward; STANDING STILL
   earns less per step than walking (no 'refuse to walk' optimum); typical touchdowns cost nothing
 8 checkpoint + VecNormalize save / reload through the evaluator's loader: identical actions and statistics
 9 evaluator end to end (V04_DEV, 1 seed/cell): reloaded checkpoint == Juan 500K on identical episodes, 13 cells,
   impact metrics consistent with the diagnosis
10 guard and V05-gate rules on synthetic numbers; 11 v04_post.py --selftest on mock runs (development seeds only)
12 step-time cost of the physics-rate monitor
"""
import argparse
import copy
import json
import math
import shutil
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import v04_train as T  # noqa: E402  (sets sys.path)

RES = {}


def check(name, ok, detail=''):
    RES[name] = {'ok': bool(ok), 'detail': detail}
    print(f"{'PASS' if ok else 'FAIL'}  {name}  {detail}", flush=True)


def rollout(env, policy, vn, seeds, stand=False, max_steps=None):
    R, C, TASK, steps = [], [], [], 0
    for s in seeds:
        o, _ = env.reset(seed=s)
        if stand:
            env.ref_amp = 0.0
        n = 0
        while True:
            a = np.zeros(8) if stand else policy.predict(vn.normalize_obs(o[None]), deterministic=True)[0][0]
            o, r, te, tr, info = env.step(a)
            R.append(r); C.append(info.get('v04/cost', 0.0)); n += 1
            TASK.append(sum(info.get(f'rew/{k}', 0.0) for k in ('step_event', 'tracking', 'progress', 'success', 'clearance', 'contact_match', 'step_advance')))
            if te or tr or (max_steps and n >= max_steps):
                break
        steps += n
    return np.array(R), np.array(C), np.array(TASK), steps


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
    import v04_eval as W
    import v03_eval as VE
    from touchdown import TouchdownMonitor, costs
    from v04_env import V04Env, V04
    from v03_env import V03Env
    from v04_post import sha256

    # 1 parents
    P = {}
    for init in ('goal_v2', 'juan_500k'):
        mz, vz, cz = T.source_files(init)
        m = PPO.load(str(mz), device='cpu')
        vn = pickle.load(open(vz, 'rb'))
        P[init] = m
        check(f'1 parent {init}: files, obs 137 / actor 106 / action 8, VecNormalize 137',
              all(f.exists() for f in (mz, vz, cz)) and m.observation_space.shape == vn.obs_rms.mean.shape == (137,)
              and m.policy_kwargs['actor_obs_dim'] == 106 and m.action_space.shape == (8,), f'{mz} sha256 {sha256(mz)[:16]}..')
    ka, kb = P['goal_v2'].policy_kwargs, P['juan_500k'].policy_kwargs
    js = lambda v: json.dumps(v, sort_keys=True, default=lambda x: x.tolist() if hasattr(x, 'tolist') else str(x))
    same = set(ka) == set(kb) and all(js(ka[k]) == js(kb[k]) for k in ka)
    check('1 identical observation / mirror interface in both parents (no migration needed)', same, str(sorted(ka)))
    # 2 processes, disk, run dirs, lock, protection
    ps = subprocess.run(['ps', '-Ao', 'command'], capture_output=True, text=True).stdout
    busy = [l for l in ps.splitlines() if any(k in l for k in ('train_ss10m.py', 'ji_train.py', 'v03_train.py --arm', 'v04_train.py --arm', 'v4_train.py', 'su_train.py'))
            and '--dry-run' not in l]
    check('2 no training process running', not busy, '; '.join(busy)[:200])
    free = shutil.disk_usage(T.ROOT).free / 1e9
    check('2 disk space >= 20 GB', free >= 20, f'{free:.0f} GB')
    new = [T.ROOT / 'runs_v2' / f'v04_{arm}' for arm in T.ARMS]
    check('2 run directories are new', not any(d.exists() and any(d.iterdir()) for d in new), ', '.join(str(d) for d in new))
    check('2 locked final set unused (results/FINAL_LOCK.json absent)', not (HERE / 'results' / 'FINAL_LOCK.json').exists())
    refused = []
    for n in ('walk_v2_goal2_5m', 'juan_50m_measured', 'v03_att_v2_pilot', 'ss10m_juan500k'):
        try:
            T.check_args(T.parser().parse_args(['--arm', 'B_j500', '--run-dir', str(T.ROOT / 'runs_v2' / n / 'x')]))
        except SystemExit:
            refused.append(n)
    check('2 protected run directories are refused', len(refused) == 4, ', '.join(refused))
    # 3 environment
    cfg = {arm: T.v04_config(arm) for arm in T.ARMS}
    eA, eB = V04Env(cfg['A_v2']), V04Env(cfg['B_j500'])
    mro = [c.__name__ for c in type(eB).__mro__[:7]]
    check('3 class chain', mro == ['V04Env', 'V03Env', 'SS10MEnv', 'GoalSSEnv', 'BlueBotJuanEnv', 'BlueBotStartupEnv', 'BlueBotGoal31Env'], str(mro))
    from blue_bot_rl.v2 import gait_lab as G
    from blue_bot_rl.v2.env_goal3 import BlueBotGoal3Env
    eg = BlueBotGoal3Env(G.variant_config({}))
    grid = [(ph, s, t) for ph in np.linspace(0, 1, 101) for s in (0.0, 0.03, 0.05) for t in (0.2, 0.6, 5.0)]
    dA = max(float(np.abs(eA.reference.targets(ph, speed=s, t=t, amplitude=0.7325) - eg._ref_targets(ph, speed=s, t=t, amplitude=0.7325)).max()) for ph, s, t in grid)
    import juan_reference as JR
    from env_juan import BlueBotJuanEnv
    ej = BlueBotJuanEnv(json.loads(Path(str(T.J500) + '_config.json').read_text()))
    dB = max(float(np.abs(eB.reference.targets(ph, speed=s, t=t, amplitude=0.7325) - ej.reference.targets(ph, speed=s, t=t, amplitude=0.7325)).max()) for ph, s, t in grid)
    check("3 Arm A reference == Goal V2's (SteppingReference, 12.8 mm), Arm B == Juan's (JuanReference, 9 mm)",
          type(eA.reference).__name__ == 'SteppingReference' and dA == 0.0 and type(eB.reference).__name__ == 'JuanReference' and dB == 0.0
          and abs(eB.reference.p.crouch_m - 0.009) < 1e-12 and abs(eA.reference.p.crouch_m - 0.012805535206633172) < 1e-12, f'max diff A {dA}, B {dB}')
    e3 = V03Env(json.loads(json.dumps(cfg['B_j500'])))
    for e in (eA, eB):
        w = e.cfg2.rewards
        check(f"3 unchanged safety ({e.v04['reference']}): tilt 15, 3 BW / 5 ms, impact penalty 2.0 > 1.5 BW, ankle -19.8, limits, stall, dead <= 70 ms",
              e.g['stop_tilt_deg'] == 15.0 and e.cfg2.break_impact_bw == 3.0 and e.cfg2.impact_filter_ms == 5 and w.impact == 2.0 and w.impact_threshold == 1.5
              and abs(float(np.degrees(e._ankle_lo).min()) + 19.8) < 0.05 and np.array_equal(e.joint_lo, e3.joint_lo) and np.array_equal(e.joint_hi, e3.joint_hi)
              and np.array_equal(e.servo.stall, e3.servo.stall) and max(e.rb['dead_ms']) <= 70 and max(e.v03['corner_dead_ms']) <= 70 and w.termination == -10.0,
              f"tilt {e.g['stop_tilt_deg']}, broke {e.cfg2.break_impact_bw} BW, ankle {float(np.degrees(e._ankle_lo).min()):.2f}")
    # 4 read-only monitor: identical physics; level 0 -> identical reward
    c3 = json.loads(json.dumps(cfg['B_j500']))
    x3, x4 = V03Env(c3), V04Env(cfg['B_j500'])
    cur = json.loads(Path(str(T.J500) + '_curriculum.json').read_text())
    for x in (x3, x4):
        x.set_curriculum_state(cur); x.set_ss_state({'stage': 1, 'su': 1.0, 'v31': 0.0, 'pace': 0.0})
    x4.set_v04_level(0.0)
    m5 = P['juan_500k']
    vn5 = VecNormalize.load(str(T.source_files('juan_500k')[1]), DummyVecEnv([lambda: V04Env(cfg['B_j500'])])); vn5.training = False
    qd = rd = 0.0
    for seed in (11, 12):
        o3, _ = x3.reset(seed=seed); o4, _ = x4.reset(seed=seed)
        for _ in range(250):
            act = m5.predict(vn5.normalize_obs(o4[None]), deterministic=True)[0][0]
            o3, r3, t3, u3, _ = x3.step(act); o4, r4, t4, u4, _ = x4.step(act)
            qd, rd = max(qd, float(np.abs(x3.data.qpos - x4.data.qpos).max())), max(rd, abs(r3 - r4))
            if t3 or u3 or t4 or u4:
                break
    check('4 monitor is read-only: bit-identical physics vs V03Env; V04 level 0 -> identical reward', qd == 0.0 and rd < 1e-12, f'max |dq| {qd}, max |dr| {rd}')
    # 5 monitor on synthetic traces + cost calibration
    h = 0.001
    mon = TouchdownMonitor(h)
    F = [(0.0, 1.0)] * 50 + [(1.2, 1.0)] * 10 + [(2.8, 1.0)] * 6 + [(1.2, 1.0)] * 9 + [(1.2, 0.0)] * 120
    ev = []
    for i, f in enumerate(F):
        ev += mon.feed(np.array(f), np.array([-0.45, 0.0]))
    e0 = ev[0] if ev else {}
    p = V04
    c_typ = costs({'peak_bw': 1.75, 'ds_ms': 45.0, 'vz_mm_s': -260.0}, p)
    c25 = costs({'peak_bw': 2.5, 'ds_ms': 20.0, 'vz_mm_s': -450.0}, p)
    c30 = costs({'peak_bw': 3.0, 'ds_ms': None, 'vz_mm_s': float('nan')}, p)
    check('5 monitor: one touchdown, peak 2.8 (5 ms filter), double support 25 ms, descent -450 mm/s, air 50 ms',
          len(ev) == 1 and abs(e0['peak_bw'] - 2.8) < 1e-9 and abs(e0['ds_ms'] - 25.0) < 1.01 and abs(e0['vz_mm_s'] + 450) < 1e-6 and abs(e0['air_ms'] - 50) < 1e-6, str(e0))
    check('5 costs: typical touchdown (1.75 BW, 45 ms, -260 mm/s) = 0; 2.5 BW / 20 ms / -450 mm/s -> 2.5 / 2.0 / 0.5; 3.0 BW -> 10',
          sum(c_typ.values()) == 0.0 and abs(c25['hard'] - 2.5) < 1e-9 and abs(c25['transfer'] - 2.0) < 1e-9 and abs(c25['descent'] - 0.5) < 1e-9
          and abs(c30['hard'] - 10.0) < 1e-9 and c30['transfer'] == 0.0, f'{c_typ} {c25} {c30}')
    # 6 randomization
    e = eB
    e.set_curriculum_state(cur); e.set_ss_state({'stage': 1, 'su': 1.0, 'v31': 0.0, 'pace': 0.0})
    kp, dead, corner, kick, com, mass, short, reh = [], [], [], [], [], [], [], []
    for i in range(300):
        e.reset(seed=40000 + i)
        kp.append(float(np.mean(e.servo.kp) / e.cfg.robot.kp)); dead.append(1000 * e.bus['dead']); corner.append(e.v03_phys['corner'])
        kick.append(e.v03_phys['kick_dps']); com.append(e.phys.get('com_mm', np.nan)); mass.append(float(e.model.body_subtreemass[e.root]))
        short.append(e.short); reh.append(e.rehearsing)
    kp, dead, corner, kick, com = np.array(kp), np.array(dead), np.array(corner), np.array(kick), np.array(com, float)
    check('6 actuator randomization kept (V03): stiffness reaches >= 1.15 x, stiff-and-slow corner ~30 % (55-70 ms), dead <= 70 ms',
          kp.max() >= 1.15 and 0.2 < corner.mean() < 0.4 and dead.max() <= 70 + 1e-6 and dead[corner].min() >= 55 - 1e-6,
          f'kp p50 {np.median(kp):.2f} p95 {np.percentile(kp, 95):.2f} max {kp.max():.2f}; corner {corner.mean():.2f}; dead {dead.min():.0f}..{dead.max():.0f} ms')
    check('6 kicks ~50 % (<= 12 deg/s), CoM -35..+25 mm, mass 1.66-1.76 kg', 0.35 < np.mean(kick != 0) < 0.65 and np.nanmax(com) > 20 and np.nanmin(com) < -25
          and 1.64 < min(mass) and max(mass) < 1.80, f'kick {np.mean(kick != 0):.2f}; CoM {np.nanmin(com):+.0f}..{np.nanmax(com):+.0f}; mass {min(mass):.3f}..{max(mass):.3f}')
    check('6 short startup episodes ~15 % (V03: 40 %), rehearsal ~20 %', 0.08 < np.mean(short) < 0.22 and 0.12 < np.mean(reh) < 0.28,
          f'short {np.mean(short):.2f}, rehearsal {np.mean(reh):.2f}')
    # 7 reward budget / anti-exploit
    budget = {}
    for arm in T.ARMS:
        init = T.ARMS[arm]['init']
        mz, vz, cz = T.source_files(init)
        env = V04Env(cfg[arm]); env.set_curriculum_state(json.loads(cz.read_text())); env.set_ss_state({'stage': 1, 'su': 1.0, 'v31': 0.0, 'pace': 0.0})
        env.set_v04_level(1.0)
        vn = VecNormalize.load(str(vz), DummyVecEnv([lambda: V04Env(cfg[arm])])); vn.training = False
        Rw, Cw, Tw, nw = rollout(env, P[init], vn, range(300, 308))
        Rs, Cs, Ts, ns = rollout(env, None, None, range(300, 304), stand=True, max_steps=600)
        budget[arm] = {'walk_reward_per_step': float(Rw.mean()), 'v04_cost_per_step': float(Cw.mean()), 'stepping_task_per_step': float(Tw.mean()),
                       'cost_share_of_stepping_reward': float(Cw.sum() / max(Tw.sum(), 1e-9)), 'stand_reward_per_step': float(Rs.mean()),
                       'stand_v04_cost_per_step': float(Cs.mean()), 'steps': [nw, ns]}
        b = budget[arm]
        check(f'7 {arm}: walking beats standing still under V04; V04 costs < 15 % of the stepping reward',
              b['walk_reward_per_step'] > b['stand_reward_per_step'] + 0.3 and b['cost_share_of_stepping_reward'] < 0.15,
              f"walk {b['walk_reward_per_step']:.2f}/step (V04 cost {b['v04_cost_per_step']:.3f}, {100 * b['cost_share_of_stepping_reward']:.1f} % of stepping reward), "
              f"stand {b['stand_reward_per_step']:.2f}/step")
    # 8 checkpoint round trip
    args = T.parser().parse_args(['--arm', 'B_j500', '--run-dir', str(out / 'unused')])
    model, venv, cfg_d, info, _ = T.build(args, None, 1, DummyVecEnv)
    st = out / 'roundtrip' / 'checkpoints' / 'checkpoint_0k'
    st.parent.mkdir(parents=True)
    model.save(str(st) + '.zip', exclude=['train']); venv.save(str(st) + '_vecnormalize.pkl')
    Path(str(st) + '_curriculum.json').write_text(json.dumps(venv.env_method('curriculum_state')[0], indent=1))
    Path(str(st) + '_config.json').write_text(json.dumps(cfg_d, indent=1))
    VE._install('base')
    m2, vn2 = G.load_policy((str(st) + '.zip', str(st) + '_vecnormalize.pkl'), G.variant_config({}))
    venv.training = False
    ee = V04Env(cfg_d); o, _ = ee.reset(seed=5); ad = 0.0
    for _ in range(60):
        a1 = model.predict(venv.normalize_obs(o[None]), deterministic=True)[0][0]
        a2 = m2.predict(vn2.normalize_obs(o[None]), deterministic=True)[0][0]
        ad = max(ad, float(np.abs(a1 - a2).max()))
        o, *_ = ee.step(a1)
    stat = max(float(np.abs(venv.obs_rms.mean - vn2.obs_rms.mean).max()), float(np.abs(venv.obs_rms.var - vn2.obs_rms.var).max()))
    cj = json.loads(Path(str(st) + '_curriculum.json').read_text())
    check('8 checkpoint + VecNormalize + curriculum + config save / reload (evaluator loader): identical actions and statistics',
          ad == 0.0 and stat == 0.0 and 'v04_level' in cj and Path(str(st) + '_config.json').exists(), f'max action diff {ad}, stat diff {stat}')
    venv.close()
    # 9 evaluator end to end
    seeds = W.seed_set('V04_DEV', 1)
    pols = {'roundtrip': ((str(st) + '.zip', str(st) + '_vecnormalize.pkl'), 'juan'), 'juan_500k': W.BASELINES['juan_500k'][:2], 'goal_v2': W.BASELINES['goal_v2'][:2]}
    with mp.get_context('spawn').Pool(a.workers) as pool:
        res = W.evaluate(pols, seeds, pool)
    keys = ('unsafe', 'stop', 'seconds', 'forward_m', 'td', 'hard25')
    same = all(x[k] == y[k] or (isinstance(x[k], float) and not np.isfinite(x[k]) and not np.isfinite(y[k]))
               for c in res['roundtrip'] for x, y in zip(res['roundtrip'][c], res['juan_500k'][c]) for k in keys)
    S = W.summarize(res)
    check('9 evaluator: reloaded checkpoint == Juan 500K on identical episodes, 13 cells; Juan lands harder than Goal V2',
          same and len(res['roundtrip']) == 13 and S['juan_500k']['hard25_per_td'] > S['goal_v2']['hard25_per_td'] and S['juan_500k']['peak_med_bw'] > S['goal_v2']['peak_med_bw'],
          '; '.join(f"{n}: unsafe {S[n]['unsafe_all']:.3f}, hard/td {S[n]['hard25_per_td']:.4f}, peak med {S[n]['peak_med_bw']:.2f}, DS med {S[n]['ds_med_ms']:.0f} ms, cadence {S[n]['cadence_steps_s']:.2f}/s"
                    for n in ('goal_v2', 'juan_500k')))
    # 10 rules
    par = {'unsafe_all': 0.21, 'forward_m': 1.15, 'cadence_steps_s': 3.3, 'hard25_per_td': 0.03, 'unsafe_stiff_slow': 0.4, 'unsafe_early': 0.07, 'unsafe_late': 0.14,
           'broke_rate': 0.10, 'unsafe_stiff_slow': 0.40}
    ok_c = {**par, 'unsafe_all': 0.20, 'hard25_per_td': 0.02}
    b1 = T.guard_decision(ok_c, par, False)
    b_ref = T.guard_decision({**ok_c, 'forward_m': 0.4, 'cadence_steps_s': 1.0}, par, False)
    b_ref2 = T.guard_decision({**ok_c, 'forward_m': 0.4}, par, True)
    b_hard = T.guard_decision({**ok_c, 'hard25_per_td': 0.07}, par, False)
    check('10 guard: healthy = OK; refusing to walk = BAD (stops only on the 2nd consecutive); more hard landings = BAD',
          not b1[0] and b_ref[0] and not b_ref[2] and b_ref2[2] and b_hard[0], f'{b_ref[1]}')
    v2 = {'unsafe_all': 0.13, 'unsafe_stiff_slow': 0.13, 'unsafe_early': 0.07, 'unsafe_late': 0.06, 'forward_m': 1.10, 'reached_1m': 0.40,
          'first_step_success': 0.85, 'cadence_steps_s': 3.15, 'broke_rate': 0.003, 'hard25_per_td': 0.001}
    j5 = {'unsafe_all': 0.21, 'unsafe_stiff_slow': 0.40, 'unsafe_early': 0.07, 'unsafe_late': 0.14, 'forward_m': 1.15, 'reached_1m': 0.44,
          'first_step_success': 0.88, 'cadence_steps_s': 3.30, 'broke_rate': 0.10, 'hard25_per_td': 0.03}
    good = {'unsafe_all': 0.13, 'unsafe_stiff_slow': 0.15, 'unsafe_early': 0.06, 'unsafe_late': 0.06, 'forward_m': 1.15, 'reached_1m': 0.45,
            'first_step_success': 0.88, 'cadence_steps_s': 3.2, 'broke_rate': 0.01, 'hard25_per_td': 0.006}
    civ, cij = {'hi': 0.02}, {'hi': -0.04}
    pg = W.advance_decision(good, v2, j5, j5, civ, cij)[0]
    p_stand = W.advance_decision({**good, 'forward_m': 0.5, 'reached_1m': 0.1}, v2, j5, j5, civ, cij)[0]
    p_fast_unsafe = W.advance_decision({**good, 'unsafe_all': 0.19}, v2, j5, j5, {'hi': 0.09}, cij)[0]
    p_hard = W.advance_decision({**good, 'hard25_per_td': 0.02}, v2, j5, j5, civ, cij)[0]
    p_ns = W.advance_decision(good, v2, j5, j5, civ, {'hi': 0.01})[0]
    check('10 V05 gate: passes a safe walker; fails a standing / slow policy, a faster-but-less-safe one, 2 % hard landings, no significant gain vs Juan',
          pg and not p_stand and not p_fast_unsafe and not p_hard and not p_ns)
    # 11 post-script selftest on mock runs (development seeds only; no lock / registry / pointer)
    mock = []
    for arm in T.ARMS:
        init = T.ARMS[arm]['init']
        mz, vz, cz = T.source_files(init)
        d = out / f'mock_{arm}'
        (d / 'checkpoints').mkdir(parents=True)
        for k in ('50k', '100k'):
            shutil.copy(mz, d / 'checkpoints' / f'checkpoint_{k}.zip'); shutil.copy(vz, d / 'checkpoints' / f'checkpoint_{k}_vecnormalize.pkl')
            Path(d / 'checkpoints' / f'checkpoint_{k}_config.json').write_text(json.dumps(cfg[arm]))
        (d / 'run_info_0.json').write_text(json.dumps({'arm': arm, 'init': init, 'reference': T.ARMS[arm]['reference'], 'eval_ref': T.ARMS[arm]['eval_ref']}))
        (d / 'metrics.csv').write_text('checkpoint,score,bad\ncheckpoint_50k,-1.0,False\ncheckpoint_100k,-1.2,False\n')
        (d / 'DONE.json').write_text(json.dumps({'stopped': None, 'new_steps': 0}))
        mock.append(str(d))
    reg_before = T.ROOT.joinpath('model_registry', 'V04_impact_robust.json').read_text() if T.ROOT.joinpath('model_registry', 'V04_impact_robust.json').exists() else None
    r = subprocess.run([sys.executable, str(HERE / 'v04_post.py'), *mock, '--selftest', '--select-n', '1', '--final-n', '1', '--workers', str(a.workers),
                        '--out', str(out / 'post_selftest')], capture_output=True, text=True)
    rv = out / 'post_selftest' / 'review.json'
    reg_after = T.ROOT.joinpath('model_registry', 'V04_impact_robust.json').read_text() if T.ROOT.joinpath('model_registry', 'V04_impact_robust.json').exists() else None
    okp = r.returncode == 0 and rv.exists() and (out / 'post_selftest' / 'REVIEW.md').exists() and not (HERE / 'results' / 'FINAL_LOCK.json').exists() and reg_before == reg_after
    if okp:
        R = json.loads(rv.read_text())
        okp = set(R['advance']) == set(T.ARMS) and R['lock']['strongest'] in T.ARMS
    check('11 v04_post.py --selftest: selection, paired CIs, gate, REVIEW.md + review.json; no lock / registry write', okp, (r.stderr or '')[-300:] if not okp else str(out / 'post_selftest' / 'REVIEW.md'))
    # 12 timing
    t3 = V03Env(c3); t4 = V04Env(cfg['B_j500'])
    tt = {}
    for nm, x in (('V03Env', t3), ('V04Env', t4)):
        x.reset(seed=1); t0 = time.perf_counter()
        for _ in range(400):
            _, _, te, tr, _ = x.step(np.zeros(8))
            if te or tr:
                x.reset(seed=2)
        tt[nm] = (time.perf_counter() - t0) / 400 * 1000
    check('12 physics-rate monitor overhead < 60 % per env step', tt['V04Env'] < 1.6 * tt['V03Env'], f"V03Env {tt['V03Env']:.2f} ms, V04Env {tt['V04Env']:.2f} ms per step")
    (out / 'v04_preflight.json').write_text(json.dumps({'checks': RES, 'reward_budget': budget}, indent=1, default=str))
    bad = [k for k, v in RES.items() if not v['ok']]
    print('PREFLIGHT: ALL PASS' if not bad else f'PREFLIGHT: FAILED {bad}')
    sys.exit(0 if not bad else 1)


if __name__ == '__main__':
    main()
