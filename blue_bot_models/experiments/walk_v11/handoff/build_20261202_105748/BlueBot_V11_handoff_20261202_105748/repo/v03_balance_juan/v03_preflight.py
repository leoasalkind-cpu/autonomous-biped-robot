#!/usr/bin/env python3
"""V03 preflight - NO TRAINING (no PPO update anywhere). Writes only to --out.

    .venv/bin/python v03_balance_juan/v03_preflight.py --out /tmp/v03_preflight

 1 sources: Juan 500K and Goal V2 files present, spaces match their VecNormalize
 2 no training process running; 9 disk space; pilot run directories new
 3 environment: class chain, Juan reference 9 mm, ankle floor -19.8 deg, 15 deg tilt stop, 3 BW 'broke', dead time <= 70 ms
 4 randomization over 300 training resets: episode-average stiffness now reaches >= 1.15 x, stiff-and-slow corner present
   (~30 %), dead time 30-70 ms, initial pitch-rate kicks, CoM -35..+25 mm, mass 1.66-1.76 kg
 5 attitude inputs: zero at the start, follow a real body rotation, cancel the random IMU mounting offset, timer 0 -> 1
 6 surgery: extended Juan 500K = identical actions / values; mirror symmetry exact; new weights zero and trainable
 7 evaluator end to end: the (untrained) extended model, saved to --out, evaluated as arch 'att' next to Juan 500K
   (arch 'base') on the same V03_QUICK seeds -> identical episode results; all 13 cells run
 8 guard / advance rules on synthetic numbers
"""
import argparse
import json
import math
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import v03_train as T  # noqa: E402  (sets sys.path)

RES = {}


def check(name, ok, detail=''):
    RES[name] = {'ok': bool(ok), 'detail': detail}
    print(f"{'PASS' if ok else 'FAIL'}  {name}  {detail}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', required=True)
    ap.add_argument('--workers', type=int, default=8)
    a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    import multiprocessing as mp
    import torch as th
    from stable_baselines3 import PPO
    from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize
    from blue_bot_rl.v2.config_v2 import V2Config
    import v03_eval as VE
    import v03_surgery as S
    from v03_env import V03Env, V03ObsEnv, make_v03, mirror_maps_v03
    from train_ss10m import guard_decision

    # 1 sources
    for init in ('j500', 'v2'):
        mz, vz, cz = T.source_files(init)
        m = PPO.load(str(mz), device='cpu')
        import pickle
        vn = pickle.load(open(vz, 'rb'))
        check(f'1 source {init}: files + spaces', mz.exists() and vz.exists() and m.observation_space.shape == vn.obs_rms.mean.shape == (137,)
              and m.policy_kwargs['actor_obs_dim'] == 106, f'{mz.name}, {vz.name}, obs {m.observation_space.shape}')
    # 2 processes / disk / run dirs
    ps = subprocess.run(['ps', '-Ao', 'command'], capture_output=True, text=True).stdout
    busy = [l for l in ps.splitlines() if any(k in l for k in ('train_ss10m.py', 'ji_train.py', 'v03_train.py --arm', 'v4_train.py', 'su_train.py')) and '--dry-run' not in l]
    check('2 no training process running', not busy, '; '.join(busy)[:200])
    free = shutil.disk_usage(T.ROOT).free / 1e9
    check('9 disk space >= 20 GB', free >= 20, f'{free:.0f} GB')
    new = [T.ROOT / 'runs_v2' / f'v03_{arm}_pilot' for arm in T.ARMS]
    check('9 pilot run directories are new', not any(d.exists() for d in new), ', '.join(d.name for d in new))
    # 3 environment
    def cfg(att):
        c = V2Config.from_dict(json.loads(Path(str(T.J500) + '_config.json').read_text())); make_v03(c, att); return c.to_dict()
    cb, ca = cfg(False), cfg(True)
    e = V03Env(cb)
    mro = [c.__name__ for c in type(e).__mro__[:6]]
    check('3 class chain', mro == ['V03Env', 'SS10MEnv', 'GoalSSEnv', 'BlueBotJuanEnv', 'BlueBotStartupEnv', 'BlueBotGoal31Env'], str(mro))
    check('3 Juan reference 9 mm / ankle -19.8 / tilt 15 / broke 3 BW / dead <= 70 ms',
          type(e.reference).__name__ == 'JuanReference' and abs(e.reference.p.crouch_m - 0.009) < 1e-9 and abs(float(np.degrees(e._ankle_lo).min()) + 19.8) < 0.05
          and e.g['stop_tilt_deg'] == 15.0 and e.cfg2.break_impact_bw == 3.0 and max(e.rb['dead_ms']) <= 70 and max(e.v03['corner_dead_ms']) <= 70)
    # 4 randomization
    cur = json.loads(Path(str(T.J500) + '_curriculum.json').read_text())
    e.set_curriculum_state(cur)
    e.set_ss_state({'stage': 1, 'su': 1.0, 'v31': 0.0, 'pace': 0.0})
    kp, dead, corner, kick, com, mass = [], [], [], [], [], []
    for i in range(300):
        e.reset(seed=20000 + i)
        kp.append(float(np.mean(e.servo.kp) / e.cfg.robot.kp)); dead.append(1000 * e.bus['dead']); corner.append(e.v03_phys['corner'])
        kick.append(e.v03_phys['kick_dps']); com.append(e.phys.get('com_mm', np.nan)); mass.append(float(e.model.body_subtreemass[e.root]))
    kp, dead, corner, kick = np.array(kp), np.array(dead), np.array(corner), np.array(kick)
    check('4 episode-average stiffness reaches the stiff/slow test level (>= 0.95 x in >= 25 % of episodes, max >= 1.15)',
          np.mean(kp >= 0.95) >= 0.25 and kp.max() >= 1.15, f'p50 {np.median(kp):.2f}, p95 {np.percentile(kp, 95):.2f}, max {kp.max():.2f}, share >= 0.95: {np.mean(kp >= 0.95):.2f}')
    check('4 stiff-and-slow corner ~30 % with dead 55-70 ms; all dead <= 70 ms', 0.2 < corner.mean() < 0.4 and dead.max() <= 70.0 + 1e-6
          and dead[corner].min() >= 55 - 1e-6, f'corner {corner.mean():.2f}, dead {dead.min():.0f}..{dead.max():.0f} ms')
    check('4 initial pitch-rate kicks (~50 %, |w| <= 12 deg/s)', 0.35 < np.mean(kick != 0) < 0.65 and np.abs(kick).max() <= 12.0 + 1e-6, f'share {np.mean(kick != 0):.2f}, max {np.abs(kick).max():.1f}')
    com = np.array(com, float)
    check('4 CoM -35..+25 mm and mass 1.66-1.76 kg', np.nanmax(com) > 20 and np.nanmin(com) < -25 and 1.64 < min(mass) and max(mass) < 1.80,
          f'CoM {np.nanmin(com):+.1f}..{np.nanmax(com):+.1f} mm, mass {min(mass):.3f}..{max(mass):.3f}')
    # 5 attitude inputs
    eo = V03ObsEnv(ca)
    eo.eval_case, eo.cfg.randomization.enabled = 'nominal', False
    o, _ = eo.reset(seed=1)
    a0 = o[106:109].copy()
    import mujoco
    from blue_bot_rl import robot as R
    eo.data.qvel[3:6] = R.BODY_FROM_ROBOT @ np.array([0.0, math.radians(30), 0.0])      # nose-down rotation
    for _ in range(5):
        o, *_ = eo.step(np.zeros(8))
    a1 = o[106:109].copy()
    eo.domain.imu_tilt = np.eye(3)
    from blue_bot_rl.v2.env_goal import imu_pitch_rot
    eo.domain.imu_tilt = imu_pitch_rot(2.5)
    o2, _ = eo.reset(seed=1)
    check('5 attitude inputs: 0 at start, d_pitch > 0 after a nose-down rotation, timer rises',
          np.allclose(a0[:2], 0) and a0[2] == 0 and a1[0] > 0.2 and a1[2] > 0, f'start {a0.round(3)}, after 0.1 s {a1.round(3)}')
    check('5 attitude inputs cancel an IMU mounting offset (start = 0 with a 2.5 deg offset)', np.allclose(o2[106:108], 0), f'{o2[106:109].round(3)}')
    # 6 surgery
    mz, vz, _ = T.source_files('j500')
    probe = V03ObsEnv(ca)
    model, vn, src, vn_old = S.extend(mz, vz, probe, DummyVecEnv([lambda: V03ObsEnv(ca)]))
    e_old, e_new = V03Env(cb), V03ObsEnv(ca)
    for x in (e_old, e_new):
        x.eval_case, x.cfg.randomization.enabled = 'nominal', False
    idc = S.identity_check(src, vn_old, model, vn, e_old, e_new, steps=100, seed=2)
    perm, sign, jp, js = mirror_maps_v03(e_new)
    o, _ = e_new.reset(seed=3); err = 0.0
    for _ in range(30):
        n = vn.normalize_obs(o[None]).astype(np.float32); nm = (n[:, perm] * np.array(sign)).astype(np.float32)
        aa, am = model.predict(n, deterministic=True)[0][0], model.predict(nm, deterministic=True)[0][0]
        err = max(err, float(np.max(np.abs(am - aa[jp] * np.array(js)))))
        o, *_ = e_new.step(aa)
    w = model.policy.mlp_extractor.policy_net[0].weight
    check('6 surgery: identical actions / values, exact mirror symmetry, zero + trainable new weights',
          idc['max_action_diff'] < 1e-6 and idc['max_value_diff'] < 1e-3 and err < 1e-5 and float(w[:, 106:109].abs().max()) == 0 and w.requires_grad,
          f'{idc}, mirror err {err:.2e}')
    stem = out / 'extended_j500_untrained'
    model.save(str(stem) + '.zip'); vn.save(str(stem) + '_vecnormalize.pkl')
    # 7 evaluator end to end
    seeds = VE.seed_set('V03_QUICK', 1)
    pols = {'ext': ((str(stem) + '.zip', str(stem) + '_vecnormalize.pkl'), 'juan', 'att'), 'juan_500k': VE.BASELINES['juan_500k'],
            'goal_v2': VE.BASELINES['goal_v2']}
    with mp.get_context('spawn').Pool(a.workers) as pool:
        res = VE.evaluate(pols, seeds, pool)
    keys = ('unsafe', 'stop', 'seconds', 'forward_m', 'su_fwd_pitch_deg', 'reached_1m')
    same = all(abs(x[k] - y[k]) < 1e-6 if isinstance(x[k], float) and np.isfinite(x[k]) else x[k] == y[k] or (isinstance(x[k], float) and not np.isfinite(x[k]))
               for c in res['ext'] for x, y in zip(res['ext'][c], res['juan_500k'][c]) for k in keys)
    check('7 evaluator: untrained extended model == Juan 500K on identical seeds, all 13 cells', same and len(res['ext']) == 13,
          f"cells {len(res['ext'])}")
    Ssum = VE.summarize(res)
    print('   quick numbers (1 seed/cell):', {n: {k: round(Ssum[n][k], 3) for k in ('unsafe_all', 'unsafe_stiff_slow', 'unsafe_early', 'unsafe_late', 'broke_rate')} for n in Ssum})
    # 8 rules
    j5 = {'unsafe_all': 0.26, 'forward_m': 1.1, 'reached_1m': 0.4, 'unsafe_stiff_slow': 0.45, 'unsafe_early': 0.06, 'time_to_1m_s': 14.9}
    v2 = {'unsafe_all': 0.16, 'forward_m': 1.0, 'reached_1m': 0.4, 'unsafe_stiff_slow': 0.15, 'unsafe_early': 0.09, 'time_to_1m_s': 17.2}
    good = {'unsafe_all': 0.17, 'forward_m': 1.05, 'reached_1m': 0.45, 'unsafe_stiff_slow': 0.22, 'unsafe_early': 0.05, 'time_to_1m_s': 15.5}
    p_good, _ = VE.advance_decision(good, j5, v2)
    p_slow, _ = VE.advance_decision({**good, 'time_to_1m_s': 16.5}, j5, v2)
    p_ss, _ = VE.advance_decision({**good, 'unsafe_stiff_slow': 0.35}, j5, v2)
    p_all, _ = VE.advance_decision({**good, 'unsafe_all': 0.22}, j5, v2)
    g_bad = guard_decision({**good, 'unsafe_all': 0.6}, j5, v2, prev_bad=True)
    check('8 advance gate: passes a safe + fast candidate; fails slower, stiff/slow 0.35, all-cell 0.22; guard stops 2nd bad',
          p_good and not p_slow and not p_ss and not p_all and g_bad[2])
    (out / 'v03_preflight.json').write_text(json.dumps(RES, indent=1, default=str))
    bad = [k for k, v in RES.items() if not v['ok']]
    print('PREFLIGHT: ALL PASS' if not bad else f'PREFLIGHT: FAILED {bad}')
    sys.exit(0 if not bad else 1)


if __name__ == '__main__':
    main()
