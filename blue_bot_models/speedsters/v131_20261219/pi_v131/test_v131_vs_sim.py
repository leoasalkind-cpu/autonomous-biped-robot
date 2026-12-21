#!/usr/bin/env python3
"""MAC ONLY (12-20 05:20 V131 copy of ../../v130_20261219/pi_v130/test_v130_vs_sim.py on imit131 + eval_v131, HARD floor (rug_p 0,
no rug_fixed: the soft floor is simulator contact physics only and does not touch the controller path), default friction mu 1.35
(V131 walkers were trained on bands 0.9-2.2 / 0.9-2.0; 1.35 = V130's band centre, kept so V130 and V131 parity runs are comparable;
--mu overrides). V127 docstring: (12-19 V127; = speedsters/v125_20261217/pi_v126/test_v126_vs_sim.py on imit127 + eval_v127, no disturbances (pert_p 0,
no pert_fixed: the disturbances are simulator physics only and do not touch the controller path); friction = the centre of the walker's
trained friction band, or --mu; V126 parents: their trained mu. Also a check that run_family.json's gov_lead etc. = the settings the
checkpoint was trained with): the Pi's V124 family walker (bluebot_deploy.family_ref.FamilyWalkController + speed_gov + NumpyActor + the exported bundle,
on the Pi's own 12-17 bluebot_deploy package) against the training simulator (imit124.RunRampEnv, standing start), closed loop, the
simulator as the robot, in BOTH speed plans ('self' = governor on the leg-speed estimate, 'time' = timed ramp): every tick the controller's
observation must equal the simulator's actor observation, its action must equal SB3 predict on the VecNormalize'd observation, its
joint targets must equal the simulator's servo targets, and its planned speed / period / speed estimate must equal the simulator's.
Plus: family tables at 300 speeds, speed_gov copy, knee widening.
    test_v131_vs_sim.py <walker name> [--seconds 8] [--mu M]   (walker in pi_v131/pi/artifacts/walkers; default mu 1.35, hard floor)"""
import hashlib
import json
import math
import shutil
import sys
import tempfile
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
PI = HERE / 'pi'                                                         # the V131 walkers
V131 = HERE.parent
SP = V131.parent
V130 = SP / 'v130_20261219'
V127 = SP / 'v127_20261218'
V125 = SP / 'v125_20261217'
V124 = SP / 'v124_20261217'
PI124 = V124 / 'pi_v124' / 'pi'                                          # the Pi code (launcher + family_ref + speed_gov), unchanged since V124
SNAP = SP / 'v120_20261217' / 'pi_v122' / 'pi_snapshot_20261217'      # the Pi's own code, copied read-only 12-17 11:39
sys.path.insert(0, str(V125))
sys.path.insert(0, str(V124))
sys.path.insert(0, str(SP / 'v120_20261217'))
sys.path.insert(0, str(SP))
sys.path.insert(0, str(V127))
sys.path.insert(0, str(V130))
sys.path.insert(0, str(V131))
MU_DEFAULT = 1.35
R = []


def check(name, ok, detail=''):
    R.append(bool(ok))
    print(f"[{'PASS' if ok else 'FAIL'}] {name}" + (f': {detail}' if detail else ''), flush=True)


def load_pi_modules():
    td = Path(tempfile.mkdtemp(prefix='v131_pi_'))
    shutil.copytree(SNAP / 'bluebot_deploy', td / 'bluebot_deploy')
    for f in ('family_ref.py', 'speed_gov.py'):
        shutil.copy2(PI124 / 'bluebot_deploy' / f, td / 'bluebot_deploy' / f)
    sys.path.insert(0, str(td))
    for k in [k for k in sys.modules if k.startswith('bluebot_deploy')]:
        del sys.modules[k]
    import bluebot_deploy.family_ref as FR
    from bluebot_deploy.actor import NumpyActor
    from bluebot_deploy.servo_map import ServoMap
    from bluebot_deploy.motor import MotionWindows
    return FR, NumpyActor, ServoMap, MotionWindows


def main():
    walker = next(x for x in sys.argv[1:] if not x.startswith('--'))
    seconds = float(sys.argv[sys.argv.index('--seconds') + 1]) if '--seconds' in sys.argv else 8.0
    FR, NumpyActor, ServoMap, MotionWindows = load_pi_modules()
    wd = PI / 'artifacts' / 'walkers' / walker
    F = FR.load_family(wd)
    cfg = FR.widen_cfg(json.loads((wd / 'deploy_config.json').read_text()), F)
    actor = NumpyActor(wd / 'actor.npz')
    import imit131 as J
    import eval_v131 as EV
    import speed  # noqa: F401
    import common132  # noqa: F401
    import common13  # noqa: F401
    from stable_baselines3 import PPO
    from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize
    stem = F['source']['checkpoint']
    # friction: the centre of the walker's trained band (V127; condim 4 + torsion via imit125 fric_mu), its trained mu (V126), or --mu
    band = F['source'].get('trained_fric_mu_range')
    mu = (float(sys.argv[sys.argv.index('--mu') + 1]) if '--mu' in sys.argv
          else (MU_DEFAULT if band else F['source'].get('trained_fric_mu')))      # V131: fixed 1.35 on the hard floor (see docstring)
    print(f"friction in the simulator: sliding mu {mu if mu is not None else '1.0 (nominal, condim 3)'}", flush=True)
    m = PPO.load(stem + '.zip', device='cpu', custom_objects={'learning_rate': 1e-4, 'lr_schedule': lambda _: 1e-4, 'clip_range': lambda _: 0.2})
    vn = VecNormalize.load(stem + '_vecnormalize.pkl', DummyVecEnv([J.make_env(0, 1)]))
    vn.training = False
    sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()   # noqa: E731
    check('bluebot_deploy/speed_gov.py = the simulator\'s speed_gov.py', sha(PI124 / 'bluebot_deploy' / 'speed_gov.py') == sha(V124 / 'speed_gov.py'))
    G = EV.trained_gov(stem)
    check('run_family.json speed plan = the settings this checkpoint was trained with (cfg_hist)',
          all(abs(float(F[k]) - G[k]) < 1e-12 for k in EV.GOV_KEYS), json.dumps({k: [F[k], G[k]] for k in EV.GOV_KEYS} | {'src': G['src']}))
    # 1 family tables
    e0 = J.make_env(0, 5)().env
    pf = FR.PiFamily(F)
    err = 0.0
    for v in np.linspace(0.0, 0.7, 300):
        a, b = pf.tables(v), e0.fam.tables(v)
        err = max(err, float(np.abs(a['q'] - b['q']).max()), float(np.abs(a['stance'] - b['stance']).max()), abs(a['period_s'] - b['period_s']))
    check('family tables (joint table, stance, period) = simulator Family.tables at 300 speeds', err == 0.0, f'max {err:.1e}')
    lim_sim = np.stack([e0.joint_lo, e0.joint_hi], 1)
    lim_pi = np.array(cfg['controller_limits_rad'])
    check('controller limits (knee 85 deg) = simulator target limits', np.abs(lim_sim - lim_pi).max() < 1e-9,
          f'max diff {np.degrees(np.abs(lim_sim - lim_pi).max()):.3f} deg')
    # 2 closed loop, both speed plans
    for pace in ('self', 'time'):
        worst = {'obs': 0.0, 'action_vs_sb3': 0.0, 'target': 0.0, 'v_plan': 0.0, 'period': 0.0, 'v_est': 0.0}
        runs = []
        for seed in (9201, 9202, 9203, 9204):
            mon = J.make_env(0, seed, v_top=float(F['v_top_mps']))()
            env = mon.env
            env.set_cfg({'p_ramp': 1.0, 'pace': pace, 'p_pace_time': 0.0, 'p_weak_r': 0.0,
                         'accel': [F['accel_default_mps2'], F['accel_default_mps2']], **{k: float(F[k]) for k in EV.GOV_KEYS},
                         'fric_mu': mu, 'fric_mu_range': None, 'pert_p': 0.0, 'pert_fixed': None, 'rug_p': 0.0, 'rug_fixed': None})
            env.cfg.randomization.enabled = False
            env.reset(seed=seed)
            if mu is not None:                                   # randomization off keeps nominal 1.0; training draws mu +- 0.01 on every geom
                env.model.geom_friction[:, 0] = float(mu)
            A = env.actor_obs_dim

            def sens():
                age = env.data.time - env.fb_t
                q = env.fb_q + env.fb_qd * np.minimum(age, env.rb['extrap_cap_s'])
                return env.gravity_robot(), env.gyro_robot(), q.copy(), env.fb_qd.copy(), env.yaw()
            ctl = FR.FamilyWalkController(cfg, actor, F, pace=pace)
            g, w, q, qd, yaw = sens()
            ctl.start(g, w, q, qd, env.command.heading_target, phase0=float(env.command.phase))
            n, info, term, trunc, vmax = 0, {}, False, False, 0.0
            while n < int(seconds / env.dt):
                full = env.observe()
                worst['obs'] = max(worst['obs'], float(np.abs(ctl.obs - full[:A]).max()))
                v_sim = env.v_sched()
                target, inf = ctl.act()
                worst['v_plan'] = max(worst['v_plan'], abs(inf['v_plan'] - v_sim))
                a_sb3, _ = m.predict(vn.normalize_obs(full[None]), deterministic=True)
                worst['action_vs_sb3'] = max(worst['action_vs_sb3'], float(np.abs(inf['action'] - a_sb3[0]).max()))
                _, _, term, trunc, info = env.step(inf['action'])
                worst['target'] = max(worst['target'], float(np.abs(env.episode.target_buf[-1] - target).max()))
                worst['period'] = max(worst['period'], abs(ctl.period - float(env.T)))
                n += 1
                vmax = max(vmax, float(env.stats['v_ema']))
                if term or trunc:
                    break
                ctl.advance(*sens())
                if pace == 'self':
                    worst['v_est'] = max(worst['v_est'], abs(ctl.v_est - env.pace['v_est']))
            runs.append({'seed': seed, 'ticks': n, 'stop': info.get('imit', {}).get('stop') if (term or trunc) else None,
                         'v_plan_end': round(ctl.v_plan, 3), 'v_true_max': round(vmax, 3)})
        ok = (worst['obs'] < 1e-9 and worst['action_vs_sb3'] < 1e-5 and worst['target'] < 1e-9 and worst['v_plan'] < 1e-12
              and worst['period'] < 1e-12 and worst['v_est'] < 1e-12)
        check(f"closed loop at mu {mu if mu is not None else 1.0}, pace '{pace}': Pi controller = simulator (obs, action vs SB3, servo targets, planned speed, period"
              + (', speed estimate' if pace == 'self' else '') + ')', ok, json.dumps({k: f'{v:.1e}' for k, v in worst.items()}))
        print('   runs:', runs)
    # 3 hardware widening (this run only)
    cfg_shared = json.loads((wd / 'deploy_config.json').read_text())
    sm = ServoMap(cfg_shared)
    win = MotionWindows(sm)
    FR.widen_hardware(sm, win, F)
    ok3, det = True, {}
    for side, j in FR.KNEES:
        sid = int(sm.ids[j])
        q85 = np.array(cfg['home_rad'], float)
        q85[j] = math.radians(85.0)
        c, _, _ = sm.safe_targets(q85)
        lo, hi = win.by_id[sid]
        reach = math.degrees(float(sm.counts_to_rad(np.where(np.arange(8) == j, min(max(c[j], lo), hi), c))[j]))
        over = q85.copy()
        over[j] = math.radians(120.0)
        c2, _, _ = sm.safe_targets(over)
        top = math.degrees(float(sm.counts_to_rad(np.where(np.arange(8) == j, min(max(c2[j], lo), hi), c2))[j]))
        det[side] = {'85_reaches_deg': round(reach, 2), '120_capped_at_deg': round(top, 2), 'window': [lo, hi]}
        ok3 &= abs(reach - 85.0) < 0.25 and top <= 85.0 + 0.25
    others = all(win.by_id[int(sm.ids[j])] == MotionWindows(ServoMap(cfg_shared)).by_id[int(sm.ids[j])] for j in range(8) if j not in (2, 6))
    check('knees: an 85 deg target reaches the servo, 120 deg is capped at 85; other joints unchanged', ok3 and others, json.dumps(det))
    print(f'\n{walker}: {sum(R)}/{len(R)} PASS')
    return 0 if all(R) else 1


if __name__ == '__main__':
    sys.exit(main())
