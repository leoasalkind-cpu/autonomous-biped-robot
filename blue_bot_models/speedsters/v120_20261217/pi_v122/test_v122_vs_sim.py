#!/usr/bin/env python3
"""MAC ONLY: the Pi's V122 table walker (bluebot_deploy.table_ref.TableWalkController + NumpyActor + the exported bundle) against the
training simulator (imit120.RunImitEnv, standing start as on the robot, randomization OFF), closed loop, the simulator as the robot:
every tick the controller's observation must equal the simulator's actor observation, its action must equal SB3 predict on the
VecNormalize'd observation, its joint targets must equal the simulator's servo targets. Plus: table / limits / hardware widening.
    test_v122_vs_sim.py [walker name, default v122_run_52000k] [--seconds 6]"""
import json
import math
import os
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
PI = HERE / 'pi'
V120 = HERE.parent
SP = V120.parent
SNAP = SP.parent / 'experiments' / 'heading_trim_20261210' / 'pi_snapshot_20261210_0040'
sys.path.insert(0, str(PI))                 # the new module first (bluebot_deploy/table_ref.py) ...
sys.path.insert(0, str(V120))
sys.path.insert(0, str(SP))
os.environ.setdefault('V120_EXPERT', str(V120 / 'results' / 'expert_v120_A7_run_45cms.json'))
os.environ.setdefault('V120_KNEE_HI_DEG', '85')
os.environ.setdefault('V120_J_SOFT_DEG', '6.0')
R = []


def check(name, ok, detail=''):
    R.append(bool(ok))
    print(f"[{'PASS' if ok else 'FAIL'}] {name}" + (f': {detail}' if detail else ''), flush=True)


def load_pi_modules():
    """bluebot_deploy = the Pi snapshot's package + the new table_ref.py (a temporary merged copy)"""
    import shutil
    import tempfile
    td = Path(tempfile.mkdtemp(prefix='v122_pi_'))
    shutil.copytree(SNAP / 'bluebot_deploy', td / 'bluebot_deploy')
    shutil.copy2(PI / 'bluebot_deploy' / 'table_ref.py', td / 'bluebot_deploy' / 'table_ref.py')
    sys.path.insert(0, str(td))
    for k in [k for k in sys.modules if k.startswith('bluebot_deploy')]:
        del sys.modules[k]
    import bluebot_deploy.table_ref as TR
    from bluebot_deploy.actor import NumpyActor
    from bluebot_deploy.servo_map import ServoMap
    from bluebot_deploy.motor import MotionWindows
    return TR, NumpyActor, ServoMap, MotionWindows


def main():
    walker = next((x for x in sys.argv[1:] if not x.startswith('--')), 'v122_run_52000k')
    seconds = float(sys.argv[sys.argv.index('--seconds') + 1]) if '--seconds' in sys.argv else 6.0
    TR, NumpyActor, ServoMap, MotionWindows = load_pi_modules()
    wd = PI / 'artifacts' / 'walkers' / walker
    T = TR.load_table(wd)
    cfg = TR.widen_cfg(json.loads((wd / 'deploy_config.json').read_text()), T)
    actor = NumpyActor(wd / 'actor.npz')
    import imit120 as I
    import student_video_v120 as SV
    m, vn, st = SV.load_policy(T['source']['checkpoint'])
    # 1 table = the simulator's reference
    e0 = I.make_env(0, 5, rsi=False)().env
    ref = TR.TableReference(T)
    err = max(float(np.abs(ref.targets(p) - e0.reference.targets(p)).max()) for p in np.linspace(0, 1, 997))
    check('table reference = simulator ExpertReference (997 phases)', err < 1e-12, f'max {err:.2e} rad')
    lim_sim = np.stack([e0.joint_lo, e0.joint_hi], 1)
    lim_pi = np.array(cfg['controller_limits_rad'])
    check('controller limits (knee 85 deg) = simulator target limits', np.abs(lim_sim - lim_pi).max() < 1e-9,
          f'max diff {np.degrees(np.abs(lim_sim - lim_pi).max()):.3f} deg; knee hi {np.degrees(lim_pi[2, 1]):.2f} / {np.degrees(lim_pi[6, 1]):.2f}')
    # 2 closed loop
    worst = {'obs': 0.0, 'action_vs_sb3': 0.0, 'target': 0.0}
    runs = []
    for seed in (9101, 9102, 9103, 9104):
        mon = I.make_env(0, seed, rsi=False)()
        env = mon.env
        env.cfg.randomization.enabled = False
        env.reset(seed=seed)
        env.set_limits(1e9, None)
        A = env.actor_obs_dim
        ph0 = float(T['phase0'])
        env.command.phase = ph0                        # the Pi's fixed start phase
        def sens():
            age = env.data.time - env.fb_t
            q = env.fb_q + env.fb_qd * np.minimum(age, env.rb['extrap_cap_s'])
            return env.gravity_robot(), env.gyro_robot(), q.copy(), env.fb_qd.copy(), env.yaw()
        ctl = TR.TableWalkController(cfg, actor, T)
        g, w, q, qd, yaw = sens()
        ctl.start(g, w, q, qd, env.command.heading_target, command_mps=float(T['command_mps']), phase0=ph0)
        n = 0
        info = {}
        while n < int(seconds / env.dt):
            full = env.observe()
            worst['obs'] = max(worst['obs'], float(np.abs(ctl.obs - full[:A]).max()))
            target, inf = ctl.act()
            a_sb3, _ = m.predict(vn.normalize_obs(full[None]), deterministic=True)
            worst['action_vs_sb3'] = max(worst['action_vs_sb3'], float(np.abs(inf['action'] - a_sb3[0]).max()))
            _, _, term, trunc, info = env.step(inf['action'])
            worst['target'] = max(worst['target'], float(np.abs(env.episode.target_buf[-1] - target).max()))
            n += 1
            if term or trunc:
                break
            ctl.advance(*sens())
        im = info.get('imit', {}) if (term or trunc) else {}
        runs.append({'seed': seed, 'ticks': n, 'stop': im.get('stop'), 'dist_m': im.get('dist_m')})
    ok = worst['obs'] < 1e-9 and worst['action_vs_sb3'] < 1e-5 and worst['target'] < 1e-9
    check('closed loop: Pi controller = simulator (obs, action vs SB3, servo targets)', ok, json.dumps({k: f'{v:.1e}' for k, v in worst.items()}))
    print('   runs:', runs)
    # 3 hardware widening (this run only)
    cfg_shared = json.loads((wd / 'deploy_config.json').read_text())
    sm = ServoMap(cfg_shared)
    win = MotionWindows(sm)
    rec = TR.widen_hardware(sm, win, T)
    ok3 = True
    det = {}
    for side, j in TR.KNEES:
        sid = int(sm.ids[j])
        q85 = np.array(cfg['home_rad'], float)
        q85[j] = math.radians(85.0)
        c, qs, ev = sm.safe_targets(q85)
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
    print(f'\n{sum(R)}/{len(R)} PASS')
    return 0 if all(R) else 1


if __name__ == '__main__':
    sys.exit(main())
