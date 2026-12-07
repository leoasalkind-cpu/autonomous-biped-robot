#!/usr/bin/env python3
"""Can Blue Bot track the Juan-derived reference? Non-training MuJoCo check in GOAL V2'S OWN evaluation environment
(gait_lab.make_env: Goal V2 config, Blue Bot model, fitted servo model with its delays / speed / torque limits,
single-bus feedback, joint limits incl. the -19.8 deg ankle floor). Speed mode: 0.05 m/s after a 0.01 m/s^2 ramp.

  ref_v2       Goal V2's scripted reference, zero policy residual (reference-only tracking)
  ref_juan     Juan-derived reference (juan_reference.py), zero residual, Blue Bot's period 0.514 s
  ref_juan_T   same with Juan's period scaled to Blue Bot's leg length (Froude: 0.672 x sqrt(179/200) = 0.636 s)
  policy_v2    the trained Goal V2 policy (reference + learned residual): what learned balance adds
Amplitude 0.7325 (Goal V2's trained ref_amp) for every run. 6 s per episode, nominal + 2 randomized seeds.

    .venv/bin/python juan_imitation/track_reference.py            # ~30 s -> out/tracking.json
    .venv/bin/python juan_imitation/track_reference.py --view ref_juan [--case nominal] [--seed 0]   # MuJoCo viewer
"""
import argparse
import json
import math
import multiprocessing as mp
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'juan_imitation'))
import numpy as np  # noqa: E402

V2 = ROOT / 'runs_v2' / 'walk_v2_goal2_5m' / 'best_goal_policy'
SECONDS, SPEED = 6.0, 0.05
CASES = [('nominal', 0), ('randomized', 7101), ('randomized', 7102)]
VARIANTS = ['ref_v2', 'ref_juan', 'ref_juan_T', 'policy_v2']


def make(variant, case, seed):
    from blue_bot_rl.v2 import gait_lab as G
    from blue_bot_rl.v2.env_goal3 import BlueBotGoal3Env
    import juan_reference as JR
    cfg_d = G.variant_config({})
    cfg_d['base']['episode_seconds'] = SECONDS
    env = BlueBotGoal3Env(cfg_d)
    if variant.startswith('ref_juan'):
        JR.install(env)
        if variant == 'ref_juan_T':
            G.set_gait_live(env, period=0.672 * math.sqrt(0.179 / 0.200))
    obs = G.reset_episode(env, case, 'speed', speed=SPEED, seed=seed)
    env._max_steps = int(SECONDS / env.dt)
    act = (lambda o: np.zeros(env.nu))
    if variant == 'policy_v2':
        model, vn = G.load_policy(str(V2), cfg_d)
        act = lambda o: model.predict(vn.normalize_obs(o[None]), deterministic=True)[0][0]
    return env, obs, act


def episode(task):
    variant, case, seed = task
    env, obs, act = make(variant, case, seed)
    m, d, tr = env.model, env.data, env.tracker
    sole = [next(g for g in gs if 'sole' in m.geom(g).name) for gs in env.foot_geoms]
    h0 = env.yaw()
    fwd, lat = np.array([math.cos(h0), math.sin(h0)]), np.array([-math.sin(h0), math.cos(h0)])
    p0 = d.qpos[0:2].copy()
    roll, pitch, com_lat, sat, clipped, sole_tilt, pen, swing_fwd = [], [], [], 0, 0, [], [], []
    lift_pos = [None, None]
    orig = env._physics_step if hasattr(env, '_physics_step') else None
    while True:
        obs, _, term, trunc, info = env.step(act(obs))
        g = env.gravity_robot()
        roll.append(math.degrees(math.atan2(g[1], -g[2])))
        pitch.append(math.degrees(math.atan2(g[0], -g[2])))
        feet = np.array([d.geom_xpos[i] for i in sole])
        com = d.subtree_com[env.root]
        mid = 0.5 * (feet[0, :2] + feet[1, :2]) @ lat
        half = 0.5 * abs(float((feet[0, :2] - feet[1, :2]) @ lat))
        com_lat.append((float(com[:2] @ lat) - mid) / max(half, 1e-3))
        sat += int(info.get('saturated', 0) > 0) if 'saturated' in info else 0
        clipped += int(env.reference.last_clipped.any())
        for leg in (0, 1):
            if tr.loads[leg] > 0.2 * env.weight:                 # stance: sole flatness and penetration
                R = d.geom_xmat[sole[leg]].reshape(3, 3)
                sole_tilt.append(math.degrees(math.acos(min(1.0, abs(R[2, 2])))))
                pen.append(1000 * max(0.0, -(feet[leg, 2] - m.geom_size[sole[leg]][2])))
            if tr.loads[leg] < tr.unload and lift_pos[leg] is None:
                lift_pos[leg] = float(feet[leg, :2] @ fwd)
            if tr.new_step[leg] and lift_pos[leg] is not None:
                swing_fwd.append(1000 * (float(feet[leg, :2] @ fwd) - lift_pos[leg]))
            if tr.loads[leg] > tr.load:
                lift_pos[leg] = None
        if term or trunc:
            mm = info['episode_metrics']
            secs = max(mm['seconds'], 1e-9)
            stop = next((k for k in ('tilt', 'gyro', 'heading') if mm.get(f'stop_{k}')), '')
            n = len(roll)
            fw = float((d.qpos[0:2] - p0) @ fwd)
            c = np.array(com_lat)
            return {'variant': variant, 'case': case, 'seed': seed, 'seconds': secs, 'fell': bool(mm['fell'] or stop),
                    'stop': stop or ('fell' if mm['fell'] else ''), 'forward_mm': 1000 * fw, 'speed_mm_s': 1000 * fw / secs,
                    'steps': mm['real_steps'], 'alt_steps': mm['alternating_steps'], 'steps_L': mm['steps_left'], 'steps_R': mm['steps_right'],
                    'clear_mm': mm['mean_step_clearance_mm'], 'swing_fwd_mm': float(np.mean(swing_fwd)) if swing_fwd else 0.0,
                    'slip_mm': 1000 * mm['stance_slip_m'], 'slip_per_forward': mm['stance_slip_m'] / max(abs(fw), 1e-3),
                    'roll_rms_deg': float(np.sqrt(np.mean(np.square(roll)))), 'roll_max_deg': float(np.max(np.abs(roll))),
                    'pitch_mean_deg': float(np.mean(pitch)), 'pitch_min_deg': float(np.min(pitch)),
                    'com_over_stance_amp': float(0.5 * np.ptp(c[n // 3:])) if n > 30 else float('nan'),
                    'stance_sole_tilt_p95_deg': float(np.percentile(sole_tilt, 95)) if sole_tilt else float('nan'),
                    'penetration_max_mm': float(max(pen)) if pen else 0.0,
                    'lim_viol_ticks': mm['lim_viol_ticks'], 'ref_clipped_share': clipped / n,
                    'sat_tick_share': sat / n if 'saturated' in info else None,
                    'info_has_saturation': 'saturated' in info}


def model_checks():
    """Blue Bot model used by the environment: joint axes, left/right mapping, forward direction, geometry, mass."""
    import mujoco
    from blue_bot_rl import robot as R
    from blue_bot_rl.v2 import gait_lab as G
    from blue_bot_rl.v2.env_goal3 import BlueBotGoal3Env
    env = BlueBotGoal3Env(G.variant_config({}))
    m, d = env.model, env.data
    cal = json.loads((ROOT / 'models' / 'blue_bot_mujoco_calibration_model_verified.json').read_text())
    mujoco.mj_resetData(m, d)
    mujoco.mj_forward(m, d)
    Rr = d.xmat[env.root].reshape(3, 3) @ R.BODY_FROM_ROBOT          # robot frame (x forward, y left) in world
    rel = lambda b: Rr.T @ (d.xpos[b] - d.xpos[env.root])
    feet0 = [rel(b) for b in env.foot_bodies]
    out = {'mass_kg': float(m.body_subtreemass[env.root]), 'foot0_robot_y_mm': [1000 * f[1] for f in feet0]}
    names = [m.joint(int(j)).name for j in env.joint_ids]
    out['env_joint_order'] = names
    # +0.2 rad on env joint 1 (physical LEFT hip pitch by the deploy order) -> which foot moves, which way
    moves = {}
    for i in (1, 5):
        mujoco.mj_resetData(m, d)
        d.qpos[env.qpos_idx[i]] += 0.2
        mujoco.mj_forward(m, d)
        dl = [1000 * (rel(b) - f0) for b, f0 in zip(env.foot_bodies, feet0)]
        moves[names[i]] = {'foot0_dx_mm': float(dl[0][0]), 'foot1_dx_mm': float(dl[1][0])}
    out['hip_pitch_plus_0.2rad'] = moves
    G.reset_episode(env, 'nominal', 'goal', seed=0)
    Rw = d.xmat[env.root].reshape(3, 3) @ R.BODY_FROM_ROBOT
    fwd_ok = bool(float(np.asarray(env.ahead) @ Rw[:2, 0] / np.linalg.norm(Rw[:2, 0])) > 0.99)
    out['checks'] = {
        'foot_bodies[0] is on the robot LEFT (+y)': feet0[0][1] > 0 > feet0[1][1],
        'joint 1 moves foot 0 BACKWARD only (physical left hip pitch, + = swings back)':
            moves[names[1]]['foot0_dx_mm'] < -10 and abs(moves[names[1]]['foot1_dx_mm']) < 1,
        'joint 5 moves foot 1 BACKWARD only': moves[names[5]]['foot1_dx_mm'] < -10 and abs(moves[names[5]]['foot0_dx_mm']) < 1,
        'env forward (env.ahead after reset) = robot +x axis': fwd_ok,
        'mass matches the verified calibration model (+-2 %)': abs(out['mass_kg'] - float(cal.get('total_mass_kg', out['mass_kg']))) <= 0.02 * out['mass_kg'],
        'MJCF names swapped as documented (env joint 1 is MJCF right_*)': names[1].startswith('right_')}
    out['checks'] = {k: bool(v) for k, v in out['checks'].items()}
    out['calibration_total_mass_kg'] = cal.get('total_mass_kg')
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--view', choices=VARIANTS)
    ap.add_argument('--case', default='nominal', choices=['nominal', 'randomized', 'backfall'])
    ap.add_argument('--seed', type=int, default=0)
    a = ap.parse_args()
    if a.view:
        import mujoco.viewer
        env, obs, act = make(a.view, a.case, a.seed)
        with mujoco.viewer.launch_passive(env.model, env.data) as v:
            while v.is_running():
                t0 = time.time()
                obs, _, term, trunc, _ = env.step(act(obs))
                v.sync()
                if term or trunc:
                    time.sleep(1.0)
                    env, obs, act = make(a.view, a.case, a.seed)
                    break
                time.sleep(max(0.0, env.dt - (time.time() - t0)))
        return
    chk = model_checks()
    print('MODEL CHECKS: ' + json.dumps(chk['checks']) + f"  (mass {chk['mass_kg']:.3f} kg, calibration {chk['calibration_total_mass_kg']})")
    tasks = [(v, c, s) for v in VARIANTS for c, s in CASES]
    with mp.get_context('spawn').Pool(min(10, len(tasks))) as pool:
        rows = pool.map(episode, tasks)
    keys = ['seconds', 'fell', 'forward_mm', 'steps', 'alt_steps', 'clear_mm', 'swing_fwd_mm', 'slip_per_forward', 'roll_rms_deg',
            'pitch_mean_deg', 'com_over_stance_amp', 'stance_sole_tilt_p95_deg', 'penetration_max_mm', 'lim_viol_ticks', 'ref_clipped_share']
    print(f"{'variant':11s} {'case':10s} " + ' '.join(f'{k[:9]:>9s}' for k in keys))
    for r in rows:
        print(f"{r['variant']:11s} {r['case'][:10]:10s} " + ' '.join(f'{float(r[k]):9.2f}' for k in keys) + (f"  {r['stop']}" if r['stop'] else ''))
    print('saturation info available:', rows[0]['info_has_saturation'])
    (ROOT / 'juan_imitation' / 'out' / 'tracking.json').write_text(json.dumps({'model_checks': chk, 'rows': rows}, indent=1, default=float))


if __name__ == '__main__':
    main()
