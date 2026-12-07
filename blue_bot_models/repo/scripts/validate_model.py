#!/usr/bin/env python3
"""Pre-training validation for Blue Bot RL. SIMULATION ONLY (no serial, no dashboard, no hardware).

Checks (each PASS/FAIL, details in results/validation_report.json):
  1  models load (source physical-limits MJCF and the generated training MJCF)
  2  8 joints: servo ID / MJCF name / physical side and type BY GEOMETRY, axes, positive-rotation meaning
     by perturbation, limits (= verified, training only narrower, knees >= 0), action -> actuator -> joint
  3  home crouch: feet flat, both soles on the floor, settles standing under the servo model, CoM inside
  4  self-collision: inter-leg pairs enabled, hip-to-hip collision sweep, knee direction / hyperextension
  5  actor observation has no privileged information (sensor-level and network-level tests)
  6  left-right mirror symmetry (geometry) and limit asymmetry report
  7  reward sanity: standing still and sliding forward score far below a walking reference
  8  armature = model value (5e-5), bundled inputs match build_info, no pretrained weights shipped
"""
import itertools
import json
import math
import sys
from pathlib import Path

import mujoco
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from blue_bot_rl import robot as R  # noqa: E402
from blue_bot_rl.config import EnvConfig  # noqa: E402
from blue_bot_rl.env import BlueBotEnv  # noqa: E402
from blue_bot_rl.symmetry import check_robot_mirror, mirror_maps  # noqa: E402

RESULTS = {}
STATUS = {}


def check(key, ok, detail):
    STATUS[key] = bool(ok)
    RESULTS[key] = detail
    print(f'[{"PASS" if ok else "FAIL"}] {key}')


def c1_models():
    src = mujoco.MjModel.from_xml_path(str(R.SOURCE_MODEL))
    trn = mujoco.MjModel.from_xml_path(str(R.TRAINING_MODEL))
    hinge = [trn.joint(i).name for i in range(trn.njnt) if trn.jnt_type[i] == mujoco.mjtJoint.mjJNT_HINGE]
    ok = trn.jnt_type[0] == mujoco.mjtJoint.mjJNT_FREE and len(hinge) == 8 and trn.nu == 8 and src.nu == 8
    check('1_models_load', ok, {'source': str(R.SOURCE_MODEL), 'training': str(R.TRAINING_MODEL),
                                'nq': int(trn.nq), 'nv': int(trn.nv), 'nu': int(trn.nu), 'hinges': hinge,
                                'timestep': float(trn.opt.timestep), 'mass_kg': round(float(trn.body_subtreemass[1]), 4)})


def c2_joints(env):
    m, d, sp = env.model, mujoco.MjData(env.model), env.spec_robot
    mujoco.mj_resetDataKeyframe(m, d, env.home_key)
    mujoco.mj_forward(m, d)
    Rr = d.xmat[env.root].reshape(3, 3) @ R.BODY_FROM_ROBOT
    fwd, left, up = Rr[:, 0], Rr[:, 1], Rr[:, 2]
    rows, ok = [], True
    for i, phys in enumerate(sp.physical):
        jid = env.joint_ids[i]
        axis_w = d.xaxis[jid].copy()
        kind = 'roll' if abs(axis_w @ fwd) > 0.98 else 'pitch' if abs(axis_w @ left) > 0.98 else '?'
        side = 'left' if d.xanchor[jid] @ left - d.xpos[env.root] @ left > 0 else 'right'
        # perturb +0.01 rad, watch the foot of this leg
        foot = env.foot_bodies[0 if phys.startswith('left') else 1]
        p0 = d.xipos[foot].copy()
        d2 = mujoco.MjData(m)
        d2.qpos[:] = d.qpos
        d2.qpos[env.qpos_idx[i]] += 0.01
        mujoco.mj_kinematics(m, d2)
        dp = (d2.xipos[foot] - p0) / 0.01
        if kind == 'roll':
            meaning = 'leg swings RIGHT' if dp @ left < 0 else 'leg swings LEFT'
            expected = 'leg swings RIGHT'
        elif phys.endswith('ankle'):
            toe = d2.xipos[foot] - d2.xpos[foot]   # CoM of foot is ahead of the ankle: toe-down lowers it
            meaning = 'toes DOWN' if dp @ up < 0 else 'toes UP'
            expected = 'toes DOWN'
            _ = toe
        else:
            meaning = 'swings BACKWARD' if dp @ fwd < 0 else 'swings FORWARD'
            expected = 'swings BACKWARD'
        want_kind = 'roll' if 'roll' in phys else 'pitch'
        # action mapping: +1 action on joint i only moves the target of joint i, in MJCF qpos i
        env.reset(seed=0)
        env.episode.filtered[:] = 0
        a = np.zeros(8)
        a[i] = 1.0
        target = np.clip(env.home_joint + env.cfg.action_scale * a, env.joint_lo, env.joint_hi)
        moved = np.flatnonzero(np.abs(target - env.home_joint) > 1e-9).tolist()
        # actuator i applies generalized force ONLY to joint i's dof (transmission check, not dynamics)
        d3 = mujoco.MjData(m)
        d3.qpos[:] = d.qpos
        d3.ctrl[:] = 0
        d3.ctrl[env.act_ids[i]] = 1.0
        mujoco.mj_forward(m, d3)
        nz = np.flatnonzero(np.abs(d3.qfrc_actuator) > 1e-12)
        drives = int(list(env.dof_idx).index(nz[0])) if len(nz) == 1 and nz[0] in env.dof_idx else -1
        assert m.actuator_trnid[env.act_ids[i], 0] == jid
        lim_xml = np.degrees(m.jnt_range[jid])
        perm, trn = np.degrees(sp.permitted_rad[i]), np.degrees(sp.training_rad[i])
        row_ok = (kind == want_kind and side == phys.split('_')[0] and meaning == expected and moved == [i]
                  and drives == i and np.allclose(lim_xml, perm, atol=1e-4)
                  and trn[0] >= perm[0] - 1e-9 and trn[1] <= perm[1] + 1e-9
                  and (not phys.endswith('knee') or trn[0] >= 0))
        ok &= bool(row_ok)
        rows.append({'index': i, 'physical': phys, 'servo_id': sp.servo_id[i], 'mjcf': sp.mjcf[i],
                     'type_by_geometry': kind, 'side_by_geometry': side, 'axis_world': axis_w.round(4).tolist(),
                     'plus_q_means': meaning, 'xml_range_deg': lim_xml.round(2).tolist(),
                     'verified_permitted_deg': perm.round(2).tolist(), 'training_deg': trn.round(2).tolist(),
                     'action_moves_target_index': moved, 'actuator_drives_index': drives, 'ok': bool(row_ok)})
    check('2_joint_axes_limits_actions', ok, rows)


def sole_info(env, d):
    m = env.model
    out = []
    for leg, b in enumerate(env.foot_bodies):
        g = [x for x in env.foot_geoms[leg] if m.geom(x).name.endswith('sole')][0]
        Rg = d.geom_xmat[g].reshape(3, 3)
        tilt = math.degrees(math.acos(np.clip(Rg[:, 2] @ np.array([0, 0, 1.0]), -1, 1)))
        corners = d.geom_xpos[g] + (np.array([[x, y, -1] for x in (-1, 1) for y in (-1, 1)]) * m.geom_size[g]) @ Rg.T
        out.append({'foot': R.FOOT_BODIES[leg], 'physical': ('left', 'right')[leg], 'tilt_deg': round(tilt, 4),
                    'corner_z_mm': (corners[:, 2] * 1000).round(3).tolist()})
    return out


def c3_home(env):
    m, d = env.model, env.data
    env.reset_to_home()
    flat = sole_info(env, d)
    # settle 2 s under the servo model, nominal physics, zero actions (= hold home)
    env.reset(seed=0)
    forces, tilt = [], []
    for _ in range(100):
        _, _, term, _, info = env.step(np.zeros(8))
        forces.append(env.foot_forces().copy())
        tilt.append(math.degrees(math.acos(np.clip(-env.gravity_robot()[2], -1, 1))))
        if term:
            break
    f = np.mean(forces[-25:], axis=0)
    bad, n_leg, _ = env.contact_summary()
    # CoM over the support polygon (soles' bottom faces)
    com = d.subtree_com[env.root]
    pts = []
    for leg in range(2):
        g = [x for x in env.foot_geoms[leg] if m.geom(x).name.endswith('sole')][0]
        Rg = d.geom_xmat[g].reshape(3, 3)
        pts += list((d.geom_xpos[g] + (np.array([[x, y, -1] for x in (-1, 1) for y in (-1, 1)]) * m.geom_size[g]) @ Rg.T)[:, :2])
    pts = np.array(pts)
    from_hull = _inside_hull(com[:2], pts)
    ok = (all(s['tilt_deg'] < 0.01 for s in flat) and not term and all(f > 0.3 * env.weight)
          and max(tilt) < 5 and not bad and n_leg == 0 and from_hull > 0.01)
    check('3_home_pose_and_contact', ok, {
        'home_deg': {p: round(float(np.degrees(v)), 2) for p, v in zip(env.spec_robot.physical, env.home_joint)},
        'sole_flatness_at_home': flat, 'settled_2s_without_falling': not term,
        'foot_force_share_of_weight_LR': (f / env.weight).round(3).tolist(), 'max_torso_tilt_deg': round(max(tilt), 3),
        'non_foot_ground_contact': bad, 'leg_leg_contacts': n_leg,
        'com_margin_inside_support_polygon_m': round(from_hull, 4),
        'com_height_m': round(env.home_height, 4)})


def _inside_hull(p, pts):
    """Signed distance of p inside the convex hull of pts (positive = inside)."""
    pts = pts[np.lexsort((pts[:, 1], pts[:, 0]))]
    cross = lambda o, a, b: (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])
    lower, upper = [], []
    for q in pts:
        while len(lower) >= 2 and cross(lower[-2], lower[-1], q) <= 0:
            lower.pop()
        lower.append(q)
    for q in pts[::-1]:
        while len(upper) >= 2 and cross(upper[-2], upper[-1], q) <= 0:
            upper.pop()
        upper.append(q)
    hull = np.array(lower[:-1] + upper[:-1])
    dmin = np.inf
    for a, b in zip(hull, np.roll(hull, -1, axis=0)):
        e = b - a
        n = np.array([e[1], -e[0]]) / np.linalg.norm(e)
        dmin = min(dmin, -float((p - a) @ n))
    return dmin


def c4_collisions(env):
    m = env.model
    L = np.flatnonzero(env.geom_side == 0)
    Rg = np.flatnonzero(env.geom_side == 1)
    torso = np.flatnonzero(m.geom_bodyid == env.root)
    can = lambda a, b: bool((m.geom_contype[a] & m.geom_conaffinity[b]) or (m.geom_contype[b] & m.geom_conaffinity[a]))
    lr = all(can(a, b) for a in L for b in Rg)
    same = not any(can(a, b) for leg in (L, Rg) for a in leg for b in leg if a != b)
    tor = not any(can(a, b) for a in torso for b in np.concatenate([L, Rg]))
    ground = m.geom('ground').id
    gnd = all(can(ground, g) for g in np.concatenate([L, Rg]))
    # hip-to-hip sweep over the commandable range: home +- action_scale, clipped to training limits
    d = mujoco.MjData(m)
    sp = env.spec_robot
    lo = np.maximum(env.home_joint - env.cfg.action_scale, env.joint_lo)
    hi = np.minimum(env.home_joint + env.cfg.action_scale, env.joint_hi)
    idx = {n: sp.physical.index(n) for n in sp.physical}
    grid = lambda n, k: np.linspace(lo[idx[n]], hi[idx[n]], k)
    hits, first_inward, pair_min = {}, None, {}
    worst = (0.0, None)
    for rl, rr, pl, pr, kl, kr in itertools.product(grid('left_hip_roll', 9), grid('right_hip_roll', 9),
                                                    grid('left_hip_pitch', 5), grid('right_hip_pitch', 5),
                                                    grid('left_knee', 2), grid('right_knee', 2)):
        mujoco.mj_resetDataKeyframe(m, d, env.home_key)
        q = env.home_joint.copy()
        q[[idx['left_hip_roll'], idx['right_hip_roll'], idx['left_hip_pitch'], idx['right_hip_pitch'],
           idx['left_knee'], idx['right_knee']]] = [rl, rr, pl, pr, kl, kr]
        d.qpos[env.qpos_idx] = q
        d.qpos[2] += 0.2   # lift off the floor: only leg-leg contacts
        mujoco.mj_forward(m, d)
        for c in d.contact[: d.ncon]:
            a, b = c.geom
            if env.geom_side[a] >= 0 and env.geom_side[b] >= 0 and env.geom_side[a] != env.geom_side[b]:
                pair = tuple(sorted((m.geom(a).name, m.geom(b).name)))
                hits[pair] = hits.get(pair, 0) + 1
                inward = (-env.roll_out_sign * q[env.hip_roll_idx]).clip(0)
                if -c.dist > worst[0]:
                    worst = (-c.dist, {'pair': pair, 'depth_mm': round(-c.dist * 1000, 2),
                                       'inward_roll_deg_LR': np.degrees(inward).round(2).tolist(),
                                       'hip_pitch_deg_LR': np.degrees([pl, pr]).round(1).tolist(),
                                       'knee_deg_LR': np.degrees([kl, kr]).round(1).tolist()})
                if first_inward is None or inward.sum() < first_inward:
                    first_inward = float(inward.sum())
                key = f'{pair[0]} x {pair[1]}'
                pair_min[key] = min(pair_min.get(key, np.inf), float(inward.sum()))
    total = 9 * 9 * 5 * 5 * 2 * 2
    # knee direction: +q bends (shin swings back); training never commands q < 0
    knee_rows = []
    for name in R.KNEE_JOINTS:
        i = sp.physical.index(name)
        knee_rows.append({'knee': name, 'servo_id': sp.servo_id[i], 'training_deg': np.degrees(sp.training_rad[i]).round(2).tolist(),
                          'mechanical_permitted_deg': np.degrees(sp.permitted_rad[i]).round(2).tolist(),
                          'hyperextension_possible_mechanically_deg': round(float(-np.degrees(sp.permitted_rad[i][0])), 2)})
    knees_ok = all(env.joint_lo[i] >= 0 for i in env.knee_idx)
    ok = lr and same and tor and gnd and knees_ok
    check('4_self_collision_and_knees', ok, {
        'leg_vs_leg_enabled': lr, 'same_leg_disabled': same, 'torso_vs_leg_disabled': tor, 'legs_vs_ground': gnd,
        'hip_sweep_configs': total, 'colliding_pairs_counts': {f'{a} x {b}': n for (a, b), n in hits.items()},
        'colliding_config_share': round(sum(hits.values()) / total, 4),
        'smallest_total_inward_roll_with_contact_deg': None if first_inward is None else round(math.degrees(first_inward), 2),
        'smallest_total_inward_roll_per_pair_deg': {k: round(math.degrees(v), 2) for k, v in pair_min.items()},
        'hip_to_hip_pair': 'left_thigh_cover_envelope x right_thigh_cover_envelope',
        'deepest_overlap': worst[1], 'knees': knee_rows,
        'knee_note': 'positive knee angle = shin swings backward (bends); training clips knee commands at >= 0 '
                     'and penalizes q < 0; the mechanical limits would allow hyperextension'})


def c5_privileged(env):
    env.reset(seed=3)
    for _ in range(5):
        env.step(np.zeros(8))
    d = env.data
    mujoco.mj_forward(env.model, d)  # after mj_step, xmat lags qpos by one substep: refresh first
    gyro_state = None if env.episode.gyro_filtered is None else env.episode.gyro_filtered.copy()

    def sensors():  # the gyro low-pass has state: read from the same filter state each time
        env.episode.gyro_filtered = None if gyro_state is None else gyro_state.copy()
        return env.read_sensors()
    s0 = sensors()
    a0 = env.actor_observation()
    p0 = env.privileged_observation()
    saved = d.qpos.copy(), d.qvel.copy(), env.domain.friction_scale, env.command.ref_xy.copy()
    # change ONLY privileged quantities: position, height, linear velocity, friction, path reference
    d.qpos[0:3] += [0.3, -0.2, 0.05]
    d.qvel[0:3] += [0.4, -0.3, 0.2]
    env.domain.friction_scale = 0.37
    env.command.ref_xy = env.command.ref_xy + 0.1
    mujoco.mj_forward(env.model, d)
    s1, a1, p1 = sensors(), env.actor_observation(), env.privileged_observation()
    d.qpos[:], d.qvel[:], env.domain.friction_scale, env.command.ref_xy = saved
    mujoco.mj_forward(env.model, d)
    sensors_same = bool(np.allclose(s0, s1, atol=1e-12))
    actor_same = bool(np.allclose(a0, a1, atol=1e-12))
    priv_changed = bool(not np.allclose(p0, p1))
    # network level: a fresh policy ignores the privileged part entirely
    import torch as th
    from stable_baselines3.common.vec_env import DummyVecEnv
    from blue_bot_rl.training import POLICY_CFG
    from blue_bot_rl.policy import AsymmetricActorCritic
    from stable_baselines3 import PPO
    venv = DummyVecEnv([lambda: BlueBotEnv(env.cfg.to_dict())])
    model = PPO(AsymmetricActorCritic, venv, n_steps=8, batch_size=8, device='cpu', seed=0,
                policy_kwargs={'actor_obs_dim': env.actor_obs_dim, 'mirror': mirror_maps(env), **POLICY_CFG})
    obs = np.concatenate([a0, p0])[None]
    obs2 = obs.copy()
    obs2[0, env.actor_obs_dim:] = np.random.default_rng(0).normal(0, 50, env.privileged_obs_dim)
    with th.no_grad():
        m1 = model.policy.get_distribution(th.as_tensor(obs, dtype=th.float32)).distribution.mean
        m2 = model.policy.get_distribution(th.as_tensor(obs2, dtype=th.float32)).distribution.mean
        v1 = model.policy.predict_values(th.as_tensor(obs, dtype=th.float32))
        v2 = model.policy.predict_values(th.as_tensor(obs2, dtype=th.float32))
    net_ok = bool(th.allclose(m1, m2)) and not bool(th.allclose(v1, v2))
    ok = sensors_same and actor_same and priv_changed and net_ok and env.actor_obs_dim == 97
    check('5_actor_has_no_privileged_info', ok, {
        'actor_obs_dim': env.actor_obs_dim, 'privileged_obs_dim': env.privileged_obs_dim,
        'actor_layout': '3 x [IMU gravity(3), IMU gyro(3), servo angle - home(8), 0.1 x servo speed(8), previous action(8)]'
                        ' + command(3) + gait clock(2) + IMU heading error(2)',
        'privileged_layout': 'path offset, body velocity(3), CoM height - home, foot contacts(2), sole clearances(2), '
                             'true q - home(8), true 0.1 qd(8), friction scale, leg-contact flag',
        'sensor_reading_unchanged_by_privileged_edits': sensors_same, 'actor_obs_unchanged': actor_same,
        'privileged_obs_changed': priv_changed, 'policy_mean_ignores_privileged_part': bool(th.allclose(m1, m2)),
        'critic_uses_privileged_part': not bool(th.allclose(v1, v2))})


def c6_symmetry(env):
    worst, per = check_robot_mirror(env)
    obs_perm, obs_sign, act_perm, act_sign = mirror_maps(env)
    involution = (np.array(obs_perm)[obs_perm] == np.arange(len(obs_perm))).all()
    m = env.model
    lh, rh = m.body('right_hip_carrier'), m.body('left_hip_carrier')    # physical left, right
    ok = worst < 0.005 and involution
    check('6_mirror_symmetry', ok, {
        'worst_body_com_mismatch_mm': round(worst * 1000, 3),
        'per_body_mismatch_mm': {k: round(v * 1000, 3) for k, v in per.items()},
        'hip_carrier_forward_offset_mismatch_mm': round(abs(float(lh.pos[1] - rh.pos[1])) * 1000, 2),
        'hip_carrier_offset_note': 'the carrier frames sit 51 mm apart along the roll axis (model Y); '
                                   'rotation about an axis does not depend on where along it the frame is, and the '
                                   'carrier masses/thighs are symmetric, so this does not break mirroring',
        'limit_asymmetry_physical': env.spec_robot.asymmetry,
        'resolution': 'training command limits = intersection of each pair (never wider than either leg)'})


def c7_reward_sanity(env):
    cfg = env.cfg
    w = cfg.rewards
    ideal = w.alive + w.tracking_vel + w.tracking_lat_yaw + w.heading + w.gait_contact + w.feet_clearance
    out = {}
    # (a) standing still at a 0.05 m/s command
    env.reset(seed=1, options={'speed': 0.05})
    rs, gates, tr = [], [], []
    for _ in range(150):
        _, r, term, _, info = env.step(np.zeros(8))
        rs.append(r), gates.append(info['step_gate']), tr.append(info['tracking'])
        if term:
            break
    out['standing_still'] = {'mean_reward': round(float(np.mean(rs[25:])), 4), 'mean_tracking': round(float(np.mean(tr[25:])), 4),
                             'mean_step_gate': round(float(np.mean(gates[25:])), 4), 'fell': bool(term)}
    # (b) sliding forward at exactly the commanded speed without stepping (torso dragged along)
    env.reset(seed=1, options={'speed': 0.05})
    rs, gates, tr, vx = [], [], [], []
    orig = env._actuate

    def dragged(action):  # the whole robot carried forward at the command during the step, feet sliding
        res = orig(action)
        h = env.command.heading_target
        u = np.array([np.cos(h), np.sin(h)])
        env.data.qpos[0:2] = res.xy_before + 0.05 * env.dt * u
        env.data.qvel[0:2] = 0.05 * u
        mujoco.mj_forward(env.model, env.data)
        return res
    env._actuate = dragged
    for _ in range(150):
        _, r, term, _, info = env.step(np.zeros(8))
        rs.append(r), gates.append(info['step_gate']), tr.append(info['tracking']), vx.append(info['forward_velocity'])
        if term:
            break
    env._actuate = orig
    out['sliding_forward_at_command'] = {'steps_before_end': len(rs),
                                         'mean_reward_excluding_fall_penalty': round(float(np.mean([x for x in rs if x > -5])), 4),
                                         'mean_reward': round(float(np.mean(rs[25:])), 4), 'mean_tracking': round(float(np.mean(tr[25:])), 4),
                                         'mean_step_gate': round(float(np.mean(gates[25:])), 4),
                                         'mean_forward_velocity': round(float(np.mean(vx[25:])), 4), 'fell': bool(term)}
    out['walking_reference_upper_bound'] = round(ideal, 3)
    stand, slide = out['standing_still']['mean_reward'], out['sliding_forward_at_command']['mean_reward_excluding_fall_penalty']
    out['standing_share_of_reference'] = round(stand / ideal, 4)
    out['sliding_share_of_reference'] = round(slide / ideal, 4)
    ok = stand < 0.15 * ideal and slide < 0.25 * ideal
    check('7_reward_standing_and_sliding_score_low', ok, out)


def c8_package_integrity(env):
    """Armature stays at the model's value; bundled inputs match build_info; no pretrained weights shipped."""
    import hashlib
    sha = lambda f: hashlib.sha256(Path(f).read_bytes()).hexdigest()
    info = json.loads((R.MODELS / 'build_info.json').read_text())
    arm = env.model.dof_armature[env.dof_idx]
    hashes = {'calibration': sha(R.CALIBRATION_COPY) == info['calibration_sha256'],
              'source_model': sha(R.SOURCE_MODEL) == info['source_sha256'],
              'training_model': sha(R.TRAINING_MODEL) == info['output_sha256']}
    weights = sorted(str(f.relative_to(ROOT)) for ext in ('*.npz', '*.pt', '*.pth', '*.onnx', '*.pkl', '*.zip')
                     for f in ROOT.rglob(ext) if '.venv' not in f.parts and 'runs' not in f.parts)
    ok = bool(np.allclose(arm, R.MODEL_ARMATURE) and env.cfg.robot.armature == 0 and all(hashes.values()) and not weights)
    check('8_armature_inputs_no_pretrained_weights', ok, {
        'joint_armature_kg_m2': arm.tolist(), 'config_armature_override': env.cfg.robot.armature,
        'bundled_inputs_match_build_info': hashes, 'calibration_used': str(R.CALIBRATION),
        'weight_files_outside_runs': weights})


def main():
    cfg = EnvConfig()
    c1_models()
    env = BlueBotEnv(cfg.to_dict())
    c2_joints(env)
    c3_home(env)
    c4_collisions(env)
    c5_privileged(env)
    c6_symmetry(env)
    c7_reward_sanity(env)
    c8_package_integrity(env)
    out = ROOT / 'results' / 'validation_report.json'
    out.parent.mkdir(exist_ok=True)
    out.write_text(json.dumps({'all_passed': all(STATUS.values()), 'status': STATUS, 'details': RESULTS},
                              indent=2, default=lambda o: o.tolist() if hasattr(o, 'tolist') else str(o)) + '\n')
    print(f'\n{"ALL CHECKS PASSED" if all(STATUS.values()) else "SOME CHECKS FAILED"} -> {out}')
    return 0 if all(STATUS.values()) else 1


if __name__ == '__main__':
    sys.exit(main())
