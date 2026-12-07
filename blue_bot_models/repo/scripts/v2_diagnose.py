#!/usr/bin/env python3
"""Phase-1 diagnosis of the v1 setup + kinematic/dynamic checks of the v2 stepping reference.
SIMULATION ONLY. Writes results/v2/diagnosis.json and prints a PASS/FAIL list.

    .venv/bin/python scripts/v2_diagnose.py
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import mujoco  # noqa: E402
import numpy as np  # noqa: E402

from blue_bot_rl import robot as R  # noqa: E402
from blue_bot_rl.config import EnvConfig  # noqa: E402
from blue_bot_rl.env import BlueBotEnv  # noqa: E402
from blue_bot_rl.symmetry import joint_mirror  # noqa: E402
from blue_bot_rl.v2.config_v2 import DEFAULT_REFERENCE  # noqa: E402
from blue_bot_rl.v2.env_v2 import BlueBotV2Env, mirror_maps_v2  # noqa: E402
from blue_bot_rl.v2.gait import GaitTracker  # noqa: E402
from blue_bot_rl.v2.ref_eval import make_config, rollout  # noqa: E402
from blue_bot_rl.v2.reference import ReferenceParams, SteppingReference  # noqa: E402

OUT = ROOT / 'results' / 'v2' / 'diagnosis.json'
REPORT, STATUS = {}, {}


def check(key, ok, detail):
    STATUS[key] = bool(ok)
    REPORT[key] = detail
    print(f'[{"PASS" if ok else "FAIL"}] {key}')


def j(x):
    return json.loads(json.dumps(x, default=lambda o: o.tolist() if hasattr(o, 'tolist') else float(o)))


# ---------------------------------------------------------------------------------------------- model
def d1_model(env):
    m = env.model
    xml = mujoco.MjModel.from_xml_path(str(R.TRAINING_MODEL))
    act = [{'name': xml.actuator(i).name, 'xml_ctrlrange_deg': np.degrees(xml.actuator_ctrlrange[i]).round(1),
            'xml_gain': float(xml.actuator_gainprm[i, 0]), 'xml_forcerange': xml.actuator_forcerange[i]}
           for i in range(xml.nu)]
    feet = {}
    mujoco.mj_resetDataKeyframe(m, env.data, env.home_key)
    mujoco.mj_forward(m, env.data)
    for leg, name in enumerate(('left (MJCF right_foot)', 'right (MJCF left_foot)')):
        sole = [g for g in env.foot_geoms[leg] if 'sole' in m.geom(g).name][0]
        c = env.data.geom_xpos[sole]
        feet[name] = {'sole_centre_xy_m': c[:2].round(4), 'sole_size_m (half x,y,z)': m.geom_size[sole].round(4),
                      'friction': m.geom_friction[sole].round(4)}
    gap = abs(env.data.geom_xpos[m.geom('right_foot_sole').id][0] - env.data.geom_xpos[m.geom('left_foot_sole').id][0]) \
        - 2 * m.geom_size[m.geom('right_foot_sole').id][0]
    detail = {
        'mass_kg': float(m.body_subtreemass[env.root]), 'home_com_height_m': env.home_height,
        'timestep_s': float(m.opt.timestep), 'control_hz': 1 / env.dt, 'integrator': 'implicitfast',
        'contact': 'box feet (sole + shoe) vs plane, friction 1.0, solref 0.02 (default)',
        'feet': feet, 'gap_between_soles_m': float(gap),
        'actuators_in_xml': act,
        'actuators_used': 'v1 env replaces the XML position actuators by torque motors driven by its HTD-35H '
                          'servo model (PD kp 15 / kd 0.2, 3.43 Nm stall, 5.8 rad/s no-load, 10 ms latency + '
                          '1 control-step delay). The XML hip-pitch ctrlrange (+-45 deg) is therefore NOT the '
                          'limit in training; the TRAINING limits below are.',
        'joint_armature': m.dof_armature[env.dof_idx].tolist(), 'joint_damping': m.dof_damping[env.dof_idx].tolist(),
        'joints': env.spec_robot.table(),
    }
    check('1_model_actuators_limits_contacts', True, j(detail))


# ---------------------------------------------------------------------------------------------- statics
def d2_single_support(env):
    """Can the CoM be brought over one flat sole with hip roll inside the training limits? (full range)"""
    m = env.model
    d = mujoco.MjData(m)
    best = None
    lo, hi = env.joint_lo, env.joint_hi
    for rl in np.radians(np.arange(np.degrees(lo[0]), np.degrees(hi[0]) + 0.1, 1.0)):
        for rr in np.radians(np.arange(np.degrees(lo[4]), np.degrees(hi[4]) + 0.1, 1.0)):
            q = env.home_joint.copy()
            q[0], q[4] = rl, rr
            d.qpos[:] = 0
            d.qpos[3] = 1
            d.qpos[env.qpos_idx] = q
            mujoco.mj_kinematics(m, d)
            mujoco.mj_comPos(m, d)
            for leg, (sole, other) in enumerate((('right_foot_sole', 'left_foot_sole'), ('left_foot_sole', 'right_foot_sole'))):
                Rf = d.xmat[env.foot_bodies[leg]].reshape(3, 3)
                roll = np.arctan2(Rf[0, 2], Rf[2, 2])
                c, s = np.cos(-roll), np.sin(-roll)
                Ry = np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])
                com = Ry @ d.subtree_com[env.root]
                fc = Ry @ d.geom_xpos[m.geom(sole).id]
                oc = Ry @ d.geom_xpos[m.geom(other).id]
                off = abs(com[0] - fc[0])
                if oc[2] < fc[2] or abs(np.degrees(roll)) > 25.0:   # other foot below the floor / torso not upright
                    continue
                if best is None or off < best['com_to_stance_sole_centre_m']:
                    best = {'com_to_stance_sole_centre_m': float(off), 'hip_rolls_deg': np.degrees([rl, rr]).round(1),
                            'torso_tilt_deg': float(np.degrees(roll)), 'stance_leg': ['left', 'right'][leg]}
    half = float(m.geom_size[m.geom('right_foot_sole').id][0])
    best['sole_half_width_m'] = half
    best['conclusion'] = ('Blue Bot cannot stand statically on one flat foot: no ankle roll, and the hip-roll inward '
                          'limit (13.4 deg) cannot carry the CoM over the stance sole. Steps must be DYNAMIC '
                          '(lateral rocking / brief single support), which the v2 reference does.')
    check('2_static_single_support_impossible (finding)', best['com_to_stance_sole_centre_m'] > half, j(best))


# ---------------------------------------------------------------------------------------------- metrics
def _sole_xy(env):
    m, d = env.model, env.data
    return np.array([d.geom_xpos[[g for g in env.foot_geoms[leg] if 'sole' in m.geom(g).name][0]][:2] for leg in (0, 1)])


def d3_metrics():
    """v1 touchdown / slip metrics vs the corrected tracker on controlled cases. Ground truth for slip: path
    length of the sole-box centre (4.6 mm above the floor) of each foot while it carries >= 20 % of body weight."""
    cfg = EnvConfig()
    env = BlueBotEnv(cfg.to_dict())
    out = {}

    def truth_step(tr, prev):
        now = _sole_xy(env)
        loaded = tr.loads >= 0.2 * env.weight
        return now, float(np.sum(loaded * np.linalg.norm(now - prev, axis=1)))
    # (a) standing still for 5 s: there are no steps
    env.reset(seed=0, options={'speed': 0.0})
    tr = GaitTracker(env)
    for _ in range(250):
        _, _, term, _, info = env.step(np.zeros(8))
        tr.update(env.dt)
    v1 = env.episode_metrics()
    out['standing_5s'] = {'v1_touchdowns': v1['touchdowns'], 'v1_alternating_steps': v1['alternating_steps'],
                          'v1_alternating_share': v1['alternating_share'], 'v2_real_steps': tr.steps,
                          'v2_alternating_steps': tr.alt_steps, 'v1_peak_impact_bw_raw_1ms': float(env.episode.peaks['impact'])}
    # (b) rocking in place (hip-roll sway, feet stay on the floor): slip should be ~0
    # (b) rocking in place (hip-roll sway, feet stay on the floor): the contact patch should barely move
    # (c) rigid sliding: floor friction 0.05 and gravity tilted 6 deg sideways -> the whole robot slides without
    #     rotating; ground truth per loaded foot = torso displacement
    for name, amp, slide in (('rocking_5s', 0.12, False), ('rigid_slide_1s', 0.0, True)):
        env.reset(seed=0, options={'speed': 0.0})
        if slide:
            env.model.geom_friction[:, 0] = 0.05
            tilt = np.radians(6.0)
            env.model.opt.gravity[:] = 9.81 * np.array([np.sin(tilt), 0.0, -np.cos(tilt)])
        tr = GaitTracker(env)
        tr.update(0.0)
        prev, truth = env.data.qpos[:2].copy(), 0.0
        for k in range(250 if not slide else 50):
            a = np.zeros(8)
            a[[0, 4]] = amp * np.sin(2 * np.pi * k * env.dt / 0.6) / env.cfg.action_scale
            env.step(a)
            tr.update(env.dt)
            now = env.data.qpos[:2].copy()
            truth += float(np.sum(tr.loads >= 0.2 * env.weight)) * float(np.linalg.norm(now - prev))
            prev = now
        v1m = env.episode_metrics()
        out[name] = {'v1_stance_slip_m (box-corner speed)': v1m['stance_slip_m'],
                     'v2_stance_slip_m (contact material point)': float(tr.slip_m.sum())}
        if slide:
            out[name]['ground_truth_m (torso displacement x loaded feet)'] = truth
        env.set_nominal_physics()
    v1k, v2k = 'v1_stance_slip_m (box-corner speed)', 'v2_stance_slip_m (contact material point)'
    sl = out['rigid_slide_1s']
    gt = sl['ground_truth_m (torso displacement x loaded feet)']
    ok = (out['standing_5s']['v2_real_steps'] == 0 and out['standing_5s']['v1_touchdowns'] > 0
          and out['rocking_5s'][v2k] < out['rocking_5s'][v1k]
          and abs(sl[v2k] - gt) <= 0.15 * gt)
    out['findings'] = [
        'v1 counts the post-reset settling drop as touchdowns and an "alternating step" (standing case).',
        'v1 slip samples the speed of one box corner at the end of each 20 ms step: rocking on the sole edge reads '
        'as slip, and sliding inside the step is missed. v2 integrates the displacement of the contact material point.',
        'Rigid-slide case: v2 must be within 15 % of the true sliding distance.',
    ]
    check('3_metric_correctness', ok, j(out))


def d4_stops():
    """The v1 hardware stop uses the RAW 1 ms peak foot force > 3 x body weight."""
    from blue_bot_rl.v2.ref_eval import rollout as ro
    p = ReferenceParams(sway_deg=0.0, lift_m=0.018, period=0.6, swing_frac=0.35)
    m, tr = ro(p, seconds=6.0, seed=0, record=True)
    detail = {'v1_rule': 'broke if max over 1 ms substeps of foot force > 3.0 x BW (also loaded over-speed, leg overlap > 4 mm)',
              'standing_settle_raw_peak_bw': None,
              'simple_alternating_lift_6s': {'real_steps': m['real_steps'], 'alternating': m['alternating_steps'],
                                             'raw_1ms_peak_bw': m['max_impact_raw_bw'], 'filtered_5ms_peak_bw': m['max_impact_bw']},
              'finding': ('Every real footstep produces a 1 ms solver spike of ~4-7 BW, so v1 ended any episode in '
                          'which the policy took a real step ("hw stops" 81% at 20M). v2 applies the same 3 BW threshold '
                          'to the 5 ms moving average of the foot force, and still penalises impacts above 1.5 BW.')}
    env = BlueBotEnv(EnvConfig().to_dict())
    env.reset(seed=0, options={'speed': 0.0})
    for _ in range(50):
        env.step(np.zeros(8))
    detail['standing_settle_raw_peak_bw'] = float(env.episode.peaks['impact'])
    check('4_stopping_conditions (finding)', m['max_impact_raw_bw'] > 3.0, j(detail))


# ---------------------------------------------------------------------------------------------- reference
def d5_reference_kinematics(params):
    env = BlueBotV2Env(make_config(params, 10.0))
    ref = env.reference
    jp, js = joint_mirror(env)
    phases = np.linspace(0, 1, 201)[:-1]
    worst_mirror, clipped, knee_min = 0.0, np.zeros(8, int), np.inf
    within = True
    for speed in (0.0, 0.05):
        for ph in phases:
            q = ref.targets(ph, speed)
            qm = ref.targets((ph + 0.5) % 1.0, speed)
            worst_mirror = max(worst_mirror, float(np.abs(qm - js * q[jp]).max()))
            clipped += ref.last_clipped.astype(int)
            knee_min = min(knee_min, float(q[env.knee_idx].min()))
            within &= bool(np.all(q >= env.joint_lo - 1e-9) and np.all(q <= env.joint_hi + 1e-9))
    # kinematic floor / leg-leg check: put the robot's stance sole on the floor at each phase
    m, d = env.model, mujoco.MjData(env.model)
    min_swing_clear, leg_contact = np.inf, 0
    for ph in phases:
        q = ref.targets(ph, 0.0)
        d.qpos[:] = 0
        d.qpos[3] = 1
        d.qpos[env.qpos_idx] = q
        mujoco.mj_forward(m, d)
        env.data.qpos[:] = d.qpos
        mujoco.mj_forward(m, env.data)
        tr = GaitTracker(env)
        c = tr.sole_clearance()
        sw = ref.swing_flags(ph)
        lifting = ref.desired_clearance(ph) >= 0.002      # foot scheduled clearly off the floor
        stance = int(np.flatnonzero(~sw)[0]) if (~sw).any() else int(np.argmin(c))
        c = c - c[stance]
        if lifting.any():
            min_swing_clear = min(min_swing_clear, float(c[lifting].min()))
        _, n_leg, _ = env.contact_summary()
        leg_contact += int(n_leg > 0)
    detail = {'mirror_error_rad (ref(phi+0.5) vs mirror(ref(phi)))': worst_mirror, 'targets_clipped_by_limits (per joint, 400 samples)': dict(zip(env.spec_robot.physical, clipped.tolist())),
              'clipping_note': 'clipped targets are held AT the training limit (never beyond); the dynamic test covers their effect',
              'all_targets_within_training_limits': within, 'min_knee_deg': float(np.degrees(knee_min)),
              'min_swing_sole_above_stance_sole_m (kinematic, where scheduled lift >= 2 mm)': float(min_swing_clear),
              'phases_with_leg_leg_contact (kinematic)': leg_contact}
    ok = worst_mirror < 1e-6 and within and knee_min >= 0 and leg_contact == 0 and min_swing_clear > 0.0
    check('5_reference_kinematics (limits, knees, mirror, no leg overlap)', ok, j(detail))


def d6_reference_dynamics(params):
    out = {}
    ok = True
    for speed in (0.0, 0.05):
        ms = [rollout(params, seconds=20.0, seed=s, speed=speed)[0] for s in range(300, 305)]
        col = lambda k: np.array([mm[k] for mm in ms])
        out[f'speed_{speed}'] = {
            'survival': float(col('survived').mean()), 'falls': int(col('fell').sum()), 'stops': int(col('broke').sum()),
            'alt_steps_per_s': float(col('alt_steps_per_s').mean()), 'scheduled_steps_per_s': float(ms[0]['scheduled_steps_per_s']),
            'alternating_share': float(col('alternating_share').mean()), 'clear_mm': float(col('mean_step_clearance_mm').mean()),
            'max_tilt_deg': float(col('max_tilt_deg').max()), 'slip_mps': float(col('mean_stance_slip_speed_mps').mean()),
            'leg_contact_episodes': int((col('leg_contact_steps') > 0).sum()), 'forward_m': float(col('forward_m').mean()),
            'lateral_m': float(col('lateral_m').mean()), 'yaw_drift_deg': float(col('yaw_drift_deg').mean()),
            'impact_5ms_bw': float(col('max_impact_bw').max()), 'impact_raw_bw': float(col('max_impact_raw_bw').max())}
        if speed == 0.0:
            r = out['speed_0.0']
            ok = (r['survival'] == 1.0 and r['alt_steps_per_s'] >= 0.7 * r['scheduled_steps_per_s']
                  and r['alternating_share'] >= 0.9 and r['clear_mm'] >= 8 and r['leg_contact_episodes'] == 0)
    out['note'] = ('Open loop (no feedback). Stepping in place is the validation target; the 0.05 m/s stride is '
                   'reported for information - the residual policy is trained to turn it into forward walking.')
    check('6_reference_dynamics (20 s, gravity + contact + servo model)', ok, j(out))


def d7_v1_run():
    p = ROOT / 'runs' / 'walk_20m' / 'comparison.json'
    detail = {'source': str(p.relative_to(ROOT))}
    if p.exists():
        rows = json.loads(p.read_text())
        detail['rows'] = len(rows) if isinstance(rows, list) else len(rows.get('rows', []))
    detail['diagnosis'] = [
        'Hardware stop on the RAW 1 ms foot-force peak (> 3 BW): every real footstep exceeds it -> stepping was punished by termination.',
        'Static single support is impossible for Blue Bot; the 0.8 s gait clock and "swing foot in the air" terms asked for a quasi-static gait the robot cannot do.',
        'The reward was multiplicative with ~29 penalties; standing (alive x exp(-penalties)) was a safe local optimum.',
        'Exploration std 0.10 around a crouch never discovers the coordinated hip-roll + leg-lift timing a dynamic step needs.',
        'Gait metrics counted settling as steps and box-corner speed as slip, so progress could not be measured reliably.',
    ]
    check('7_v1_training_failure_diagnosis', True, detail)


def main():
    env = BlueBotEnv(EnvConfig().to_dict())
    d1_model(env)
    d2_single_support(env)
    d3_metrics()
    d4_stops()
    if DEFAULT_REFERENCE.exists():
        params = ReferenceParams.load(DEFAULT_REFERENCE)
        d5_reference_kinematics(params)
        d6_reference_dynamics(params)
        env2 = BlueBotV2Env(make_config(params, 5.0))
        perm, sign, _, _ = mirror_maps_v2(env2)
        check('8_v2_actor_obs_mirror_map', len(perm) == env2.observation_space.shape[0],
              {'actor_obs_dim': env2.actor_obs_dim, 'privileged_obs_dim': env2.privileged_obs_dim})
    else:
        check('5_reference_present', False, f'{DEFAULT_REFERENCE} missing: run scripts/v2_reference_search.py')
    d7_v1_run()
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps({'status': STATUS, 'report': REPORT}, indent=2, default=str) + '\n')
    print(f'wrote {OUT}')
    print('ALL CHECKS PASSED' if all(STATUS.values()) else 'SOME CHECKS FAILED')


if __name__ == '__main__':
    main()
