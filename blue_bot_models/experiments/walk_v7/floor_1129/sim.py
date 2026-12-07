"""Goal V2 replay in the 1.806 kg simulator (EVALUATION ONLY), Pi floor profile: 0 -> 0.025 m/s at 0.010 m/s^2, robot start
(servos hold home 1.0 s, gait phase 0, no kick). t = 0 at the first policy tick, as the Pi's first walking tick.

Two kinds of episode:
  ensemble   V06-B3-A's randomized environment (V7_BASE seeds x {v7_shell, v7_cad}, the same 96 episodes as results/baseline)
  matched    nominal physics (no randomization) at 1.806 kg (v7_shell), with
               - the floor tilted (gravity direction rotated) so the simulated IMU's start pitch/roll equal the robot's measured start
               - the joints placed at the robot's measured start angles before the 1 s servo-held settle (the servos then hold home,
                 as on the Pi)
Recorded at every physics step (sim timestep): IMU-style pitch/roll (from gravity in the robot frame, as on the Pi), robot-frame gyro,
true joint angles; at every policy tick: the commanded targets, the policy's (delayed) joint feedback, foot loads and clearances.
"""
import json
import math
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / 'v7'))
import common as CM  # noqa: E402
import v7_eval as VE  # noqa: E402

PI = VE.PROFILES['pi']


def _patch_matched(e, grav_world, q_start_deg, fric=1.0):
    """nominal physics with tilted gravity; joints at the measured start angles before the settle."""
    orig_nom, orig_ground = e.set_nominal_physics, e.ground

    def nom():
        orig_nom()
        e.model.opt.gravity[:] = grav_world
        e.model.geom_friction[:, 0] *= fric

    def ground():
        if q_start_deg is not None:
            import mujoco
            e.data.qpos[e.qpos_idx] = e.home_joint + np.radians(q_start_deg) + e.servo.joint_offset
            e.data.qvel[:] = 0.0
            mujoco.mj_forward(e.model, e.data)
        return orig_ground()
    e.set_nominal_physics, e.ground = nom, ground
    return lambda: (setattr(e, 'set_nominal_physics', orig_nom), setattr(e, 'ground', orig_ground))


def episode(task):
    """task: kind ('ensemble'|'matched'), placement, kg, seed, [grav_world, q_start_deg] -> dict of traces."""
    import mujoco
    env = VE._env()
    e = env.env
    env.set_eval(task['placement'], task['kg'], PI['v'], PI['accel'], PI['seconds'])
    undo = None
    if task['kind'] == 'matched':
        e.cfg.randomization.enabled = False
        undo = _patch_matched(e, np.asarray(task['grav_world'], float), task.get('q_start_deg'), task.get('fric', 1.0))
    _, (model, vn) = VE._policy('GoalV2')
    fine = []
    orig_step = mujoco.mj_step

    def step_rec(m, d, *a):
        orig_step(m, d, *a)
        if m is e.model:
            fine.append((float(d.time), e.gravity_robot().copy(), e.gyro_robot().copy(), (d.qpos[e.qpos_idx] - e.servo.joint_offset).copy()))
    try:
        env.reset(seed=int(task['seed']))
        t0 = float(e.data.time)
        g0 = e.gravity_robot().copy()
        q0 = np.degrees(e.data.qpos[e.qpos_idx] - e.servo.joint_offset - e.home_joint)
        raw = e.observe()
        mujoco.mj_step = step_rec
        fine.append((t0, g0, e.gyro_robot().copy(), (e.data.qpos[e.qpos_idx] - e.servo.joint_offset).copy()))
        tick = {k: [] for k in ('t', 'q_cmd', 'q_fb', 'load_l', 'load_r', 'clear_l', 'clear_r', 'phase', 'cmd_mps')}
        stop, stop_t = None, None
        while True:
            t_cmd = float(e.data.time) - t0
            act = model.predict(vn.normalize_obs(raw[None]), deterministic=True)[0][0]
            raw, _, term, trunc, info = e.step(act)
            pts, _ = e.soles()
            loads = np.asarray(e.tracker.loads, float) / e.weight
            for k, v in (('t', t_cmd), ('q_cmd', np.degrees(np.asarray(e.episode.target_buf[-1], float))),
                         ('q_fb', np.degrees(np.asarray(getattr(e, 'fb_q', e.data.qpos[e.qpos_idx]), float))),
                         ('load_l', loads[0]), ('load_r', loads[1]), ('clear_l', 1000 * pts[0, 2]), ('clear_r', 1000 * pts[1, 2]),
                         ('phase', float(e.command.phase)), ('cmd_mps', float(e.command.vec[0]))):
                tick[k].append(v)
            if term:
                mm = info.get('episode_metrics', {})
                stop = next((k for k in ('tilt', 'gyro', 'heading') if mm.get(f'stop_{k}')), '') or 'fell/term'
                stop_t = float(e.data.time) - t0
                break
            if trunc or float(e.data.time) - t0 >= 1.5:
                break
    finally:
        mujoco.mj_step = orig_step
        if undo:
            undo()
            e.cfg.randomization.enabled = True
    tf = np.array([f[0] - t0 for f in fine])
    gf = np.array([f[1] for f in fine])
    out = {'task': {k: (v.tolist() if isinstance(v, np.ndarray) else v) for k, v in task.items()},
           'mass_kg': float(e.model.body_mass[1:].sum()), 'gravity_world': e.model.opt.gravity.tolist(),
           'start_grav_robot': g0.tolist(), 'start_q_minus_home_deg': q0.round(2).tolist(), 'stop': stop, 'stop_t': stop_t,
           'fine': {'t': tf.tolist(), 'pitch': np.degrees(np.arctan2(gf[:, 0], -gf[:, 2])).tolist(),
                    'roll': np.degrees(np.arctan2(-gf[:, 1], -gf[:, 2])).tolist(),
                    'tilt': np.degrees(np.arccos(np.clip(-gf[:, 2], -1, 1))).tolist(),
                    'gyro': np.array([f[2] for f in fine]).tolist(), 'q': np.degrees(np.array([f[3] for f in fine])).tolist()},
           'tick': {k: np.asarray(v).tolist() for k, v in tick.items()}}
    return out


def matched_gravity(pitch_deg, roll_deg, q_start_deg, iters=4):
    """world gravity direction that makes the simulated IMU read (pitch, roll) at t = 0 after the settle (nominal physics)."""
    g = 9.81
    ax, ay = 0.0, 0.0                 # world tilt angles (about world y, about world x)
    res = None
    for _ in range(iters):
        gw = g * np.array([math.sin(ax), -math.sin(ay) * math.cos(ax), -math.cos(ax) * math.cos(ay)])
        res = episode_start(gw, q_start_deg)
        p, r = res
        dp, dr = pitch_deg - p, roll_deg - r
        J = _jac(gw, q_start_deg, (p, r))
        d = np.linalg.solve(J, [dp, dr])
        ax, ay = ax + math.radians(d[0]), ay + math.radians(d[1])
    gw = g * np.array([math.sin(ax), -math.sin(ay) * math.cos(ax), -math.cos(ax) * math.cos(ay)])
    return gw, episode_start(gw, q_start_deg)


_JC = {}


def _jac(gw, q, pr0, h=0.5):
    if 'J' in _JC:
        return _JC['J']
    J = np.zeros((2, 2))
    g = 9.81
    for i in range(2):
        ax, ay = [math.radians(h) if i == 0 else 0.0, math.radians(h) if i == 1 else 0.0]
        base = np.array([math.asin(gw[0] / g), 0.0])
        g2 = gw / g
        axb, ayb = math.asin(g2[0]), math.asin(-g2[1] / math.cos(math.asin(g2[0])))
        axn, ayn = axb + ax, ayb + ay
        gn = g * np.array([math.sin(axn), -math.sin(ayn) * math.cos(axn), -math.cos(axn) * math.cos(ayn)])
        p, r = episode_start(gn, q)
        J[:, i] = [(p - pr0[0]) / h, (r - pr0[1]) / h]
        del base
    _JC['J'] = J
    return J


def episode_start(gw, q_start_deg):
    env = VE._env()
    e = env.env
    env.set_eval('v7_shell', CM.EVAL_KG, PI['v'], PI['accel'], PI['seconds'])
    e.cfg.randomization.enabled = False
    undo = _patch_matched(e, gw, q_start_deg)
    try:
        env.reset(seed=0)
        gi = e.gravity_robot()
    finally:
        undo()
        e.cfg.randomization.enabled = True
    return math.degrees(math.atan2(gi[0], -gi[2])), math.degrees(math.atan2(-gi[1], -gi[2]))
