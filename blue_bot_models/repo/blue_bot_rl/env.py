"""Gymnasium environment: Blue Bot (8 x HTD-35H biped) walking on command in MuJoCo. SIMULATION ONLY.

Adapted from "Juan learns to walk" (biped_rl/tasks/locomotion/env.py and mdp/), Copyright 2026 Isaac
Velez Aguirre, Apache-2.0. Same structure: a hobby-servo model (PD + linear torque-speed curve + delay +
gear slack + zero error) at physics rate, 50 Hz policy, filtered position-offset actions, an actor
observation of sensor history only, privileged critic inputs, domain randomization and curricula.
Blue Bot changes: robot frame (forward -Y, left +X in the model), physical joint order mapped onto the
MJCF's swapped left/right names, symmetric verified training limits, inter-leg collision detection,
speed-relative tracking with a stepping gate (rewards.py), a nominal servo delay.

No hardware, serial or dashboard code is imported or used.
"""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
from types import SimpleNamespace

import gymnasium as gym
import mujoco
import numpy as np
from gymnasium import spaces

from blue_bot_rl import robot as R
from blue_bot_rl import rewards
from blue_bot_rl.config import EnvConfig

BOX_CORNERS = np.array([[x, y, z] for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)], float)


@dataclass
class ServoState:
    stall: np.ndarray = None
    speed: np.ndarray = None
    kp: np.ndarray = None
    kd: np.ndarray = None
    latency_steps: int = 0
    action_delay: int = 0
    obs_delay: int = 0
    backlash: np.ndarray = None
    joint_offset: np.ndarray = None


@dataclass
class DomainState:
    friction_scale: float = 1.0
    imu_tilt: np.ndarray = None
    gyro_bias: np.ndarray = None
    vibration: tuple = None


@dataclass
class CommandState:
    vec: np.ndarray = field(default_factory=lambda: np.zeros(3))
    standing: bool = False
    fixed: bool = False
    next_resample: float = np.inf
    max_forward: float = -np.inf
    phase: float = 0.0
    heading0: float = 0.0
    heading_target: float = 0.0
    start_xy: np.ndarray = None
    ref_xy: np.ndarray = None

    @property
    def forward(self):
        return float(self.vec[0])


@dataclass
class CurriculumState:
    speed_max: float
    difficulty: float
    push_level: np.ndarray
    push_tally: np.ndarray = field(default_factory=lambda: np.zeros((8, 2)))
    episode_tally: np.ndarray = field(default_factory=lambda: np.zeros(2))
    pending_push: tuple = None


@dataclass
class EpisodeState:
    target: np.ndarray
    filtered: np.ndarray
    target_buf: deque
    sensor_buf: deque
    action_buf: deque
    last_qvel: np.ndarray
    clearance: np.ndarray
    q_hist: deque
    td_hist: deque
    next_push: float
    t: float = 0.0
    steps: int = 0
    speed_err_sum: float = 0.0
    peaks: dict = field(default_factory=lambda: {'torque': 0.0, 'speed': 0.0, 'impact': 0.0})
    last_action: np.ndarray = None
    last_action2: np.ndarray = None
    contact: np.ndarray = field(default_factory=lambda: np.ones(2))
    qd_sign: np.ndarray = None
    last_push: float = -np.inf
    last_push_vec: np.ndarray = None
    td_step: list = field(default_factory=lambda: [None, None])
    stride_est: int = None
    gyro_filtered: np.ndarray = None
    last_air_t: np.ndarray = field(default_factory=lambda: np.full(2, -np.inf))
    td_legs: deque = field(default_factory=lambda: deque(maxlen=2))
    leg_contacts_total: int = 0
    # whole-episode statistics (reported in info['episode_metrics'] when the episode ends)
    td_count: int = 0
    td_alternating: int = 0
    last_td_leg: int = -1
    stance_slip_m: float = 0.0
    leg_contact_steps: int = 0
    leg_depth_max: float = 0.0
    clipped_count: int = 0
    knee_min: float = np.inf
    swing_peak: np.ndarray = field(default_factory=lambda: np.zeros(2))   # current swing's highest sole clearance
    swing_peaks: list = field(default_factory=list)                        # one entry per completed swing


class BlueBotEnv(gym.Env):
    metadata = {'render_modes': [], 'render_fps': 50}

    def __init__(self, config=None):
        if isinstance(config, dict):
            config = EnvConfig.from_dict(config)
        self.cfg = cfg = config or EnvConfig()
        self.spec_robot = R.BlueBotSpec(cfg.robot.calibration_path or None)
        path = R.PROJECT / cfg.robot.model_path
        self.model = m = mujoco.MjModel.from_xml_path(str(path))
        self.data = mujoco.MjData(m)
        self.frame_skip = round(1.0 / (cfg.control_hz * m.opt.timestep))
        self.dt = self.frame_skip * m.opt.timestep
        self.nu = 8
        self._vel6 = np.zeros(6)
        self._index_model()
        self.servo, self.domain = ServoState(), DomainState()
        self.set_nominal_physics()
        rc = cfg.randomization
        self.curriculum = CurriculumState(speed_max=cfg.command.speed_range[1],
                                          difficulty=rc.difficulty_start if rc.physics_curriculum else 1.0,
                                          push_level=np.full(8, rc.push_start))
        self.command = CommandState()
        self.actor_obs_dim = actor_dim(cfg, self.nu)
        self.privileged_obs_dim = privileged_dim(self.nu)
        self.action_space = spaces.Box(-1.0, 1.0, shape=(self.nu,), dtype=np.float32)
        self.observation_space = spaces.Box(-np.inf, np.inf, dtype=np.float64,
                                            shape=(self.actor_obs_dim + self.privileged_obs_dim,))
        self._max_steps = int(cfg.episode_seconds / self.dt)
        self.episode = None

    # ------------------------------------------------------------------ setup
    def _index_model(self):
        m, sp = self.model, self.spec_robot
        if m.jnt_type[0] != mujoco.mjtJoint.mjJNT_FREE:
            raise ValueError('first joint must be the free root joint')
        self.joint_ids = np.array([m.joint(n).id for n in sp.mjcf])
        if self.cfg.robot.armature > 0:
            m.dof_armature[m.jnt_dofadr[self.joint_ids]] = self.cfg.robot.armature
        trn = m.actuator_trnid[:, 0]
        self.act_ids = np.array([int(np.flatnonzero(trn == j)[0]) for j in self.joint_ids])
        self.qpos_idx = m.jnt_qposadr[self.joint_ids]
        self.dof_idx = m.jnt_dofadr[self.joint_ids]
        self.joint_lo, self.joint_hi = sp.training_rad[:, 0].copy(), sp.training_rad[:, 1].copy()
        self.model_lo, self.model_hi = m.jnt_range[self.joint_ids].T.copy()
        # torque motors; the servo model lives in servo_torque()
        m.actuator_dyntype[:] = mujoco.mjtDyn.mjDYN_NONE
        m.actuator_gaintype[:] = mujoco.mjtGain.mjGAIN_FIXED
        m.actuator_gainprm[:] = 0.0
        m.actuator_gainprm[:, 0] = 1.0
        m.actuator_biastype[:] = mujoco.mjtBias.mjBIAS_NONE
        m.actuator_biasprm[:] = 0.0
        m.actuator_ctrllimited[:] = 0
        m.actuator_forcelimited[:] = 0
        self.root = m.body(R.ROOT_BODY).id
        self.foot_bodies = np.array([m.body(n).id for n in R.FOOT_BODIES])
        self.foot_geoms = [list(np.flatnonzero(m.geom_bodyid == b)) for b in self.foot_bodies]
        self.geom_foot = np.full(m.ngeom, -1)
        for leg, b in enumerate(self.foot_bodies):
            self.geom_foot[m.geom_bodyid == b] = leg
        self.geom_side = np.full(m.ngeom, -1)
        for side, root in enumerate(R.LEG_ROOTS):
            rid = m.body(root).id
            for g in range(m.ngeom):
                b = m.geom_bodyid[g]
                while b > 0 and b != rid:
                    b = m.body_parentid[b]
                if b == rid:
                    self.geom_side[g] = side
        self.geom_is_world = m.geom_bodyid == 0
        names = sp.physical
        self.knee_idx = [names.index(n) for n in R.KNEE_JOINTS]
        self.hip_roll_idx = [names.index(n) for n in R.HIP_ROLL_JOINTS]
        self.mirror_l = np.array([a for a, _, _ in sp.mirror])
        self.mirror_r = np.array([b for _, b, _ in sp.mirror])
        self.mirror_sign = np.array([s for _, _, s in sp.mirror], float)
        self.home_key = m.key('home').id
        self.reset_to_home()
        self.home_joint = self.data.qpos[self.qpos_idx].copy()
        if not np.allclose(self.home_joint, sp.home_rad, atol=1e-6):
            raise ValueError('home keyframe does not match the robot spec home pose')
        self.home_height = self.com_height()
        self.home_sole_z = self.soles()[0][:, 2].copy()
        self.roll_out_sign = self._hip_roll_outward_signs()
        self.weight = m.body_subtreemass[self.root] * -m.opt.gravity[2]
        self.nominal = {'mass': m.body_mass.copy(), 'inertia': m.body_inertia.copy(), 'ipos': m.body_ipos.copy(),
                        'friction': m.geom_friction.copy(), 'armature': m.dof_armature.copy(),
                        'frictionloss': m.dof_frictionloss.copy(), 'gravity': m.opt.gravity.copy()}

    def reset_to_home(self):
        mujoco.mj_resetDataKeyframe(self.model, self.data, self.home_key)
        mujoco.mj_forward(self.model, self.data)

    def _hip_roll_outward_signs(self):
        """+1 if positive roll swings that leg outward (measured on the model, robot frame)."""
        m, d = self.model, mujoco.MjData(self.model)
        signs = []
        for idx in self.hip_roll_idx:
            spread = []
            for delta in (0.0, 0.05):
                d.qpos[:] = self.data.qpos
                d.qpos[self.qpos_idx[idx]] += delta
                mujoco.mj_kinematics(m, d)
                Rr = d.xmat[self.root].reshape(3, 3) @ R.BODY_FROM_ROBOT
                feet_y = (d.xpos[self.foot_bodies] - d.xpos[self.root]) @ Rr[:, 1]
                spread.append(np.abs(feet_y).sum())
            signs.append(1.0 if spread[1] > spread[0] else -1.0)
        return np.array(signs)

    # ------------------------------------------------------------------ geometry and sensing
    def root_rot(self):
        """World <- ROBOT frame (x forward, y left, z up)."""
        return self.data.xmat[self.root].reshape(3, 3) @ R.BODY_FROM_ROBOT

    def yaw(self):
        f = self.root_rot()[:, 0]
        return float(np.arctan2(f[1], f[0]))

    def com_height(self):
        return float(self.data.subtree_com[self.root][2])

    def gravity_robot(self):
        g = self.model.opt.gravity
        return self.root_rot().T @ (g / np.linalg.norm(g))

    def gyro_robot(self):
        return R.BODY_FROM_ROBOT.T @ self.data.qvel[3:6]   # free-joint angular velocity is in the body frame

    def body_velocity_robot(self):
        return self.root_rot().T @ self.data.qvel[0:3]

    def _geom_lowest_point(self, g):
        d, m = self.data, self.model
        pts = d.geom_xpos[g] + (BOX_CORNERS * m.geom_size[g]) @ d.geom_xmat[g].reshape(3, 3).T
        return pts[np.argmin(pts[:, 2])]

    def soles(self):
        m, d = self.model, self.data
        pts, vel = np.empty((2, 3)), np.empty((2, 3))
        for leg, bid in enumerate(self.foot_bodies):
            p = min((self._geom_lowest_point(g) for g in self.foot_geoms[leg]), key=lambda c: c[2])
            mujoco.mj_objectVelocity(m, d, mujoco.mjtObj.mjOBJ_XBODY, bid, self._vel6, 0)
            vel[leg] = self._vel6[3:] + np.cross(self._vel6[:3], p - d.xpos[bid])
            pts[leg] = p
        return pts, vel

    def foot_forces(self):
        mujoco.mj_rnePostConstraint(self.model, self.data)
        return self.data.cfrc_ext[self.foot_bodies, 5]

    def contact_summary(self):
        """(anything but a foot touches the ground, leg-leg contacts, deepest leg-leg penetration m)."""
        d = self.data
        if d.ncon == 0:
            return False, 0, 0.0
        g1, g2 = d.contact.geom[: d.ncon].T
        w1, w2 = self.geom_is_world[g1], self.geom_is_world[g2]
        bad = bool(np.any((w1 ^ w2) & (self.geom_foot[np.where(w1, g2, g1)] < 0)))
        s1, s2 = self.geom_side[g1], self.geom_side[g2]
        legs = (s1 >= 0) & (s2 >= 0) & (s1 != s2)
        n = int(legs.sum())
        depth = float(max(0.0, -d.contact.dist[: d.ncon][legs].min())) if n else 0.0
        return bad, n, depth

    def ground(self):
        self.data.qpos[2] -= self.soles()[0][:, 2].min() - self.home_sole_z.min()
        mujoco.mj_forward(self.model, self.data)

    # ------------------------------------------------------------------ servo model
    def servo_torque(self, target, slack, inv_speed):
        d, sv = self.data, self.servo
        qd = d.qvel[self.dof_idx]
        err = target + sv.joint_offset - d.qpos[self.qpos_idx]
        if slack is not None:
            err = np.sign(err) * np.maximum(np.abs(err) - slack, 0.0)
        tau = sv.kp * err - sv.kd * qd
        s = qd * inv_speed
        upper = sv.stall * np.minimum(np.maximum(1.0 - s, 0.0), 1.0)
        lower = -sv.stall * np.minimum(np.maximum(1.0 + s, 0.0), 1.0)
        return qd, tau, np.minimum(np.maximum(tau, lower), upper)

    def _actuate(self, action):
        cfg, m, d, sv, ep = self.cfg, self.model, self.data, self.servo, self.episode
        a = cfg.action_filter
        ep.filtered = a * action + (1 - a) * ep.filtered
        raw_target = self.home_joint + cfg.action_scale * ep.filtered
        new_target = np.clip(raw_target, self.joint_lo, self.joint_hi)
        clipped = raw_target != new_target
        ep.target_buf.append(new_target)
        new_target = ep.target_buf[-1 - min(sv.action_delay, len(ep.target_buf) - 1)]
        w = cfg.rewards
        slack = sv.backlash if sv.backlash.any() else None
        stall, inv_speed = sv.stall, 1.0 / sv.speed
        loaded_overspeed = False
        peak_force, tau_sq, power, saturated = np.zeros(2), np.zeros(self.nu), np.zeros(self.nu), 0
        overload, overspeed, peak_tau, speed_sq = (np.zeros(self.nu) for _ in range(4))
        peak_speed_ratio = 0.0
        xy_before = d.qpos[0:2].copy()
        for k in range(self.frame_skip):
            if k == sv.latency_steps:
                ep.target = new_target
            qd, tau, tau_c = self.servo_torque(ep.target, slack, inv_speed)
            saturated += np.count_nonzero(tau != tau_c)
            tau_sq += tau_c * tau_c
            power += np.abs(tau_c * qd)
            overload += np.square(np.maximum(np.abs(tau_c) - 0.8 * stall, 0.0) / stall)
            speed_ratio = np.abs(qd) * inv_speed
            speed_sq += speed_ratio * speed_ratio
            overspeed += np.maximum(speed_ratio - 1.0, 0.0)
            peak_speed_ratio = max(peak_speed_ratio, speed_ratio.max())
            loaded_overspeed |= bool(np.any((speed_ratio > w.break_joint_speed)
                                            & (np.abs(tau_c) > w.break_requires_load * stall)))
            peak_tau = np.maximum(peak_tau, np.abs(tau_c))
            d.ctrl[self.act_ids] = tau_c
            mujoco.mj_step(m, d)
            peak_force = np.maximum(peak_force, self.foot_forces())
        return SimpleNamespace(peak_force=peak_force, saturated=saturated, overload=overload, overspeed=overspeed,
                               peak_tau=peak_tau, peak_speed_ratio=peak_speed_ratio, clipped=clipped,
                               loaded_overspeed=loaded_overspeed, xy_before=xy_before, raw_target=raw_target,
                               speed_sq=speed_sq / self.frame_skip,
                               energy=power.sum() * m.opt.timestep, load=np.mean(tau_sq / stall ** 2))

    # ------------------------------------------------------------------ physics randomization
    def set_nominal_physics(self):
        m, n, r, sv = self.model, getattr(self, 'nominal', None), self.cfg.robot, self.servo
        if n is not None:
            m.body_mass[:], m.body_inertia[:], m.body_ipos[:] = n['mass'], n['inertia'], n['ipos']
            m.geom_friction[:] = n['friction']
            m.dof_armature[:], m.dof_frictionloss[:] = n['armature'], n['frictionloss']
            m.opt.gravity[:] = n['gravity']
        sv.stall = np.full(self.nu, r.stall_torque)
        sv.speed = np.full(self.nu, r.no_load_speed)
        sv.kp = np.full(self.nu, r.kp)
        sv.kd = np.full(self.nu, r.kd)
        sv.latency_steps = min(int(round(r.nominal_latency_s / m.opt.timestep)), self.frame_skip - 1)
        sv.action_delay = int(r.nominal_action_delay_steps)
        sv.obs_delay = 0
        sv.backlash = np.zeros(self.nu)
        sv.joint_offset = np.zeros(self.nu)
        self.domain.friction_scale = 1.0
        self.domain.imu_tilt = np.eye(3)
        self.domain.gyro_bias = np.zeros(3)
        self.domain.vibration = None

    def randomize_physics(self):
        m, n, c, rng, sv = self.model, self.nominal, self.cfg.randomization, self.np_random, self.servo
        nu, di, root = self.nu, self.dof_idx, self.root
        scale = rng.uniform(*c.mass_scale, size=m.nbody)
        m.body_mass[:] = n['mass'] * scale
        m.body_inertia[:] = n['inertia'] * scale[:, None]
        m.body_ipos[:] = n['ipos']
        m.body_ipos[root] = n['ipos'][root] + rng.uniform(-c.com_offset, c.com_offset, 3)
        self.domain.friction_scale = rng.uniform(*c.friction) / n['friction'][:, 0].max()
        m.geom_friction[:] = n['friction']
        m.geom_friction[:, 0] = n['friction'][:, 0] * self.domain.friction_scale
        m.dof_armature[:] = n['armature']
        m.dof_frictionloss[:] = n['frictionloss']
        m.dof_armature[di] = n['armature'][di] * rng.uniform(*c.armature_scale, size=nu)
        m.dof_frictionloss[di] = n['frictionloss'][di] * rng.uniform(*c.frictionloss_scale, size=nu)
        tilt, heading = np.deg2rad(rng.uniform(0, c.floor_tilt_deg)), rng.uniform(0, 2 * np.pi)
        g = np.linalg.norm(n['gravity'])
        m.opt.gravity[:] = g * np.array([np.sin(tilt) * np.cos(heading), np.sin(tilt) * np.sin(heading), -np.cos(tilt)])
        r = self.cfg.robot
        volt = rng.uniform(*c.servo_strength)
        sv.stall = r.stall_torque * volt * rng.uniform(0.95, 1.05, nu)
        sv.speed = r.no_load_speed * volt * rng.uniform(0.95, 1.05, nu)
        sv.kp = r.kp * rng.uniform(*c.kp_scale, size=nu)
        sv.kd = r.kd * rng.uniform(*c.kd_scale, size=nu)
        sv.latency_steps = min(int(rng.uniform(*c.latency) / m.opt.timestep), self.frame_skip - 1)
        k = self.curriculum.difficulty
        upto = lambda span: (span[0], span[0] + k * (span[1] - span[0]))
        extra = np.full(m.nbody, rng.uniform(*upto(c.total_mass_scale)))
        extra[root] *= rng.uniform(*upto(c.torso_mass_scale))
        m.body_mass[:] *= extra
        m.body_inertia[:] *= extra[:, None]
        lo, hi = upto(c.action_delay_steps)
        sv.action_delay = int(rng.integers(int(lo), int(round(hi)) + 1))
        lo, hi = upto(c.obs_delay_steps)
        sv.obs_delay = int(rng.integers(int(lo), int(round(hi)) + 1))
        sv.backlash = rng.uniform(*upto(c.backlash), size=nu)
        sv.joint_offset = rng.uniform(-k * c.joint_offset, k * c.joint_offset, nu)
        bias = k * c.imu_tilt_bias_deg
        roll, pitch = np.radians(rng.uniform(-bias, bias, 2))
        cr, sr, cp, sp = np.cos(roll), np.sin(roll), np.cos(pitch), np.sin(pitch)
        self.domain.imu_tilt = np.array([[1, 0, 0], [0, cr, -sr], [0, sr, cr]]) @ np.array([[cp, 0, sp], [0, 1, 0], [-sp, 0, cp]])
        self.domain.gyro_bias = rng.uniform(-k * c.gyro_bias, k * c.gyro_bias, 3)
        rms = rng.uniform(*upto(c.gyro_vibration))
        self.domain.vibration = (rms * np.array([0.4, 1.0, 0.4]), rng.uniform(*c.gyro_vibration_hz), rng.uniform(0, 2 * np.pi, 3))

    def vary_start_state(self):
        c, d, rng = self.cfg.randomization, self.data, self.np_random
        noise = d.qpos[self.qpos_idx] - self.home_joint
        d.qpos[self.qpos_idx] = np.clip(self.home_joint * rng.uniform(*c.reset_joint_scale, self.nu) + noise,
                                        self.joint_lo, self.joint_hi)
        d.qvel[0:2] += rng.uniform(-c.reset_lin_vel, c.reset_lin_vel, 2)
        d.qvel[3:6] += rng.uniform(-c.reset_ang_vel, c.reset_ang_vel, 3)
        mujoco.mj_forward(self.model, d)

    # ------------------------------------------------------------------ commands
    def gait_period(self):
        c, vec = self.cfg.command, self.command.vec
        frac = min(np.hypot(vec[0], vec[1]) / c.fast_speed, 1.0)
        return c.gait_period - (c.gait_period - c.gait_period_fast) * frac

    def phase(self):
        return self.command.phase % 1.0

    def heading_error(self):
        return (self.yaw() - self.command.heading_target + np.pi) % (2 * np.pi) - np.pi

    def lateral_offset(self):
        h = self.command.heading_target
        return float(np.array([-np.sin(h), np.cos(h)]) @ (self.data.qpos[0:2] - self.command.ref_xy))

    def _sample_command(self):
        c, rng, cmd = self.cfg.command, self.np_random, self.command
        cmd.standing = bool(rng.uniform() < c.stand_prob)
        shares = np.cumsum([c.turn_in_place_prob, c.backward_prob, c.sideways_prob])
        kind = int(np.searchsorted(shares, rng.uniform(), side='right')) if shares[-1] > 0 and not cmd.standing else 3
        if cmd.standing:
            cmd.vec = np.zeros(3)
        elif kind == 0:
            cmd.vec = np.array([0.0, 0.0, rng.uniform(*c.yaw_rate_range)])
        elif kind == 1:
            cmd.vec = np.array([-rng.uniform(0.0, c.backward_speed), 0.0, 0.0])
        elif kind == 2:
            cmd.vec = np.array([0.0, rng.uniform(*c.lateral_range), 0.0])
        else:
            low = -c.backward_speed if c.backward_speed > 0 else c.speed_range[0]
            vx = rng.uniform(low, self.curriculum.speed_max)
            if rng.uniform() < c.straight_prob:
                vy = wz = 0.0
            else:
                vy, wz = rng.uniform(*c.lateral_range), rng.uniform(*c.yaw_rate_range)
            cmd.vec = np.array([vx, vy, wz])
        cmd.max_forward = max(cmd.max_forward, cmd.forward)

    def _reset_command(self, options):
        cfg, rng, cmd = self.cfg.command, self.np_random, self.command
        cmd.fixed = any(k in options for k in ('speed', 'command', 'stand'))
        cmd.standing, cmd.max_forward = False, -np.inf
        if 'stand' in options:
            cmd.standing, cmd.vec = bool(options['stand']), np.zeros(3)
        elif 'command' in options:
            cmd.vec = np.array(options['command'], dtype=float)
        elif 'speed' in options:
            cmd.vec = np.array([float(options['speed']), 0.0, 0.0])
        else:
            self._sample_command()
        cmd.max_forward = max(cmd.max_forward, cmd.forward)
        cmd.next_resample = rng.uniform(*cfg.resample_interval)

    # ------------------------------------------------------------------ observations
    def read_sensors(self):
        """What the real robot measures: IMU gravity + gyro (robot frame, bias, noise), servo angles
        (zero error, 0.24 deg resolution, noise) and speeds. Nothing else."""
        d, c, rng = self.data, self.cfg.randomization, self.np_random
        noisy = c.enabled
        noise = lambda scale, n: rng.normal(0, scale, n) if noisy else 0.0
        q = d.qpos[self.qpos_idx] - self.servo.joint_offset
        if noisy and c.joint_resolution > 0:
            q = np.round(q / c.joint_resolution) * c.joint_resolution
        return np.concatenate([self.domain.imu_tilt @ self.gravity_robot() + noise(c.noise_gravity, 3),
                               self._gyro_seen(noise),
                               q - self.home_joint + noise(c.noise_joint_pos, self.nu),
                               0.1 * (d.qvel[self.dof_idx] + noise(c.noise_joint_vel, self.nu))])

    def _gyro_seen(self, noise):
        c, ep = self.cfg.randomization, self.episode
        g = self.gyro_robot() + self.domain.gyro_bias + noise(c.noise_gyro, 3)
        vib = self.domain.vibration
        if vib is not None and c.enabled:
            rms, hz, phase = vib
            g = g + np.sqrt(2) * rms * np.sin(2 * np.pi * hz * ep.t + phase)
        if c.gyro_lowpass_hz > 0:
            if ep.gyro_filtered is None:
                ep.gyro_filtered = np.array(g, dtype=float)
            else:
                a = self.dt / (1.0 / (2 * np.pi * c.gyro_lowpass_hz) + self.dt)
                ep.gyro_filtered = ep.gyro_filtered + a * (g - ep.gyro_filtered)
            g = ep.gyro_filtered.copy()
        return g

    def actor_observation(self):
        """ONLY sensor history, own past actions, the command, the gait clock and the IMU heading error."""
        ep, cmd, rc = self.episode, self.command, self.cfg.randomization
        frames = []
        for j in reversed(range(self.cfg.history)):
            back = min(1 + j + self.servo.obs_delay, len(ep.sensor_buf))
            frames.append(np.concatenate([ep.sensor_buf[-back], ep.action_buf[-1 - j]]))
        ph = 2 * np.pi * self.phase()
        yaw_err = self.heading_error() + (self.np_random.normal(0, rc.noise_yaw) if rc.enabled else 0.0)
        clock = [0.0, 0.0] if cmd.standing else [np.sin(ph), np.cos(ph)]
        return np.concatenate([*frames, cmd.vec, clock, [np.sin(yaw_err), np.cos(yaw_err)]])

    def privileged_observation(self):
        d, ep = self.data, self.episode
        _, n_leg, _ = self.contact_summary()
        return np.concatenate([[self.lateral_offset()], self.body_velocity_robot(),
                               [self.com_height() - self.home_height], ep.contact, ep.clearance,
                               d.qpos[self.qpos_idx] - self.home_joint, 0.1 * d.qvel[self.dof_idx],
                               [self.domain.friction_scale], [float(n_leg > 0)]])

    def observe(self):
        return np.concatenate([self.actor_observation(), self.privileged_observation()])

    # ------------------------------------------------------------------ gym API
    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        cfg, rng, d, cmd = self.cfg, self.np_random, self.data, self.command
        if cfg.randomization.enabled:
            self.randomize_physics()
        else:
            self.set_nominal_physics()
        self.reset_to_home()
        if cfg.randomization.enabled:
            turn = rng.uniform(-np.pi, np.pi)
            q = np.empty(4)
            mujoco.mju_mulQuat(q, np.array([np.cos(turn / 2), 0, 0, np.sin(turn / 2)]), d.qpos[3:7].copy())
            d.qpos[3:7] = q
        d.qpos[self.qpos_idx] = np.clip(d.qpos[self.qpos_idx] + rng.uniform(-0.05, 0.05, self.nu),
                                        self.joint_lo, self.joint_hi)
        d.qvel[:] = rng.uniform(-0.05, 0.05, self.model.nv)
        mujoco.mj_forward(self.model, d)
        if cfg.randomization.enabled:
            self.vary_start_state()
        self.ground()
        cmd.heading0 = self.yaw()
        cmd.heading_target = cmd.heading0
        cmd.start_xy = d.qpos[0:2].copy()
        cmd.ref_xy = cmd.start_xy.copy()
        return self._start_episode(options or {})

    def _start_episode(self, options):
        cfg, rng, d = self.cfg, self.np_random, self.data
        self._reset_command(options)
        stride_len = int(cfg.command.gait_period / self.dt) + 2
        self.command.phase = rng.uniform()
        self.episode = ep = EpisodeState(
            target=self.home_joint.copy(), filtered=np.zeros(self.nu),
            target_buf=deque(maxlen=max(cfg.randomization.action_delay_steps[1], cfg.robot.nominal_action_delay_steps) + 1),
            sensor_buf=deque(maxlen=cfg.history + cfg.randomization.obs_delay_steps[1]),
            action_buf=deque(maxlen=cfg.history),
            last_qvel=d.qvel[self.dof_idx].copy(), clearance=self.soles()[0][:, 2] - self.home_sole_z,
            q_hist=deque(maxlen=stride_len), td_hist=deque(maxlen=stride_len),
            next_push=rng.uniform(*cfg.randomization.push_interval),
            last_action=np.zeros(self.nu), last_action2=np.zeros(self.nu), qd_sign=np.zeros(self.nu))
        self.curriculum.pending_push = None
        reading = self.read_sensors()
        ep.sensor_buf.extend([reading] * ep.sensor_buf.maxlen)
        ep.action_buf.extend([ep.last_action] * cfg.history)
        ep.target_buf.extend([ep.target] * ep.target_buf.maxlen)
        return self.observe(), {}

    def step(self, action):
        cfg, ep, cmd, w = self.cfg, self.episode, self.command, self.cfg.rewards
        action = np.clip(np.asarray(action, dtype=np.float64), -1.0, 1.0)
        phys = self._actuate(action)
        s = self._measure(action, phys)
        reward, task, pen, penalty = rewards.compute(self, s)
        impact_bw = s.peak_force.max() / self.weight
        torque_ratio = float((s.peak_tau / cfg.robot.stall_torque).max())
        for key, val in (('torque', torque_ratio), ('speed', s.peak_speed_ratio), ('impact', impact_bw)):
            ep.peaks[key] = max(ep.peaks[key], val)
        broke = bool(impact_bw > w.break_impact or s.loaded_overspeed or s.leg_depth > w.break_leg_penetration)
        fell = bool(s.bad_contact or s.grav[2] > -0.6 or self.com_height() < 0.5 * self.home_height)
        terminated = fell or broke
        if terminated:
            reward += w.termination
        truncated = ep.steps >= self._max_steps
        if terminated or truncated:
            self._update_speed_curriculum(fell=terminated)
            if cfg.randomization.enabled and cfg.randomization.physics_curriculum and not cmd.fixed:
                self._score_episode(stayed_up=not terminated)
        self._push_robot(terminated, truncated)
        if not cmd.fixed and ep.t >= cmd.next_resample:
            self._sample_command()
            cmd.next_resample += self.np_random.uniform(*cfg.command.resample_interval)
        ep.last_action2 = ep.last_action
        ep.last_action = action
        ep.last_qvel = s.qd.copy()
        ep.sensor_buf.append(self.read_sensors())
        ep.action_buf.append(action)
        info = {f'rew/{k}': v for k, v in task.items()}
        info.update({f'pen/{k}': v for k, v in pen.items()})
        info.update({'forward_velocity': s.vx, 'command': s.cmd[0], 'lateral_velocity': s.vy,
                     'tracking': s.tracking, 'step_gate': s.step_gate, 'speed_error': s.speed_error,
                     'penalty_scale': float(np.exp(-penalty)), 'leg_contacts': s.leg_contacts,
                     'leg_depth': s.leg_depth, 'clipped_joints': int(s.clipped.sum()),
                     'touchdowns': s.touchdowns, 'double_support': float(ep.contact.sum() == 2),
                     'peak_force_bw': impact_bw, 'peak_torque_stall': torque_ratio,
                     'max_joint_speed_ratio': s.peak_speed_ratio, 'knee_min': float(s.q[self.knee_idx].min()),
                     'broke': float(broke), 'fell': float(fell and not broke), 'base_height': self.com_height(),
                     'speed_max': self.curriculum.speed_max, 'physics_difficulty': self.curriculum.difficulty})
        if terminated or truncated:
            info['episode_metrics'] = self.episode_metrics(fell=fell and not broke, broke=broke)
        return self.observe(), reward, terminated, truncated, info

    def episode_metrics(self, fell=False, broke=False):
        """Whole-episode walking statistics: survival, real alternating steps, distance, slip, collisions."""
        ep, cmd, d = self.episode, self.command, self.data
        u = np.array([np.cos(cmd.heading0), np.sin(cmd.heading0)])
        moved = d.qpos[0:2] - cmd.start_xy
        return {'survived': float(not (fell or broke)), 'fell': float(fell), 'broke': float(broke),
                'seconds': ep.t, 'command_mps': float(cmd.vec[0]),
                'forward_m': float(u @ moved), 'lateral_m': float(np.array([-u[1], u[0]]) @ moved),
                'touchdowns': float(ep.td_count), 'alternating_steps': float(ep.td_alternating),
                'alternating_share': ep.td_alternating / max(ep.td_count - 1, 1),
                'stance_slip_m': ep.stance_slip_m, 'leg_contact_steps': float(ep.leg_contact_steps),
                'leg_contact_share': ep.leg_contact_steps / max(ep.steps, 1),
                'max_leg_overlap_mm': 1000 * ep.leg_depth_max,
                'clipping_pct': 100.0 * ep.clipped_count / max(8 * ep.steps, 1),
                'min_knee_deg': float(np.degrees(ep.knee_min)) if np.isfinite(ep.knee_min) else 0.0,
                'swings': float(len(ep.swing_peaks)),
                'mean_swing_clearance_mm': 1000 * float(np.mean(ep.swing_peaks)) if ep.swing_peaks else 0.0,
                'max_swing_clearance_mm': 1000 * float(np.max(ep.swing_peaks)) if ep.swing_peaks else 0.0}

    def _measure(self, action, phys):
        cfg, d, ep, cmd = self.cfg, self.data, self.episode, self.command
        bad_contact, n_leg, leg_depth = self.contact_summary()
        ep.leg_contacts_total += n_leg
        ep.t += self.dt
        ep.steps += 1
        cmd.phase += self.dt / self.gait_period()
        cvx, cvy, cwz = cmd.vec
        cmd.heading_target += cwz * self.dt
        Rr = self.root_rot()
        grav = self.gravity_robot()
        ch, sh = np.cos(cmd.heading_target), np.sin(cmd.heading_target)
        vel_xy = (d.qpos[0:2] - phys.xy_before) / self.dt
        vx = ch * vel_xy[0] + sh * vel_xy[1]
        vy = -sh * vel_xy[0] + ch * vel_xy[1]
        yaw_err = self.heading_error()
        ahead, side = np.array([ch, sh]), np.array([-sh, ch])
        cmd.ref_xy = cmd.ref_xy + cvy * self.dt * side
        cmd.ref_xy = cmd.ref_xy + ahead * (ahead @ (d.qpos[0:2] - cmd.ref_xy))
        offset = self.lateral_offset()
        qd = d.qvel[self.dof_idx]
        qacc = (qd - ep.last_qvel) / self.dt
        prev_contact = ep.contact
        ep.contact = (phys.peak_force > 0.05 * self.weight).astype(float)
        new_td = (ep.contact == 1) & (prev_contact == 0)
        touchdowns = float(np.sum(new_td))
        for leg in np.flatnonzero(new_td):
            if ep.td_step[leg] is not None and 6 <= ep.steps - ep.td_step[leg] <= 40:
                ep.stride_est = ep.steps - ep.td_step[leg]
            ep.td_step[leg] = ep.steps
            ep.td_legs.append(int(leg))
            ep.td_count += 1
            if ep.last_td_leg >= 0 and leg != ep.last_td_leg:
                ep.td_alternating += 1
            ep.last_td_leg = int(leg)
            if ep.swing_peak[leg] > 0.002:          # a real lift-off (> 2 mm) ended by this touchdown
                ep.swing_peaks.append(float(ep.swing_peak[leg]))
            ep.swing_peak[leg] = 0.0
        sign = np.where(np.abs(qd) > 0.2, np.sign(qd), 0.0)
        reversals = float(np.sum((sign != 0) & (ep.qd_sign != 0) & (sign != ep.qd_sign)))
        ep.qd_sign = np.where(sign != 0, sign, ep.qd_sign)
        sole_pos, sole_vel = self.soles()
        ep.clearance = sole_pos[:, 2] - self.home_sole_z
        ep.stance_slip_m += float(np.sum(ep.contact * np.linalg.norm(sole_vel[:, :2], axis=1)) * self.dt)
        ep.leg_contact_steps += int(n_leg > 0)
        ep.leg_depth_max = max(ep.leg_depth_max, leg_depth)
        ep.clipped_count += int(phys.clipped.sum())
        ep.knee_min = min(ep.knee_min, float(d.qpos[self.qpos_idx][self.knee_idx].min()))
        airborne_now = ep.contact == 0
        ep.swing_peak[airborne_now] = np.maximum(ep.swing_peak[airborne_now], ep.clearance[airborne_now])
        airborne = (ep.contact == 0) & (ep.clearance > 0.6 * cfg.command.swing_height)
        ep.last_air_t[airborne] = ep.t
        leg_phase = (self.phase() + np.array([0.0, 0.5])) % 1.0
        swing = leg_phase < cfg.command.swing_ratio
        if cmd.standing:
            swing = np.zeros(2, dtype=bool)
        q = d.qpos[self.qpos_idx]
        ep.q_hist.append(q.copy())
        ep.td_hist.append(touchdowns)
        # Stepping gate: both feet really lifted within the last 1.25 cycles, touchdowns alternating.
        if cmd.standing or cvx <= 0.02:
            gate = 1.0
        else:
            recent = (ep.t - ep.last_air_t) < 1.25 * self.gait_period()
            alternating = len(ep.td_legs) == 2 and ep.td_legs[0] != ep.td_legs[1]
            score = float(recent.mean()) * (1.0 if alternating else 0.5)
            gate = cfg.rewards.step_gate_min + (1 - cfg.rewards.step_gate_min) * score
        feet_rel = Rr.T @ (d.xpos[self.foot_bodies[0]] - d.xpos[self.foot_bodies[1]])
        return SimpleNamespace(
            action=action, cmd=(cvx, cvy, cwz), R=Rr, grav=grav, vx=vx, vy=vy, yaw_err=yaw_err, offset=offset,
            ang_world=d.xmat[self.root].reshape(3, 3) @ d.qvel[3:6], qd=qd, qacc=qacc, q=q, touchdowns=touchdowns,
            reversals=reversals, sole_vel=sole_vel, swing=swing, bad_contact=bad_contact, feet_y=feet_rel[1],
            leg_contacts=n_leg, leg_depth=leg_depth, step_gate=gate, clipped=phys.clipped,
            peak_force=phys.peak_force, saturated=phys.saturated, overload=phys.overload, overspeed=phys.overspeed,
            peak_tau=phys.peak_tau, peak_speed_ratio=phys.peak_speed_ratio, speed_sq=phys.speed_sq,
            loaded_overspeed=phys.loaded_overspeed, energy=phys.energy, load=phys.load)

    # ------------------------------------------------------------------ curricula and pushes
    def _update_speed_curriculum(self, fell):
        c, cur, ep = self.cfg.command, self.curriculum, self.episode
        top = self.command.max_forward
        if not getattr(c, 'speed_curriculum', False) or self.command.fixed or top < 0.75 * cur.speed_max:
            return
        w, peak = self.cfg.rewards, ep.peaks
        safe = peak['torque'] < w.safe_torque and peak['speed'] < w.safe_joint_speed and peak['impact'] < w.safe_impact
        if fell:
            cur.speed_max = max(c.speed_range[1], cur.speed_max - c.curriculum_step)
        elif ep.speed_err_sum / ep.steps < 0.25 * top and safe:
            cur.speed_max = min(c.speed_limit, cur.speed_max + c.curriculum_step)

    def _score_episode(self, stayed_up):
        rc, cur = self.cfg.randomization, self.curriculum
        cur.episode_tally += (float(stayed_up), 1.0)
        if cur.episode_tally[1] >= rc.difficulty_window:
            ok = cur.episode_tally[0] / cur.episode_tally[1] >= rc.difficulty_success
            cur.difficulty = float(np.clip(cur.difficulty + (rc.difficulty_step if ok else -rc.difficulty_step), 0, 1))
            cur.episode_tally[:] = 0.0

    def _push_robot(self, terminated, truncated):
        rc, ep, cur, rng = self.cfg.randomization, self.episode, self.curriculum, self.np_random
        if cur.pending_push is not None and (terminated or truncated or ep.t - cur.pending_push[1] >= 2.0):
            k, stayed = cur.pending_push[0], not terminated
            cur.pending_push = None
            cur.push_tally[k] += (float(stayed), 1.0)
            if cur.push_tally[k, 1] >= rc.push_window:
                ok = cur.push_tally[k, 0] / cur.push_tally[k, 1] >= rc.push_success
                cur.push_level[k] = np.clip(cur.push_level[k] + (rc.push_step if ok else -rc.push_step),
                                            rc.push_start, rc.push_velocity)
                cur.push_tally[k] = 0.0
        if rc.enabled and rc.push_velocity > 0 and ep.t >= ep.next_push:
            if rc.push_curriculum:
                k = int(rng.integers(8))
                angle = self.yaw() + (k + rng.uniform()) * np.pi / 4
                strength = min(cur.push_level[k] * rng.uniform(0.75, 1.1), rc.push_velocity)
                push = strength * np.array([np.cos(angle), np.sin(angle)])
                cur.pending_push = (k, ep.t)
            else:
                push = rng.uniform(-rc.push_velocity, rc.push_velocity, 2)
            self.data.qvel[0:2] += push
            ep.last_push, ep.last_push_vec = ep.t, push
            ep.next_push += rng.uniform(*rc.push_interval)

    def curriculum_state(self):
        cur = self.curriculum
        return {'speed_max': float(cur.speed_max), 'difficulty': float(cur.difficulty), 'push_level': cur.push_level.tolist()}

    def set_curriculum_state(self, state):
        cur = self.curriculum
        cur.speed_max = float(state['speed_max'])
        cur.push_level = np.array(state['push_level'], dtype=float)
        if self.cfg.randomization.physics_curriculum:
            cur.difficulty = float(state['difficulty'])


def actor_dim(cfg, nu):
    return cfg.history * (6 + 3 * nu) + 3 + 2 + 2


def privileged_dim(nu):
    return 1 + 3 + 1 + 2 + 2 + 2 * nu + 1 + 1
