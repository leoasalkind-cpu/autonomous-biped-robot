"""Blue Bot Walking v2 environment: residual control around the validated stepping reference.

    servo target = home + ref_amp * (reference(phase) - home) + residual_scale * lowpass(action)

Everything physical (MJCF, servo model with PD + torque-speed curve + latency + action delay, sensors,
training limits, fall detection) is v1's BlueBotEnv, reused unchanged by subclassing. v2 adds:
  * the reference and the residual action (ref_amp = 0 would be pure position control from home);
  * corrected gait measurements (blue_bot_rl.v2.gait.GaitTracker);
  * the v2 reward (blue_bot_rl.v2.rewards_v2);
  * a reliance curriculum (imitation weight and reference amplitude decrease as the policy succeeds) and a
    command curriculum (stepping in place -> 0.05 m/s).

ACTOR observation (what the physical robot has): v1's 3-frame history of BNO055 gravity vector + gyro and the
8 servo angle / speed readings + own past actions, the command, the gait clock, the IMU heading error -
plus the reference's own joint offsets (computed on board from the clock) and the reference amplitude.
Privileged state goes to the critic only. SIMULATION ONLY.
"""
from __future__ import annotations

from types import SimpleNamespace

import mujoco
import numpy as np
from gymnasium import spaces

from blue_bot_rl.env import BlueBotEnv, actor_dim, privileged_dim
from blue_bot_rl.v2 import rewards_v2
from blue_bot_rl.v2.config_v2 import V2Config, default_config
from blue_bot_rl.v2.gait import GaitTracker
from blue_bot_rl.v2.reference import SteppingReference

V2_ACTOR_EXTRA = 8 + 1        # reference joint offsets, reference amplitude
V2_PRIV_EXTRA = 2 + 2         # foot loads (x body weight), scheduled clearance


class BlueBotV2Env(BlueBotEnv):
    def __init__(self, config=None):
        if isinstance(config, dict):
            config = V2Config.from_dict(config)
        self.cfg2 = cfg2 = config or default_config()
        super().__init__(cfg2.base)
        self.reference = SteppingReference(cfg2.reference, self.home_joint, self.joint_lo, self.joint_hi,
                                           self.roll_out_sign)
        self.tracker = GaitTracker(self)
        r = cfg2.residual
        self.ref_amp, self.imitation_weight, self.speed_level = r.ref_amp_start, r.imitation_start, r.speed_level_start
        self.tally = np.zeros(2)
        self.actor_obs_dim = actor_dim(self.cfg, self.nu) + V2_ACTOR_EXTRA
        self.privileged_obs_dim = privileged_dim(self.nu) + V2_PRIV_EXTRA
        self.observation_space = spaces.Box(-np.inf, np.inf, dtype=np.float64,
                                            shape=(self.actor_obs_dim + self.privileged_obs_dim,))
        self.v2 = None
        self.n_impact = max(1, int(round(cfg2.impact_filter_ms * 1e-3 / self.model.opt.timestep)))

    # ------------------------------------------------------------------ observations
    def ref_now(self):
        ep = self.episode
        return self.reference.targets(self.phase(), speed=self.command.forward, t=ep.t if ep else 0.0,
                                      amplitude=self.ref_amp)

    def actor_observation(self):
        base = super().actor_observation()
        return np.concatenate([base, self.ref_now() - self.home_joint, [self.ref_amp]])

    def privileged_observation(self):
        base = super().privileged_observation()
        ep = self.episode
        want = self.reference.desired_clearance(self.phase(), ep.t if ep else 0.0)
        return np.concatenate([base, self.tracker.loads / self.weight, want])

    # ------------------------------------------------------------------ episode
    def _start_episode(self, options):
        options = dict(options)
        injected = not any(k in options for k in ('speed', 'command', 'stand'))
        if injected:          # training: the command comes from the curriculum (in place -> 0.05 m/s)
            r = self.cfg2.residual
            top = self.speed_level * r.speed_target
            if r.mixed_commands:      # zero_command_prob at 0 m/s, the rest uniform in [0, top]
                rng = self.np_random
                options['speed'] = 0.0 if rng.uniform() < r.zero_command_prob else float(rng.uniform(0.0, top))
            else:                     # original behaviour (walk_v2_5m): always exactly the curriculum speed
                options['speed'] = top
        self.tracker.reset()
        self.v2 = SimpleNamespace(res_f=np.zeros(self.nu), q_ref=self.home_joint.copy(), vx_avg=0.0, vy_avg=0.0,
                                  impact_bw=0.0, impact_raw_bw=0.0, max_impact_bw=0.0, max_impact_raw_bw=0.0,
                                  max_tilt=0.0, phase_applied=0.0, amp_now=0.0, ref_clipped=0, scuffs=0,
                                  sum_abs_residual=0.0)
        out = super()._start_episode(options)
        if injected:
            self.command.fixed = False    # v1 marks any explicit speed as fixed (= evaluation, no curricula)
        return out

    # ------------------------------------------------------------------ actuation (v1 servo model, v2 target)
    def _actuate(self, action):
        cfg, r, m, d, sv, ep = self.cfg, self.cfg2.residual, self.model, self.data, self.servo, self.episode
        v2 = self.v2
        a = r.residual_filter
        v2.res_f = a * action + (1 - a) * v2.res_f
        v2.phase_applied = self.phase()
        v2.amp_now = min(ep.t / self.cfg2.reference.ramp_s, 1.0) if self.cfg2.reference.ramp_s > 0 else 1.0
        q_ref = self.reference.targets(v2.phase_applied, speed=self.command.forward, t=ep.t, amplitude=self.ref_amp)
        v2.ref_clipped += int(self.reference.last_clipped.sum())
        v2.q_ref = q_ref
        raw_target = q_ref + r.residual_scale * v2.res_f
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
        forces = np.zeros((self.frame_skip, 2))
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
            forces[k] = self.foot_forces()
            peak_force = np.maximum(peak_force, forces[k])
        n = self.n_impact
        filt = np.array([np.convolve(forces[:, i], np.ones(n) / n, mode='valid').max() for i in (0, 1)])
        v2.impact_raw_bw = float(peak_force.max() / self.weight)
        v2.impact_bw = float(filt.max() / self.weight)
        v2.max_impact_bw = max(v2.max_impact_bw, v2.impact_bw)
        v2.max_impact_raw_bw = max(v2.max_impact_raw_bw, v2.impact_raw_bw)
        return SimpleNamespace(peak_force=peak_force, saturated=saturated, overload=overload, overspeed=overspeed,
                               peak_tau=peak_tau, peak_speed_ratio=peak_speed_ratio, clipped=clipped,
                               loaded_overspeed=loaded_overspeed, xy_before=xy_before, raw_target=raw_target,
                               speed_sq=speed_sq / self.frame_skip,
                               energy=power.sum() * m.opt.timestep, load=np.mean(tau_sq / stall ** 2))

    # ------------------------------------------------------------------ step
    def step(self, action):
        cfg, ep, cmd, v2 = self.cfg, self.episode, self.command, self.v2
        action = np.clip(np.asarray(action, dtype=np.float64), -1.0, 1.0)
        phys = self._actuate(action)
        s = self._measure(action, phys)
        self.tracker.update(self.dt)
        k = self.dt / max(self.cfg2.reference.period, self.dt)
        v2.vx_avg += k * (s.vx - v2.vx_avg)
        v2.vy_avg += k * (s.vy - v2.vy_avg)
        tilt = float(np.degrees(np.arccos(np.clip(-s.grav[2], -1, 1))))
        v2.max_tilt = max(v2.max_tilt, tilt)
        v2.sum_abs_residual += float(np.mean(np.abs(self.cfg2.residual.residual_scale * v2.res_f)))
        reward, task, pen, penalty = rewards_v2.compute(self, s)
        w = cfg.rewards
        impact_stop = v2.impact_bw if self.cfg2.impact_filter_ms > 0 else v2.impact_raw_bw
        broke = bool(impact_stop > self.cfg2.break_impact_bw or s.loaded_overspeed
                     or s.leg_depth > w.break_leg_penetration)
        fell = bool(s.bad_contact or s.grav[2] > -0.6 or self.com_height() < 0.5 * self.home_height)
        terminated = fell or broke
        if terminated:
            reward += self.cfg2.rewards.termination
        truncated = ep.steps >= self._max_steps
        torque_ratio = float((s.peak_tau / cfg.robot.stall_torque).max())
        for key, val in (('torque', torque_ratio), ('speed', s.peak_speed_ratio), ('impact', v2.impact_bw)):
            ep.peaks[key] = max(ep.peaks[key], val)
        ep.last_action2 = ep.last_action
        ep.last_action = action
        ep.last_qvel = s.qd.copy()
        ep.sensor_buf.append(self.read_sensors())
        ep.action_buf.append(action)
        info = {f'rew/{k}': v for k, v in task.items()}
        info.update({f'pen/{k}': v for k, v in pen.items()})
        info.update({'forward_velocity': s.vx, 'command': s.cmd[0], 'vx_avg': v2.vx_avg,
                     'penalty_scale': float(np.exp(-penalty)), 'leg_contacts': s.leg_contacts,
                     'clipped_joints': int(s.clipped.sum()), 'real_step': float(self.tracker.new_step.any()),
                     'alt_step': float(self.tracker.new_alt_step), 'impact_bw': v2.impact_bw,
                     'impact_raw_bw': v2.impact_raw_bw, 'peak_torque_stall': torque_ratio, 'tilt_deg': tilt,
                     'knee_min': float(s.q[self.knee_idx].min()), 'broke': float(broke),
                     'fell': float(fell and not broke), 'ref_amp': self.ref_amp,
                     'imitation_weight': self.imitation_weight, 'speed_level': self.speed_level})
        if terminated or truncated:
            metrics = self.episode_metrics_v2(fell=fell and not broke, broke=broke)
            info['episode_metrics'] = metrics
            if not cmd.fixed and self.cfg2.residual.reliance_curriculum:
                self._curriculum(metrics)
        return self.observe(), reward, terminated, truncated, info

    # ------------------------------------------------------------------ metrics and curricula
    def scheduled_steps_per_s(self):
        return 2.0 / self.cfg2.reference.period

    def episode_metrics_v2(self, fell=False, broke=False):
        base = self.episode_metrics(fell=fell, broke=broke)
        g = self.tracker.summary()
        ep, v2 = self.episode, self.v2
        out = {k: base[k] for k in ('survived', 'fell', 'broke', 'seconds', 'command_mps', 'forward_m', 'lateral_m',
                                    'leg_contact_steps', 'max_leg_overlap_mm', 'clipping_pct', 'min_knee_deg')}
        out.update(g)
        secs = max(ep.t, 1e-9)
        out.update({'alt_steps_per_s': g['alternating_steps'] / secs,
                    'scheduled_steps_per_s': self.scheduled_steps_per_s(),
                    'forward_speed_mps': base['forward_m'] / secs,
                    'yaw_drift_deg': float(np.degrees(self.yaw() - self.command.heading0 + np.pi) % 360 - 180),
                    'max_tilt_deg': v2.max_tilt, 'max_impact_bw': v2.max_impact_bw,
                    'max_impact_raw_bw': v2.max_impact_raw_bw, 'peak_torque_stall': float(ep.peaks['torque']),
                    'mean_abs_residual_rad': v2.sum_abs_residual / max(ep.steps, 1),
                    'ref_amp': self.ref_amp, 'imitation_weight': self.imitation_weight,
                    'speed_level': self.speed_level})
        out['success'] = float(self.episode_success(out))
        return out

    def episode_success(self, m):
        r = self.cfg2.residual
        full = m['seconds'] >= r.success_min_seconds_frac * self.cfg.episode_seconds - 1e-6
        stepping = m['alt_steps_per_s'] >= r.success_step_rate_frac * m['scheduled_steps_per_s']
        clear = m['mean_step_clearance_mm'] >= r.success_min_clear_mm
        straight = abs(m['lateral_m']) <= r.success_max_lateral_m
        cmd = m['command_mps']
        moving = cmd <= 1e-6 or m['forward_speed_mps'] >= r.success_speed_frac * cmd
        safe = m['leg_contact_steps'] == 0
        return bool(m['survived'] and full and stepping and clear and straight and moving and safe)

    def _curriculum(self, metrics):
        r = self.cfg2.residual
        self.tally += (metrics['success'], 1.0)
        if self.tally[1] < r.reliance_window:
            return
        ok = self.tally[0] / self.tally[1] >= r.reliance_success
        poor = self.tally[0] / self.tally[1] < 0.5 * r.reliance_success
        self.tally[:] = 0.0
        if ok:
            if r.speed_curriculum and self.speed_level < 1.0:
                self.speed_level = min(1.0, self.speed_level + r.speed_step)
            else:
                self.imitation_weight = max(r.imitation_min, self.imitation_weight - r.reliance_step)
                self.ref_amp = max(r.ref_amp_min, self.ref_amp - 0.5 * r.reliance_step)
        elif poor:
            if self.ref_amp < r.ref_amp_start or self.imitation_weight < r.imitation_start:
                self.imitation_weight = min(r.imitation_start, self.imitation_weight + r.reliance_step)
                self.ref_amp = min(r.ref_amp_start, self.ref_amp + 0.5 * r.reliance_step)
            elif r.speed_curriculum:
                self.speed_level = max(r.speed_level_start, self.speed_level - r.speed_step)

    def curriculum_state(self):
        st = super().curriculum_state()
        st.update({'ref_amp': float(self.ref_amp), 'imitation_weight': float(self.imitation_weight),
                   'speed_level': float(self.speed_level)})
        return st

    def set_curriculum_state(self, state):
        super().set_curriculum_state(state)
        for k in ('ref_amp', 'imitation_weight', 'speed_level'):
            if k in state:
                setattr(self, k, float(state[k]))


def mirror_maps_v2(env):
    """(obs_perm, obs_sign, act_perm, act_sign) for the v2 actor observation: v1's layout (see
    blue_bot_rl.symmetry.mirror_maps) followed by the reference joint offsets (mirrored like joints)
    and the reference amplitude (unchanged)."""
    from blue_bot_rl.symmetry import joint_mirror
    jp, js = joint_mirror(env)
    perm, sign = [], []

    def block(p, s):
        base = len(perm)
        perm.extend(base + np.asarray(p))
        sign.extend(s)

    for _ in range(env.cfg.history):
        block([0, 1, 2], [1, -1, 1])
        block([0, 1, 2], [-1, 1, -1])
        for _ in range(3):
            block(jp, js)
    block([0, 1, 2], [1, -1, -1])
    block([0, 1], [-1, -1])
    block([0, 1], [-1, 1])
    block(jp, js)
    block([0], [1])
    assert len(perm) == env.actor_obs_dim, (len(perm), env.actor_obs_dim)
    total = env.observation_space.shape[0]
    perm.extend(range(env.actor_obs_dim, total))
    sign.extend([1.0] * (total - env.actor_obs_dim))
    return [int(i) for i in perm], [float(s) for s in sign], [int(i) for i in jp], [float(s) for s in js]
