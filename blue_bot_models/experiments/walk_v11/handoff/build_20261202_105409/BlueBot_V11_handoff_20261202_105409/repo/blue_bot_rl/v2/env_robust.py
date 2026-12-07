"""Robust fine-tuning environment for Blue Bot v2: the REAL hardware timing and servo variation, plus an
anti-shuffle reward. Plain v2 (BlueBotV2Env) is unchanged; this subclass is only used when a run's config has
`robust` settings (scripts/v2_train.py --robust). SIMULATION ONLY.

Hardware model (per episode, randomized), calibrated on the real floor log pi_floor_logs/ppo_floor_20261120_151348
(deploy/walk_v2_pi/tests/sim_fit_servo.py, sim_delay_calibration.py):
  * ONE serial bus as in deploy/walk_v2_pi/bluebot_deploy/single_bus.py: every 20 ms tick the policy output is
    written as a batch (servo j receives its target after compute + (j+1) x 0.87 ms) and then held by a servo DEAD
    TIME (30-70 ms -> ~65-110 ms effective command->motion delay, real: 70-90 ms); position reads round robin,
    2.4-3.1 per tick (~15-19 Hz per joint), every 5th tick one slot used by a temperature read;
  * feedback = (0.24 deg quantized reading, timestamp) per joint; observation = newest read + speed x age
    (capped 80 ms), speed from the joint's last two reads - exactly the deployed estimator;
  * IMU: a sample is sometimes one tick old (thread timing); bias / noise / vibration from the randomization config;
  * servo: per-servo stiffness 0.55-1.15 x (real response 54-76 % of command), per-servo strength/speed +-5 %
    (base env), global strength 0.9-1.1, backlash 0-1.1 deg, joint friction 0-0.05 Nm (missing in plain v2);
  * ankles limited to >= -19.8 deg (ID 1 protection, as deployed).
Reward addition: `step_advance` - on each real ALTERNATING touchdown, the forward advance of the landing foot since
its previous touchdown, relative to the commanded advance (v x gait period), clipped to [-1, 1.5]. Forward progress
made by sliding the stance feet earns nothing here (and the slip penalty is raised in the run config).
"""
import math

import numpy as np

from blue_bot_rl.v2.env_v2 import BlueBotV2Env

FRAME_S = 10 * 10 / 115200          # one 10-byte move frame on the wire
RES = math.radians(0.24)

ROBUST_DEFAULTS = dict(enabled=True, dead_ms=(30.0, 70.0), reads_per_tick=(2.4, 3.1), compute_ms=(1.0, 4.0),
                       extrap_cap_s=0.08, slow_every=5, frictionloss_nm=(0.0, 0.05), imu_stale_prob=0.05,
                       command_set=(0.0, 0.025, 0.05), step_advance=2.0, ankle_min_deg=-19.8)

RANDOMIZATION = dict(enabled=True, friction=(0.5, 1.2), floor_tilt_deg=2.0, mass_scale=(0.95, 1.05),
                     total_mass_scale=(0.95, 1.10), torso_mass_scale=(0.95, 1.15), com_offset=0.01,
                     servo_strength=(0.9, 1.1), kp_scale=(0.55, 1.15), kd_scale=(0.7, 1.3), armature_scale=(0.5, 1.5),
                     backlash=(0.0, 0.02), joint_offset=0.02, action_delay_steps=(0, 0), obs_delay_steps=(0, 0),
                     imu_tilt_bias_deg=1.5, gyro_bias=0.02, gyro_vibration=(0.0, 0.3), push_velocity=0.0)


def make_robust(cfg2, overrides=None):
    """In place: hardware model + realistic randomization + fixed reference reliance (deployed ref_amp)."""
    cfg2.robust = {**ROBUST_DEFAULTS, **(cfg2.robust or {}), **(overrides or {})}
    for k, v in RANDOMIZATION.items():
        setattr(cfg2.base.randomization, k, v)
    cfg2.base.randomization.physics_curriculum = False
    cfg2.base.robot.nominal_latency_s = 0.0            # the bus model replaces the generic latency + delay
    cfg2.base.robot.nominal_action_delay_steps = 0
    cfg2.residual.reliance_curriculum = False          # keep ref_amp / imitation weight as resumed (= deployed)
    cfg2.residual.speed_curriculum = False
    return cfg2


class BlueBotRobustEnv(BlueBotV2Env):
    def __init__(self, config=None):
        super().__init__(config)
        self.rb = {**ROBUST_DEFAULTS, **(self.cfg2.robust or {})}
        lo = math.radians(self.rb['ankle_min_deg'])
        for i in (3, 7):
            self.joint_lo[i] = max(self.joint_lo[i], lo)
        self.reference.lo = self.joint_lo.copy()
        self.bus = None

    # ------------------------------------------------------------------ episode
    def _start_episode(self, options):
        options, rng, r = dict(options), self.np_random, self.rb
        injected = not any(k in options for k in ('speed', 'command', 'stand'))
        if injected:
            options['speed'] = float(rng.choice(np.asarray(r['command_set'], float)))
        self.bus = {'dead': rng.uniform(*r['dead_ms']) / 1000, 'rpt': rng.uniform(*r['reads_per_tick']),
                    'compute': rng.uniform(*r['compute_ms']) / 1000}
        if self.cfg.randomization.enabled:
            self.model.dof_frictionloss[self.dof_idx] = rng.uniform(*r['frictionloss_nm'], size=self.nu)
        n = self.nu
        q = self.data.qpos[self.qpos_idx].copy()
        self.fb_q, self.fb_t, self.fb_qd = np.round(q / RES) * RES, np.full(n, self.data.time), np.zeros(n)
        self.applied = q.copy()
        self.pending = [[] for _ in range(n)]
        self.rr, self.tick_n, self.tick_t0, self.tick_events = 0, 0, None, []
        self.adv_last, self._last_imu = [None, None], None
        out = super()._start_episode(options)
        if injected:
            self.command.fixed = False
        self.applied = self.episode.target.copy()
        return out

    # ------------------------------------------------------------------ single-bus schedule
    def _plan_tick(self, t0):
        b, ev = self.bus, []
        new = self.episode.target_buf[-1].copy()
        for j in range(self.nu):
            self.pending[j].append((t0 + b['compute'] + (j + 1) * FRAME_S + b['dead'], new[j]))
        t = t0 + b['compute'] + self.nu * FRAME_S
        r = b['rpt']
        slots = int((self.tick_n + 1) * r + 1e-9) - int(self.tick_n * r + 1e-9)
        if self.rb['slow_every'] and self.tick_n % self.rb['slow_every'] == 0:
            slots -= 1
        read_s = (self.dt - b['compute'] - self.nu * FRAME_S) / max(r, 1e-6)
        for _ in range(max(slots, 0)):
            t += read_s
            ev.append((t - 0.001, self.rr))
            self.rr = (self.rr + 1) % self.nu
        self.tick_n += 1
        return ev

    def servo_torque(self, target, slack, inv_speed):
        if self.bus is None or self.episode is None:
            return super().servo_torque(target, slack, inv_speed)
        t = self.data.time
        if self.tick_t0 is None or t >= self.tick_t0 + self.dt - 1e-9:
            self.tick_t0 = t if self.tick_t0 is None else self.tick_t0 + self.dt
            self.tick_events = self._plan_tick(self.tick_t0)
        q = self.data.qpos[self.qpos_idx]
        while self.tick_events and t >= self.tick_events[0][0]:
            _, j = self.tick_events.pop(0)
            qr = np.round((q[j] - self.servo.joint_offset[j]) / RES) * RES        # what the servo reports
            dt = t - self.fb_t[j]
            self.fb_qd[j] = (qr - self.fb_q[j]) / dt if 1e-4 < dt < 0.15 else 0.0
            self.fb_q[j], self.fb_t[j] = qr, t
        for j in range(self.nu):
            while self.pending[j] and t >= self.pending[j][0][0]:
                self.applied[j] = self.pending[j].pop(0)[1]
        return super().servo_torque(self.applied, slack, inv_speed)

    def read_sensors(self):
        base = super().read_sensors()
        if self.bus is None or not hasattr(self, 'fb_q'):
            return base
        age = self.data.time - self.fb_t
        q = self.fb_q + self.fb_qd * np.minimum(age, self.rb['extrap_cap_s'])
        base[6:14] = q - self.home_joint
        base[14:22] = 0.1 * self.fb_qd
        if self._last_imu is not None and self.cfg.randomization.enabled and self.np_random.uniform() < self.rb['imu_stale_prob']:
            base[0:6] = self._last_imu
        self._last_imu = base[0:6].copy()
        return base

    # ------------------------------------------------------------------ anti-shuffle reward
    def extra_task_terms(self, s, w):
        tr, out = self.tracker, 0.0
        cmd = float(s.cmd[0])
        h = self.command.heading_target
        ahead = np.array([math.cos(h), math.sin(h)])
        for leg in (0, 1):
            if tr.new_step[leg]:
                p = self.data.xpos[self.foot_bodies[leg], :2].copy()
                last = self.adv_last[leg]
                if last is not None and tr.new_alt_step and cmd > 0.005:
                    target = cmd * self.cfg2.reference.period
                    out += self.rb['step_advance'] * float(np.clip(ahead @ (p - last) / target, -1.0, 1.5))
                self.adv_last[leg] = p
        return {'step_advance': out}
