"""The 50 Hz controller: observation pipeline + actor + scripted reference + residual -> joint targets (rad).

Reproduces blue_bot_rl/v2/env_v2.py step-for-step (verified bit-for-bit against the simulator in
tests/test_against_sim.py):
  start : sensor history = 3 copies of the first reading, previous actions = 0, gyro low-pass seeded with the
          first gyro sample, residual filter = 0, t = 0, phase = phase0, heading target = first yaw
  tick  : action = actor(obs)
          res_f = 0.6 * action + 0.4 * res_f
          target = clip(ref(phase, cmd, t, ref_amp) + 0.25 * res_f, TRAINING limits)
          t += dt ; phase += dt / period
          read sensors -> history ; obs for the next tick
Sensor reading in the robot frame (x forward, y left, z up): unit gravity direction (upright = [0,0,-1]),
gyro rad/s (then 4 Hz low-pass, as in training), joint angles rad (MJCF convention, physical order) and
joint speeds rad/s, yaw rad (counter-clockwise positive).
"""
from collections import deque

import numpy as np

from .reference import ReferenceParams, SteppingReference


class WalkController:
    def __init__(self, cfg, actor):
        self.cfg, self.actor = cfg, actor
        self.dt = float(cfg['dt'])
        self.H = int(cfg['history'])
        self.home = np.array(cfg['home_rad'])
        lim = np.array(cfg.get('controller_limits_rad', cfg['training_limits_rad']))   # = what the policy was trained with
        self.lo, self.hi = lim[:, 0], lim[:, 1]
        self.params = ReferenceParams.from_dict(cfg['reference_params'])
        self.ref = SteppingReference(self.params, self.home, self.lo, self.hi, cfg['roll_out_sign'])
        self.ref_amp = float(cfg['ref_amp'])
        self.res_scale, self.res_filter = float(cfg['residual_scale']), float(cfg['residual_filter'])
        self.alpha_gyro = self.dt / (1.0 / (2 * np.pi * cfg['gyro_lowpass_hz']) + self.dt)
        self.cmd_lo, self.cmd_hi = cfg['command_range_mps']
        self.started = False

    # ------------------------------------------------------------------ sensors -> one history frame
    def _frame(self, grav, gyro, q, qd):
        if self.gyro_f is None:
            self.gyro_f = np.array(gyro, float)
        else:
            self.gyro_f = self.gyro_f + self.alpha_gyro * (np.asarray(gyro, float) - self.gyro_f)
        return np.concatenate([grav, self.gyro_f, np.asarray(q) - self.home, 0.1 * np.asarray(qd)])

    def start(self, grav, gyro, q, qd, yaw, command_mps=0.0, phase0=0.0):
        self.gyro_f = None
        first = self._frame(grav, gyro, q, qd)
        self.sensor_buf = deque([first] * (self.H + 1), maxlen=self.H + 1)
        self.action_buf = deque([np.zeros(8)] * self.H, maxlen=self.H)
        self.res_f = np.zeros(8)
        self.t, self.phase = 0.0, float(phase0)
        self.heading_target = float(yaw)
        self.yaw = float(yaw)
        self.set_command(command_mps)
        self.started = True
        self.obs = self.observation()
        return self.obs

    def set_command(self, vx):
        """Forward walking speed in m/s, clipped to the trained range. 0 = step in place (NOT a stop)."""
        self.cmd = float(np.clip(vx, self.cmd_lo, self.cmd_hi))

    def ref_targets(self, phase, t):
        return self.ref.targets(phase % 1.0, speed=self.cmd, t=t, amplitude=self.ref_amp)

    def observation(self):
        frames = []
        for j in reversed(range(self.H)):
            frames.append(np.concatenate([self.sensor_buf[-1 - j], self.action_buf[-1 - j]]))
        ph = 2 * np.pi * (self.phase % 1.0)
        e = (self.yaw - self.heading_target + np.pi) % (2 * np.pi) - np.pi
        return np.concatenate([*frames, [self.cmd, 0.0, 0.0], [np.sin(ph), np.cos(ph)], [np.sin(e), np.cos(e)],
                               self.ref_targets(self.phase, self.t) - self.home, [self.ref_amp]])

    # ------------------------------------------------------------------ one control tick
    def act(self):
        """Policy action for the current observation -> (joint targets rad, info)."""
        if getattr(self.actor, 'needs_time', False):      # V13: composite walkers take the time since walking started
            action, raw = self.actor(self.obs, self.t)
        else:
            action, raw = self.actor(self.obs)
        self.last_action = action
        self.res_f = self.res_filter * action + (1 - self.res_filter) * self.res_f
        q_ref = self.ref_targets(self.phase, self.t)
        target = np.clip(q_ref + self.res_scale * self.res_f, self.lo, self.hi)
        return target, {'action': action, 'raw_action': raw, 'q_ref': q_ref, 'phase': self.phase % 1.0, 't': self.t}

    def advance(self, grav, gyro, q, qd, yaw):
        """After the targets were (or, in dry-run, would have been) applied: advance time and the gait clock,
        record the new sensor reading, build the next observation."""
        self.t += self.dt
        self.phase += self.dt / self.params.period
        self.yaw = float(yaw)
        self.sensor_buf.append(self._frame(grav, gyro, q, qd))
        self.action_buf.append(self.last_action)
        self.obs = self.observation()
        return self.obs
