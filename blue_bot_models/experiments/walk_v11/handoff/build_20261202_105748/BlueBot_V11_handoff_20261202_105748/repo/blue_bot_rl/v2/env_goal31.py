"""Goal V3.1: learn speed control and stopping WITHOUT destroying Goal V2's walking. SIMULATION ONLY.
Same observation and action spaces as Goal V2 / V3 (initialised from Goal V2's best policy).

Goal V3 post-mortem (results/v31/GOAL_V3_POSTMORTEM.md, measured with scripts/v31_diagnose_v3.py) -> design:
 1. V3's new penalties entered the MULTIPLICATIVE reward (alive + task) * exp(-penalty) unbounded: stop_vel averaged
    130 / step on the unchanged Goal V2 policy, lat_vel_mm 5-7 -> 57-74 % of steps had their whole reward scaled below
    5 % (Goal V2 env: 0.2 %). Here every new penalty is BOUNDED (cap * tanh(x / cap)), the total new-penalty budget is
    <= 0.4 (reward scale >= 0.67), and it is multiplied by the introduction level.
 2. V3's goal progress (positive part capped at the commanded step) turned the oscillating stepping motion into a NET
    PENALTY: -1.11 / step whenever the command was 0. Here the cap is applied to the cycle-averaged forward speed
    (vx_avg, the oscillation is filtered out), blended in with the level: level 0 = Goal V2's progress exactly.
 3. The gait gate faded the reference to the crouch in EVERY episode and the policy observes the reference: Goal V2
    with the gate ON went from 4 -> 21 % unsafe (1 m goal) and 0-8 -> 58 % (velocity sequences). Here the gate is used
    in a FRACTION of episodes (level * p_gate_max) with a slower fade; the rest keeps Goal V2's reference unchanged.
 4. Velocity-sequence episodes (63 % of their time at command 0) were half of all episodes. Here they are
    level * p_velocity_max (<= 40 %), so >= 60 % of episodes are Goal V2's own goal task (100 % at level 0).
 5. The physics level is FROZEN (it fell 1.0 -> 0.0 by 2.5M steps only because the policy failed: physics_down_unsafe).
 6. Ankle joint-limit violations (both ankles below the -19.8 deg floor with the target INSIDE the limit, i.e. pushed
    there by load): a small barrier on the MEASURED ankle angle starting 2 deg above the floor (not level-scaled).
The level (0..1) is raised by the protected evaluation gate (callbacks_goal31.GoalV31Gate) only while every
checkpoint preserves Goal V2's gait, balance and safety; it is lowered after a failure.
"""
import math

import numpy as np

from blue_bot_rl.v2.command_seq import CommandSequence
from blue_bot_rl.v2.env_goal import BlueBotGoalEnv
from blue_bot_rl.v2.env_goal3 import BlueBotGoal3Env, _SeqCtrl, make_goal3

GOAL31 = dict(level=0.0, p_velocity_max=0.4, p_gate_max=0.5, gate_fade_s=1.5,
              goal_vmax_min=0.03, goal_accel=(0.008, 0.015),
              vel_v_min=0.02, vel_weights=(0.4, 0.3, 0.2, 0.1), vel_hold_s=(1.0, 3.0),
              progress_margin=0.005, vel_track=0.5, dist_track=0.5,
              lat_vel_scale=0.02, lat_vel_cap=0.15, stop_vel_scale=0.02, stop_vel_cap=0.15,
              stop_dist_free=0.03, stop_dist_scale=0.10, stop_dist_cap=0.10, stop_settle_s=1.0,
              ankle_margin=1.0, ankle_margin_deg=2.0, physics_freeze=1.0)
NEW_PENALTIES = ('lat_vel_mm', 'stop_vel', 'stop_dist')


def make_goal31(cfg2, hw=None, overrides=None, episode_seconds=40.0):
    """Goal V3 environment base (V2 physics, curriculum, heading terms, hardware model) + the V3.1 settings."""
    g31 = {**GOAL31, **(overrides or {})}
    make_goal3(cfg2, hw=hw, overrides={'gate_fade_s': g31['gate_fade_s'], 'stop_settle_s': g31['stop_settle_s']},
               episode_seconds=episode_seconds)
    cfg2.robust['goal31'] = g31
    return cfg2


def bounded(x, cap):
    return cap * math.tanh(x / cap) if cap > 0 else 0.0


class BlueBotGoal31Env(BlueBotGoal3Env):
    def __init__(self, config=None):
        super().__init__(config)
        self.g31 = {**GOAL31, **self.rb.get('goal31', {})}
        self.lam = float(self.g31['level'])
        self.gated = False
        if self.g31['physics_freeze'] is not None:
            self.physics_level = float(self.g31['physics_freeze'])
        lo = math.radians(self.rb.get('ankle_min_deg', -19.8))
        self._ankle_idx = np.array([3, 7])
        self._ankle_lo = np.maximum(self.joint_lo[self._ankle_idx], lo)

    def set_v31_level(self, lam):
        self.lam = float(np.clip(lam, 0.0, 1.0))
        return self.lam

    # ------------------------------------------------------------------ episode
    def _start_episode(self, options):
        options = dict(options)
        g31, lam = self.g31, self.lam
        if self.eval_case is None:                          # training: the level decides how much is new
            rng = self.np_random
            if options.get('mode') is None:
                options['mode'] = 'velocity' if rng.uniform() < lam * g31['p_velocity_max'] else 'goal'
            self.gated = bool(rng.uniform() < lam * g31['p_gate_max'])
            vmin = 0.05 - lam * (0.05 - g31['goal_vmax_min'])
            a_lo, a_hi = g31['goal_accel']
            self.g3 = {**self.g3, 'gate': self.gated, 'goal_vmax': (vmin, 0.05),
                       'goal_accel': (0.01 - lam * (0.01 - a_lo), 0.01 + lam * (a_hi - 0.01))}
        else:
            self.gated = True if self.eval_gate is None else bool(self.eval_gate)
        out = super()._start_episode(options)
        if self.mode == 'velocity' and self.eval_case is None:
            seq = CommandSequence(self.np_random, self.cfg.episode_seconds, v_min=g31['vel_v_min'], hold_s=tuple(g31['vel_hold_s']),
                                  weights=tuple(g31['vel_weights']))
            self.ctrl = _SeqCtrl(seq)
        return out

    def _curriculum_v2(self, m):
        super()._curriculum_v2(m)
        if self.g31['physics_freeze'] is not None:
            self.physics_level = float(self.g31['physics_freeze'])

    # ------------------------------------------------------------------ rewards
    def extra_task_terms(self, s, w):
        g31, lam, g3, dt = self.g31, self.lam, self.g3, self.dt
        out = BlueBotGoalEnv.extra_task_terms(self, s, w)         # robust terms + Goal V2 progress / success / stay
        cmd = float(s.cmd[0])
        if self.mode == 'velocity':
            out['progress'] = out['success'] = out['stay'] = 0.0
        else:
            capped = self.g['progress'] * float(np.clip(min(float(self.v2.vx_avg), cmd + g31['progress_margin']) / self.g['v_max'], -1.0, 1.5))
            out['progress'] = (1.0 - lam) * out['progress'] + lam * capped
        v3 = self.v3
        v3['e_dist'] = v3['e_dist'] * math.exp(-dt / g3['dist_tau_s']) + (cmd - float(s.vx)) * dt
        out['vel_track'] = lam * g31['vel_track'] * math.exp(-((float(self.v2.vx_avg) - cmd) / g3['vel_sigma']) ** 2)
        out['dist_track'] = lam * g31['dist_track'] * math.exp(-(v3['e_dist'] / g3['dist_sigma']) ** 2)
        return out

    def extra_penalty_terms(self, s, w):
        g31, lam, v3 = self.g31, self.lam, self.v3
        out = BlueBotGoalEnv.extra_penalty_terms(self, s, w)      # Goal V2: heading barrier, yaw rate, residual asymmetry
        out['lat_vel_mm'] = lam * bounded((float(self.v2.vy_avg) / g31['lat_vel_scale']) ** 2, g31['lat_vel_cap'])
        stop_vel = stop_dist = 0.0
        if float(s.cmd[0]) <= 1e-3 and v3['zero_t'] >= g31['stop_settle_s'] and v3['stop_xy'] is not None:
            sp = math.hypot(float(self.v2.vx_avg), float(self.v2.vy_avg))
            stop_vel = bounded((sp / g31['stop_vel_scale']) ** 2, g31['stop_vel_cap'])
            dd = float(np.linalg.norm(self.data.qpos[0:2] - v3['stop_xy']))
            stop_dist = bounded(max(dd - g31['stop_dist_free'], 0.0) / g31['stop_dist_scale'], g31['stop_dist_cap'])
        out['stop_vel'], out['stop_dist'] = lam * stop_vel, lam * stop_dist
        m = math.radians(g31['ankle_margin_deg'])
        q = self.data.qpos[self.qpos_idx][self._ankle_idx]
        out['ankle_margin'] = g31['ankle_margin'] * float(np.sum((np.maximum(self._ankle_lo + m - q, 0.0) / m) ** 2))
        return out

    # ------------------------------------------------------------------ curriculum state (saved with checkpoints)
    def curriculum_state(self):
        st = super().curriculum_state()
        st['v31_level'] = float(self.lam)
        return st

    def set_curriculum_state(self, state):
        super().set_curriculum_state(state)
        if 'v31_level' in state:
            self.lam = float(state['v31_level'])
        if self.g31['physics_freeze'] is not None:
            self.physics_level = float(self.g31['physics_freeze'])
