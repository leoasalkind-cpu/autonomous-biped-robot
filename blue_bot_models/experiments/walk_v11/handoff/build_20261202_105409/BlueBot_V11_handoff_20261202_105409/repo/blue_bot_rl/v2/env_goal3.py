"""Goal V3: velocity-command locomotion controller (stand / walk / stop / resume) + goal reaching, on top of the Goal V2
environment (robust single-bus hardware model, fitted backward-fall case, physics-level curriculum, heading terms,
floor stop rules). SIMULATION ONLY. Observation and action spaces are unchanged -> initialised from Goal V2.

Why (scripts/v3_diagnose_goal2.py on Goal V2, 24 independent 1 m episodes):
  * the robot walked 17 % FASTER than commanded (0.71-1.44 x) and kept going +18 cm (up to 37 cm) after the command
    reached 0 (stepping in place creeps) -> 11 / 24 ended beyond the target; the success measure itself is correct;
  * it drifted sideways 6.4 mm/s with ~0 yaw rate (crabbing, not steering); the drift direction follows the left/right
    hip-roll servo STIFFNESS difference (corr -0.60); only 8 / 23 were within 10 cm sideways at the commanded distance;
  * the old reward could not see either: speed tracking sigma 0.03 m/s (a 17 % error costs ~2 %), lateral velocity
    penalty 6 x vy^2 (6 mm/s costs 0.0002), and goal progress paid for exceeding the command (up to 1.5 x v_max).
Changes (all on the robot's TRUE simulated motion for rewards; the policy still only sees the command + sensors):
  * episode modes: 'goal' (open-loop goal controller, randomized v_max / acceleration) and 'velocity' (randomized
    command sequences: stand->walk->stand, speed changes, walk->stop->walk, random) - command_seq.CommandSequence;
  * GaitGate: command 0 held 0.4 s -> the stepping reference fades (0.8 s) to the static crouch; walking resumes by
    fading it back in. Stepping rewards are scaled by the gate, contact_match then asks for both feet loaded;
  * vel_track: exp(-((v_avg - cmd) / 8 mm/s)^2); dist_track: exp(-(e / 2 cm)^2) on a leaky (5 s) integral of
    commanded minus true forward displacement (catches a constant speed bias and creep after stopping);
  * goal progress capped at the COMMANDED displacement (no reward for walking faster than told);
  * penalties: lateral velocity on the mm/s scale ((vy_avg / 10 mm/s)^2), stop drift while stopped (speed and
    distance from the stop position); Goal V2's heading barrier / yaw-rate / steering-bias penalties are kept.
Hardware assumptions come from a versioned file (models/hardware/*.json, blue_bot_rl/v2/hw_model.py).
"""
import math

import numpy as np

from blue_bot_rl.v2.command_seq import CommandSequence, GaitGate
from blue_bot_rl.v2.env_goal import BlueBotGoalEnv, GoalController, make_goal

GOAL3 = dict(version=3, p_velocity=0.5, episode_seconds=40.0,
             goal_vmax=(0.025, 0.05), goal_accel=(0.008, 0.02),           # training goal-controller randomization
             eval_vmax=0.05, eval_accel=0.01,                              # evaluation = Goal V2's profile
             gate_hold_s=0.4, gate_fade_s=0.8, gate=True,
             vel_track=1.0, vel_sigma=0.008, dist_track=1.0, dist_sigma=0.02, dist_tau_s=5.0,
             lat_vel=1.0, lat_vel_scale=0.010, stop_vel=1.0, stop_vel_scale=0.005, stop_dist=1.0, stop_dist_free=0.02,
             stop_dist_scale=0.05, stop_settle_s=1.0)
EVAL_SEQUENCE = ((0.0, 1.0), (0.03, 8.0), (0.0, 4.0), (0.05, 8.0), (0.0, 5.0))   # fixed walk-stop-walk test
EVAL_SEQUENCE_ACCEL = 0.01


def make_goal3(cfg2, hw=None, overrides=None, episode_seconds=40.0):
    """Goal V2 (version-2 physics, curriculum, heading terms) + V3 velocity control; hardware model from `hw`."""
    from blue_bot_rl.v2.hw_model import apply_hardware_model, load_hardware_model
    make_goal(cfg2, version=2, episode_seconds=episode_seconds)
    apply_hardware_model(cfg2, hw if isinstance(hw, dict) else load_hardware_model(hw))
    g = cfg2.robust['goal']
    g['version'] = 3
    cfg2.robust['goal3'] = {**GOAL3, **cfg2.robust.get('goal3', {}), **(overrides or {})}
    return cfg2


class _SeqCtrl:
    """Adapter so the goal env's per-step command hook can drive a CommandSequence."""
    def __init__(self, seq):
        self.seq, self.v, self.est = seq, 0.0, 0.0

    def step(self, dt):
        self.v = self.seq.step(dt)
        self.est += self.v * dt
        return self.v


class BlueBotGoal3Env(BlueBotGoalEnv):
    def __init__(self, config=None):
        super().__init__(config)
        self.g3 = {**GOAL3, **self.rb.get('goal3', {})}
        self.mode = 'goal'
        self.eval_mode = None                 # evaluation: 'goal' | 'velocity' (fixed EVAL_SEQUENCE)
        self.eval_gate = None                 # evaluation override of the gait gate (False for Goal V2 policies)
        self.gate = GaitGate(self.g3['gate_hold_s'], self.g3['gate_fade_s'], start=0.0)
        ref = self.reference
        self._ref_targets, self._ref_swing, self._ref_clear = ref.targets, ref.swing_flags, ref.desired_clearance
        ref.targets = lambda phase, speed=0.0, t=1e9, amplitude=1.0: self._ref_targets(phase, speed=speed, t=t, amplitude=amplitude * self.gate.s)
        ref.swing_flags = lambda phase: self._ref_swing(phase) & (self.gate.s > 0.5)
        ref.desired_clearance = lambda phase, t=1e9: self._ref_clear(phase, t) * self.gate.s

    # ------------------------------------------------------------------ episode
    def _start_episode(self, options):
        options = dict(options)
        rng = self.np_random
        mode = options.pop('mode', None) or self.eval_mode or ('velocity' if rng.uniform() < self.g3['p_velocity'] else 'goal')
        gate_on = self.g3['gate'] if self.eval_gate is None else self.eval_gate
        self.gate = GaitGate(self.g3['gate_hold_s'], self.g3['gate_fade_s'] if gate_on else 1e9, start=0.0 if gate_on else 1.0)
        if not gate_on:
            self.gate.hold_s = 1e9            # never fade: Goal V2 behaviour (step in place at 0 m/s)
        if mode == 'velocity':
            options.setdefault('target_m', 0.25)                  # unused (no goal terms in velocity mode)
        out = super()._start_episode(options)
        self.mode = mode
        evaluating = self.eval_case is not None
        if mode == 'velocity':
            if evaluating:
                seq = CommandSequence(rng, self.cfg.episode_seconds, accel=(EVAL_SEQUENCE_ACCEL, EVAL_SEQUENCE_ACCEL))
                seq.segments, seq.pattern = [tuple(s) for s in EVAL_SEQUENCE], 'eval_walk_stop_walk'
            else:
                seq = CommandSequence(rng, self.cfg.episode_seconds)
            self.ctrl = _SeqCtrl(seq)
            self.target = self.start_xy + 1e3 * self.ahead         # far away: no success / truncation in this mode
        else:
            gd = dict(self.g)
            if evaluating:
                gd['v_max'], gd['accel'], gd['decel'] = self.g3['eval_vmax'], self.g3['eval_accel'], self.g3['eval_accel']
            else:
                a = float(rng.uniform(*self.g3['goal_accel']))
                gd['v_max'], gd['accel'], gd['decel'] = float(rng.uniform(*self.g3['goal_vmax'])), a, a
            self.ctrl = GoalController(gd, self.goal['D'])
        self.v3 = {'e_dist': 0.0, 'cmd_int': 0.0, 'stop_xy': None, 'zero_t': 0.0, 'n': 0, 'sq_err': 0.0, 'n_move': 0,
                   'sq_err_move': 0.0, 'stop_drift_max': 0.0, 'stop_speed_sum': 0.0, 'stop_n': 0, 'lat0': 0.0,
                   'travel_after_stop': [], 'stop_fwd0': None, 'gate_sum': 0.0, 'moving_alt': 0, 'moving_t': 0.0}
        return out

    # ------------------------------------------------------------------ step
    def step(self, action):
        # the command for this step is set inside BlueBotGoalEnv.step (self.ctrl.step); the gate follows the command
        obs, reward, terminated, truncated, info = super().step(action)
        v3, dt = self.v3, self.dt
        cmd = float(self.command.vec[0])
        self.gate.step(cmd, dt)
        vx, vy = float(self.v2.vx_avg), float(self.v2.vy_avg)
        v3['n'] += 1
        v3['sq_err'] += (vx - cmd) ** 2
        v3['gate_sum'] += self.gate.s
        if cmd > 0.01 and self.episode.t > 3.0:
            v3['n_move'] += 1
            v3['sq_err_move'] += (vx - cmd) ** 2
            v3['moving_t'] += dt
            v3['moving_alt'] += int(self.tracker.new_alt_step)
        xy = self.data.qpos[0:2]
        if cmd <= 1e-3:
            v3['zero_t'] += dt
            if v3['stop_xy'] is None and v3['zero_t'] > 1e-9:
                v3['stop_xy'], v3['stop_fwd0'] = xy.copy(), float(self.ahead @ (xy - self.start_xy))
            if v3['zero_t'] >= self.g3['stop_settle_s'] and self.episode.t > 2.0:
                v3['stop_drift_max'] = max(v3['stop_drift_max'], float(np.linalg.norm(xy - v3['stop_xy'])))
                v3['stop_speed_sum'] += math.hypot(vx, vy)
                v3['stop_n'] += 1
        else:
            if v3['stop_xy'] is not None and v3['zero_t'] >= self.g3['stop_settle_s'] and self.episode.t > 2.0:
                v3['travel_after_stop'].append(float(self.ahead @ (xy - self.start_xy)) - v3['stop_fwd0'])
            v3['zero_t'], v3['stop_xy'] = 0.0, None
        if (terminated or truncated) and 'episode_metrics' in info:
            if v3['stop_xy'] is not None and v3['zero_t'] >= self.g3['stop_settle_s']:
                v3['travel_after_stop'].append(float(self.ahead @ (xy - self.start_xy)) - v3['stop_fwd0'])
            moved = xy - self.start_xy
            side = np.array([-self.ahead[1], self.ahead[0]])
            ts = max(self.episode.t, 1e-9)
            info['episode_metrics'].update({
                'mode_velocity': float(self.mode == 'velocity'),
                'vel_rmse': math.sqrt(v3['sq_err'] / max(v3['n'], 1)),
                'vel_rmse_moving': math.sqrt(v3['sq_err_move'] / v3['n_move']) if v3['n_move'] else float('nan'),
                'cmd_distance_m': float(self.ctrl.est), 'dist_error_m': float(self.ahead @ moved) - float(self.ctrl.est),
                'stop_drift_max_m': v3['stop_drift_max'],
                'stop_speed_mean': v3['stop_speed_sum'] / v3['stop_n'] if v3['stop_n'] else float('nan'),
                'travel_after_stop_m': float(np.mean(v3['travel_after_stop'])) if v3['travel_after_stop'] else float('nan'),
                'lat_rate_mm_s': 1000 * float(side @ moved) / ts, 'gate_mean': v3['gate_sum'] / max(v3['n'], 1),
                'moving_alt_per_s': v3['moving_alt'] / v3['moving_t'] if v3['moving_t'] > 0 else float('nan')})
        return obs, reward, terminated, truncated, info

    def _curriculum_v2(self, m):
        if self.mode == 'goal':                     # distance mix / physics level follow the goal episodes
            super()._curriculum_v2(m)

    # ------------------------------------------------------------------ rewards
    def task_term_scale(self):
        return {'step_event': self.gate.s, 'clearance': self.gate.s, 'step_advance': self.gate.s}

    def extra_task_terms(self, s, w):
        g, g3, dt = self.goal, self.g3, self.dt
        d_prev = g['d_prev']
        out = super().extra_task_terms(s, w)
        cmd = float(s.cmd[0])
        if self.mode == 'velocity':
            out['progress'] = out['success'] = out['stay'] = 0.0
        else:                                       # progress capped at the COMMANDED displacement this step
            d = self.target_distance()
            out['progress'] = self.g['progress'] * float(np.clip(min(d_prev - d, cmd * dt) / (self.g['v_max'] * dt), -1.0, 1.0))
        v3 = self.v3
        v3['e_dist'] = v3['e_dist'] * math.exp(-dt / g3['dist_tau_s']) + (cmd - float(s.vx)) * dt
        out['vel_track'] = g3['vel_track'] * math.exp(-((float(self.v2.vx_avg) - cmd) / g3['vel_sigma']) ** 2)
        out['dist_track'] = g3['dist_track'] * math.exp(-(v3['e_dist'] / g3['dist_sigma']) ** 2)
        return out

    def extra_penalty_terms(self, s, w):
        out = super().extra_penalty_terms(s, w)
        g3, v3 = self.g3, self.v3
        out['lat_vel_mm'] = g3['lat_vel'] * (float(self.v2.vy_avg) / g3['lat_vel_scale']) ** 2
        stop_vel = stop_dist = 0.0
        if float(s.cmd[0]) <= 1e-3 and v3['zero_t'] >= g3['stop_settle_s'] and v3['stop_xy'] is not None:
            sp = math.hypot(float(self.v2.vx_avg), float(self.v2.vy_avg))
            stop_vel = g3['stop_vel'] * (sp / g3['stop_vel_scale']) ** 2
            dd = float(np.linalg.norm(self.data.qpos[0:2] - v3['stop_xy']))
            stop_dist = g3['stop_dist'] * max(dd - g3['stop_dist_free'], 0.0) / g3['stop_dist_scale']
        out['stop_vel'], out['stop_dist'] = stop_vel, stop_dist
        return out
