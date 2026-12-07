"""Target-reaching training environment: walk to a target D m straight ahead, stop there, stay. Builds on the robust
hardware model (env_robust.py). SIMULATION ONLY.

Architecture (no new observations; resumes from earlier v2 checkpoints):
  * a deterministic GOAL CONTROLLER turns the target distance into the existing speed command. It is open loop
    (integrates its own commanded speed: accelerate and decelerate at 0.01 m/s^2, cruise at 0.05 m/s - 1 m takes
    25 s ideally; 0 m/s once the integrated distance reaches the target) and keeps the start heading. The robot has no
    position sensor, so the same controller runs unchanged on the Pi;
  * PPO is rewarded with the robot's TRUE world-frame position: progress toward the target (world distance decrease),
    a success bonus for staying within 10 cm for >= 1 s while upright, then a stay reward. The real floor-trial STOP
    RULES terminate the episode like a fall: tilt > 15 deg, body rotation > 3 rad/s, heading error > 20 deg.
Forward axis: the env's heading convention, ahead = (cos h0, sin h0) at the episode start (h0 = start heading).

goal['version'] selects the behaviour (configs saved before version 2 keep version 1 exactly):
  1  (walk_v2_goal_5m)  single-distance level curriculum (advance at 70 %), CoM fore-aft -35..+10 mm on top of
                        per-joint zero errors +-2.9 deg - some starts were physically unrecoverable.
  2  (next run)         * BACKWARD-FALL CASE fitted on NOMINAL physics to the real trace (pi_floor_logs/
                          ppo_floor_20261120_165801): CoM 30 mm behind, both ankles +0.5 deg plantar zero error,
                          IMU reading 2 deg nose-down, servo fit to the real log (kp x0.7, 0.03 Nm joint friction)
                          -> IMU static pitch -1.87 deg (real -1.9), backward instability at 1.3-1.7 s (real 1.1 s);
                        * training physics: plausible variants of it (jittered fitted case with probability
                          0.10 -> 0.25) + general randomization whose offsets grow with a PHYSICS LEVEL d (0..1) that
                          rises with success and falls with unsafe episodes; the combined backward lean
                          (0.096 deg/mm CoM-back + 1.5 deg/deg ankle-plantar) is capped at 1.5 + 2.5 d deg
                          (<= 4.0 = fitted case + 10 %), so no start is more severe than the real robot;
                        * MIXED-DISTANCE curriculum: 0.25 / 0.5 / 1.0 m shares move from (0.45, 0.35, 0.20) to
                          (0.15, 0.20, 0.65); the mix advances every window regardless (never stuck) and faster
                          when 0.5 m succeeds >= 50 %; success tracked per distance;
                        * heading / steering: heading barrier beyond 10 deg (well before the 20 deg stop), yaw-rate
                          damping, and a penalty on a PERSISTENT left-right hip-pitch residual bias (cycle-averaged;
                          the alternating gait itself is not penalized).
"""
import math

import numpy as np

import blue_bot_rl.robot as R
from blue_bot_rl.v2.env_robust import BlueBotRobustEnv, make_robust

GOAL_DEFAULTS = dict(distances=(0.25, 0.5, 1.0), level_start=0, mix_lower=0.2, window=20, advance_at=0.7,
                     v_max=0.05, accel=0.01, decel=0.01, success_radius=0.10, hold_s=1.0, after_success_s=3.0,
                     progress=3.0, success_bonus=50.0, stay=0.5, stop_tilt_deg=15.0, stop_gyro=3.0, stop_heading_deg=20.0,
                     com_fore_aft=(-0.035, 0.010))
GOAL_RANDOMIZATION = dict(joint_offset=0.05, imu_tilt_bias_deg=2.5)

BACKFALL_FIT = dict(com_mm=-30.0, ankle_deg=0.5, imu_pitch_deg=-2.0, kp_scale=0.7, frictionloss_nm=0.03)
GOAL_V2 = dict(version=2, window=10, ema=0.1,
               mix_start=(0.45, 0.35, 0.20), mix_end=(0.15, 0.20, 0.65), mix_step=0.05, mix_bonus=0.05, mix_bonus_at=0.5,
               physics_start=0.3, physics_step=0.1, physics_up_success=0.5, physics_up_unsafe=0.35, physics_down_unsafe=0.6,
               com_back_mm=(10.0, 35.0), com_fwd_mm=10.0, ankle_lo_deg=(-0.5, -1.0), ankle_hi_deg=(0.5, 1.5),
               imu_pitch_deg=(1.0, 2.5), lean_cap_deg=(1.5, 4.0), lean_per_mm=0.096, lean_per_ankle_deg=1.5,
               backfall_prob=(0.10, 0.25), backfall=BACKFALL_FIT, backfall_jitter=dict(com_mm=5.0, ankle_deg=0.3, imu_pitch_deg=0.5),
               heading_barrier=3.0, heading_barrier_start_deg=10.0, yaw_rate=0.5, residual_asym=0.5, residual_asym_rad=0.05)
V2_RANDOMIZATION = dict(joint_offset=0.02, imu_tilt_bias_deg=1.0, com_offset=0.01)
V2_REWARDS = dict(yaw=4.0, lateral_offset=8.0, lateral_velocity=6.0)


def make_goal(cfg2, overrides=None, episode_seconds=40.0, version=None):
    """version None: keep the config's own version (1 if it has none); 2: switch to the version-2 behaviour."""
    make_robust(cfg2)
    old = cfg2.robust.get('goal', {})
    version = version or old.get('version', 1)
    g = {**GOAL_DEFAULTS, **old}
    if version >= 2:
        g = {**g, **GOAL_V2, **{k: v for k, v in old.items() if old.get('version', 1) >= 2}}
        for k, v in V2_RANDOMIZATION.items():
            setattr(cfg2.base.randomization, k, v)
        if old.get('version', 1) < 2:
            for k, v in V2_REWARDS.items():
                setattr(cfg2.rewards, k, v)
    else:
        for k, v in GOAL_RANDOMIZATION.items():
            setattr(cfg2.base.randomization, k, v)
    cfg2.robust['goal'] = {**g, **(overrides or {})}
    cfg2.base.episode_seconds = episode_seconds
    return cfg2


def imu_pitch_rot(deg):
    """Rotation applied to the true gravity/gyro (domain.imu_tilt). Negative = the IMU reads nose-DOWN by |deg|."""
    a = math.radians(deg)
    return np.array([[math.cos(a), 0, math.sin(a)], [0, 1, 0], [-math.sin(a), 0, math.cos(a)]])


class GoalController:
    """Open-loop distance controller (identical logic for the robot): speed command from the integrated command."""

    def __init__(self, g, distance):
        self.g, self.D, self.est, self.v = g, distance, 0.0, 0.0

    def step(self, dt):
        rem = self.D - self.est
        want = min(self.g['v_max'], math.sqrt(2.0 * self.g['decel'] * max(rem, 0.0)))   # constant-deceleration stop
        if rem <= 0.002:
            want = 0.0
        self.v += float(np.clip(want - self.v, -self.g['accel'] * dt, self.g['accel'] * dt))
        self.v = max(self.v, 0.0)
        self.est += self.v * dt
        return self.v


class BlueBotGoalEnv(BlueBotRobustEnv):
    def __init__(self, config=None):
        super().__init__(config)
        self.g = {**GOAL_DEFAULTS, **self.rb.get('goal', {})}
        self.v2goal = self.g.get('version', 1) >= 2
        self.goal_level = int(self.g['level_start'])
        self.goal_tally = np.zeros(2)
        self.eval_distance = None            # fixed distance (evaluation)
        self.eval_case = None                # None (training) | 'randomized' (physics level 1) | 'backfall' (fitted)
        # version-2 curriculum state (per worker)
        self.mix_c = 0.0
        self.physics_level = float(self.g.get('physics_start', 0.0))
        self.succ_ema = {float(d): 0.0 for d in self.g['distances']}
        self.win = np.zeros(3)               # episodes, successes, unsafe

    # ------------------------------------------------------------------ episode
    def _start_episode(self, options):
        options = dict(options)
        dist = options.pop('target_m', None)
        options['speed'] = 0.0                     # the goal controller sets the command every step
        out = super()._start_episode(options)
        self.command.fixed = False
        rng = self.np_random
        if dist is None:
            dist = self._sample_distance(rng)
        self.phys = {'case': 'nominal', 'com_mm': 0.0, 'ankle_deg': 0.0, 'imu_pitch_deg': 0.0, 'lean_deg': 0.0}
        if self.v2goal:
            self._apply_physics_v2(rng)
        elif self.cfg.randomization.enabled:       # version 1: CoM fore-aft offset (robot forward axis, body frame)
            self.model.body_ipos[self.root] += rng.uniform(*self.g['com_fore_aft']) * R.BODY_FROM_ROBOT[:, 0]
        h0 = self.command.heading_target
        self.ahead = np.array([math.cos(h0), math.sin(h0)])
        self.start_xy = self.data.qpos[0:2].copy()
        self.target = self.start_xy + dist * self.ahead
        self.ctrl = GoalController(self.g, dist)
        self.goal = {'D': dist, 'd_prev': dist, 'hold': 0.0, 'success_t': None, 'max_heading': 0.0, 'stop': None,
                     'asym_sum': 0.0, 'asym_n': 0, 'max_back_tilt': 0.0, 'lim_ticks': 0, 'res_asym': 0.0}
        return out

    def _sample_distance(self, rng):
        ds = self.g['distances']
        if not self.v2goal:
            lvl = self.goal_level
            if lvl > 0 and rng.uniform() < self.g['mix_lower']:
                lvl = int(rng.integers(0, lvl))
            return float(ds[lvl])
        w = (1 - self.mix_c) * np.asarray(self.g['mix_start']) + self.mix_c * np.asarray(self.g['mix_end'])
        return float(ds[int(rng.choice(len(ds), p=w / w.sum()))])

    def _apply_physics_v2(self, rng):
        g, sv = self.g, self.servo
        fwd = R.BODY_FROM_ROBOT[:, 0]
        lerp = lambda pair, d: pair[0] + d * (pair[1] - pair[0])
        if self.eval_case == 'backfall' or (self.eval_case is None and self.cfg.randomization.enabled
                                            and rng.uniform() < lerp(g['backfall_prob'], self.physics_level)):
            b, j = g['backfall'], g['backfall_jitter']
            exact = self.eval_case == 'backfall'
            jit = (lambda k: 0.0) if exact else (lambda k: rng.uniform(-j[k], j[k]))
            com, ankle, pitch = b['com_mm'] + jit('com_mm'), b['ankle_deg'] + jit('ankle_deg'), b['imu_pitch_deg'] + jit('imu_pitch_deg')
            com, ankle = self._cap_lean(com, ankle, g['lean_cap_deg'][1])
            sv.kp = self.cfg.robot.kp * b['kp_scale'] * (np.ones(self.nu) if exact else rng.uniform(0.95, 1.05, self.nu))
            self.model.dof_frictionloss[self.dof_idx] = b['frictionloss_nm']
            if exact:
                sv.joint_offset = np.zeros(self.nu)
                self.domain.imu_tilt = np.eye(3)
            case = 'backfall'
        elif self.cfg.randomization.enabled:
            d = 1.0 if self.eval_case == 'randomized' else self.physics_level
            com = rng.uniform(-lerp(g['com_back_mm'], d), g['com_fwd_mm'])
            ankle = rng.uniform(lerp(g['ankle_lo_deg'], d), lerp(g['ankle_hi_deg'], d))
            p = lerp(g['imu_pitch_deg'], d)
            pitch = rng.uniform(-p, p)
            com, ankle = self._cap_lean(com, ankle, lerp(g['lean_cap_deg'], d))
            case = 'randomized'
        else:
            return
        self.model.body_ipos[self.root] += com / 1000.0 * fwd
        sv.joint_offset = np.array(sv.joint_offset, float)
        sv.joint_offset[[3, 7]] += math.radians(ankle)
        self.domain.imu_tilt = imu_pitch_rot(pitch) @ self.domain.imu_tilt
        self.phys = {'case': case, 'com_mm': com, 'ankle_deg': ankle, 'imu_pitch_deg': pitch,
                     'lean_deg': self._lean(com, ankle)}

    def _lean(self, com, ankle):
        return self.g['lean_per_mm'] * max(-com, 0.0) + self.g['lean_per_ankle_deg'] * max(ankle, 0.0)

    def _cap_lean(self, com, ankle, cap):
        """Scale the backward parts (CoM behind, ankle plantar) so the static-lean equivalent stays <= cap."""
        lean = self._lean(com, ankle)
        if lean > cap > 0:
            k = cap / lean
            com = com * k if com < 0 else com
            ankle = ankle * k if ankle > 0 else ankle
        return com, ankle

    def target_distance(self):
        return float(np.linalg.norm(self.data.qpos[0:2] - self.target))

    # ------------------------------------------------------------------ step: goal command, stop rules, success
    def step(self, action):
        self.command.vec[0] = self.ctrl.step(self.dt)
        obs, reward, terminated, truncated, info = super().step(action)
        g, ep = self.goal, self.episode
        grav = self.gravity_robot()
        tilt = math.degrees(math.acos(float(np.clip(-grav[2], -1, 1))))
        head = abs(math.degrees(self.heading_error()))
        g['max_heading'] = max(g['max_heading'], head)
        g['max_back_tilt'] = max(g['max_back_tilt'], -math.degrees(math.atan2(grav[0], -grav[2])))   # nose-up = backward
        if ep.t > 1.0:                                       # commanded left-right hip-pitch asymmetry (steering)
            tq = self.episode.target_buf[-1]
            g['asym_sum'] += abs(math.degrees(tq[1] - tq[5]))
            g['asym_n'] += 1
        q = self.data.qpos[self.qpos_idx]
        lim = math.radians(1.0)
        g['lim_ticks'] += int(np.any(q < self.joint_lo - lim) or np.any(q > self.joint_hi + lim))
        stop = None
        if tilt > self.g['stop_tilt_deg']:
            stop = 'tilt'
        elif float(np.linalg.norm(self.gyro_robot())) > self.g['stop_gyro']:
            stop = 'gyro'
        elif head > self.g['stop_heading_deg']:
            stop = 'heading'
        if g['success_t'] is not None and ep.t - g['success_t'] >= self.g['after_success_s']:
            truncated = True
        if stop and not terminated:
            g['stop'] = stop
            terminated = True
            reward += self.cfg2.rewards.termination
        if (terminated or truncated) and 'goal_metrics' not in info:
            m = info.get('episode_metrics') or self.episode_metrics_v2(fell=bool(stop) or info.get('fell', 0) > 0,
                                                                     broke=info.get('broke', 0) > 0)
            m = dict(m)
            moved = self.data.qpos[0:2] - self.start_xy
            m.update({'target_m': g['D'], 'reached': float(g['success_t'] is not None),
                      'time_to_target_s': (g['success_t'] - self.g['hold_s']) if g['success_t'] is not None else float('nan'),
                      'final_distance_m': self.target_distance(), 'forward_disp_m': float(self.ahead @ moved),
                      'lateral_disp_m': float(np.array([-self.ahead[1], self.ahead[0]]) @ moved),
                      'max_heading_dev_deg': g['max_heading'], 'lr_asym_deg': g['asym_sum'] / max(g['asym_n'], 1),
                      'max_back_tilt_deg': g['max_back_tilt'], 'lim_viol_ticks': float(g['lim_ticks']),
                      'goal_level': float(self.goal_level), 'mix_c': float(self.mix_c),
                      'physics_level': float(self.physics_level), 'backfall_case': float(self.phys['case'] == 'backfall'),
                      'start_lean_eq_deg': float(self.phys['lean_deg']),
                      **{f'stop_{k}': float(g['stop'] == k) for k in ('tilt', 'gyro', 'heading')}})
            info['episode_metrics'] = m
            info['goal_metrics'] = True
            if self.eval_case is None:
                (self._curriculum_v2 if self.v2goal else self._goal_curriculum)(m)
        return obs, reward, terminated, truncated, info

    def extra_task_terms(self, s, w):
        out = super().extra_task_terms(s, w)
        g, gc, ep = self.goal, self.g, self.episode
        d = self.target_distance()
        out['progress'] = gc['progress'] * float(np.clip((g['d_prev'] - d) / (gc['v_max'] * self.dt), -1.0, 1.5))
        g['d_prev'] = d
        upright = -self.gravity_robot()[2] > math.cos(math.radians(10))
        if d < gc['success_radius'] and upright:
            g['hold'] += self.dt
        else:
            g['hold'] = 0.0
        out['success'] = 0.0
        if g['success_t'] is None and g['hold'] >= gc['hold_s']:
            g['success_t'] = ep.t + self.dt
            out['success'] = gc['success_bonus']
        out['stay'] = (gc['stay'] if d < gc['success_radius'] else -gc['stay']) if g['success_t'] is not None else 0.0
        return out

    def extra_penalty_terms(self, s, w):
        """Version 2 only: keep away from the heading stop, damp turning, no persistent steering bias."""
        if not self.v2goal:
            return {}
        gc, g = self.g, self.goal
        head = abs(math.degrees(s.yaw_err))
        start = gc['heading_barrier_start_deg']
        barrier = gc['heading_barrier'] * (max(head - start, 0.0) / start) ** 2
        yaw_rate = gc['yaw_rate'] * float(self.gyro_robot()[2]) ** 2
        k = self.dt / max(self.cfg2.reference.period, self.dt)                  # cycle average: the gait cancels out
        rs = self.cfg2.residual.residual_scale
        g['res_asym'] += k * (rs * float(self.v2.res_f[1] - self.v2.res_f[5]) - g['res_asym'])
        asym = gc['residual_asym'] * (g['res_asym'] / gc['residual_asym_rad']) ** 2
        return {'heading_barrier': barrier, 'yaw_rate': yaw_rate, 'residual_asym': asym}

    # ------------------------------------------------------------------ curricula
    def _goal_curriculum(self, m):
        """Version 1: single-distance level (advance at 70 %)."""
        if m['target_m'] != self.g['distances'][self.goal_level]:
            return
        self.goal_tally += (m['reached'], 1.0)
        if self.goal_tally[1] >= self.g['window']:
            if self.goal_tally[0] / self.goal_tally[1] >= self.g['advance_at']:
                self.goal_level = min(self.goal_level + 1, len(self.g['distances']) - 1)
            self.goal_tally[:] = 0.0

    def _curriculum_v2(self, m):
        """Version 2: distance mix advances every window (faster when 0.5 m works); physics level follows safety."""
        g = self.g
        d = float(m['target_m'])
        if d in self.succ_ema:
            self.succ_ema[d] += g['ema'] * (m['reached'] - self.succ_ema[d])
        unsafe = float(max(m['fell'], m['broke'], m['stop_tilt'], m['stop_gyro'], m['stop_heading']))
        self.win += (1.0, m['reached'], unsafe)
        if self.win[0] < g['window']:
            return
        n, succ, uns = self.win
        self.win[:] = 0.0
        bonus = g['mix_bonus'] if self.succ_ema.get(0.5, 0.0) >= g['mix_bonus_at'] else 0.0
        self.mix_c = min(1.0, self.mix_c + g['mix_step'] + bonus)
        if succ / n >= g['physics_up_success'] and uns / n <= g['physics_up_unsafe']:
            self.physics_level = min(1.0, self.physics_level + g['physics_step'])
        elif uns / n >= g['physics_down_unsafe']:
            self.physics_level = max(0.0, self.physics_level - g['physics_step'])

    def curriculum_state(self):
        st = super().curriculum_state()
        st['goal_level'] = int(self.goal_level)
        if self.v2goal:
            st.update({'mix_c': float(self.mix_c), 'physics_level': float(self.physics_level),
                       'success_ema': {str(k): float(v) for k, v in self.succ_ema.items()}})
        return st

    def set_curriculum_state(self, state):
        super().set_curriculum_state(state)
        if 'goal_level' in state:
            self.goal_level = int(state['goal_level'])
        if self.v2goal:
            self.mix_c = float(state.get('mix_c', self.mix_c))
            self.physics_level = float(state.get('physics_level', self.physics_level))
            for k, v in (state.get('success_ema') or {}).items():
                self.succ_ema[float(k)] = float(v)
