"""V06-C Progressive Acceleration: training environment (SIMULATION ONLY).

Base: V06-B3's environment (b3/b3_env.V06B3Env: frozen V05-A + frozen V06-A2 startup correction + trainable cruising residual
gated by 1 - w(t); V06-A2's start states and startup / hand-over costs; V05Env's full reward incl. the V04 touchdown terms; correlated
stiff/slow actuator corner at 0.30 (experiment A's setting, the one that mastered 0.070); every limit and stop unchanged).

What V06-C adds: SPEED SCHEDULES inside an episode (ScheduleController, same interface as the goal controller: step(dt) -> command,
`est` = integrated commanded distance, distance-based constant-deceleration stop at the goal) and a stage-dependent mix of episodes:

  stage target v, mastered speeds M (0.070 at the start; each newly mastered stage is added):
    steady_target   0.45   ramp from 0 to v (V05's time-scaled ramp, 0.01 x v / 0.05 m/s^2) and walk at v
    near_target     0.15   steady at U(v - 0.005, v)
    rehearsal       0.15   steady at a mastered speed (uniform over M) - prevents forgetting
    transition      0.25   ramp to v_a, hold U(4, 8) s, ramp at U(0.005, 0.015) m/s^2 to v_b, then walk at v_b (>= 6 s before the goal)
                           v_a in M (or 0.065), v_b = v with p 0.7, otherwise another speed in M (incl. decelerations)
  Transition episodes use a 2.0 m goal so the second speed is held for several strides; steady episodes keep the curriculum's
  0.25 / 0.5 / 1.0 m goals. The progress term's normaliser follows the CURRENT scheduled speed (g['v_max'] per step), so walking at the
  commanded speed pays the same in every segment.
The schedule is commanded through the same speed channel the robot's goal controller uses (the command in the observation): nothing
new is observed; every input is available on the Pi.
"""
import math
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
V6 = HERE.parent
for p in (str(V6), str(V6 / 'a2'), str(V6 / 'b'), str(V6 / 'b3'), str(HERE)):
    if p not in sys.path:
        sys.path.insert(0, p)
from b3_env import V06B3Env  # noqa: E402

CENV = dict(p_steady=0.45, p_near=0.15, p_rehearse=0.15, p_transition=0.25, near_width=0.005, hold_s=(4.0, 8.0), trans_accel=(0.005, 0.015),
            p_to_target=0.7, transition_goal_m=2.0, low_speed=0.065, base_accel=0.01, base_v=0.05)


class ScheduleController:
    """Piecewise speed schedule. segments = [(v, hold_s), ...] (the last hold may be inf); accels = per-transition ramp rate
    (first entry = the initial ramp from 0). Stops at the goal like the goal controller (constant deceleration `decel`)."""

    def __init__(self, g, distance, segments, accels, decel):
        self.g, self.D, self.segments, self.accels, self.decel = g, float(distance), list(segments), list(accels), float(decel)
        self.est, self.v, self.t, self.i, self.t_seg = 0.0, 0.0, 0.0, 0, 0.0
        self.switch_t = []                                  # times at which a new segment's ramp started (evaluation)

    def target(self):
        return self.segments[self.i][0]

    def step(self, dt):
        self.t += dt
        v_t, hold = self.segments[self.i]
        if abs(self.v - v_t) < 1e-9:
            self.t_seg += dt
            if self.t_seg >= hold and self.i + 1 < len(self.segments):
                self.i, self.t_seg = self.i + 1, 0.0
                self.switch_t.append(self.t)
        v_t = self.segments[self.i][0]
        rem = self.D - self.est
        want = min(v_t, math.sqrt(2.0 * self.decel * max(rem, 0.0)))
        if rem <= 0.002:
            want = 0.0
        a = self.accels[min(self.i, len(self.accels) - 1)]
        self.v += float(np.clip(want - self.v, -max(a, self.decel) * dt, a * dt))
        self.v = max(self.v, 0.0)
        self.est += self.v * dt
        return self.v


def make_schedule(g, D, v_a, v_b, hold_a, accel_ab, base_accel=0.01, base_v=0.05):
    a0 = base_accel * v_a / base_v
    return ScheduleController({**g}, D, [(v_a, hold_a), (v_b, float('inf'))], [a0, accel_ab], decel=base_accel * max(v_a, v_b) / base_v)


class V06CEnv(V06B3Env):
    def __init__(self, cfg_d, overrides=None):
        super().__init__(cfg_d)
        self.cenv = {**CENV, **(cfg_d.get('robust', {}).get('v06c', {}).get('env', {}) or {}), **(overrides or {})}
        self.mastered = [0.070]
        self.ep_kind = 'steady'

    def set_stage(self, target, mastered):
        self.b3['target'] = float(target)
        self.mastered = sorted({float(x) for x in mastered})
        return {'target': self.b3['target'], 'mastered': self.mastered}

    def stage_state(self):
        return {'target': self.b3['target'], 'mastered': self.mastered, 'corner_p': float(self.env.v03['corner_p'])}

    def reset(self, *, seed=None, options=None):
        obs, info = super(V06B3Env, self).reset(seed=seed, options=options)       # V06BResEnv.reset (start states), skip B3's speed draw
        e = self.env
        self._corner_ep = bool(getattr(e, 'v03_phys', {}).get('corner', False))
        if not (e.mode == 'goal' and e.eval_case is None):
            return obs, info
        from blue_bot_rl.v2.env_goal import GoalController
        c, rng, v = self.cenv, e.np_random, self.b3['target']
        u = rng.uniform()
        M = self.mastered or [0.070]
        ba = c['base_accel'] / c['base_v']
        if u < c['p_steady'] + c['p_near'] + c['p_rehearse']:
            if u < c['p_steady']:
                vs, self.ep_kind = v, 'steady'
            elif u < c['p_steady'] + c['p_near']:
                vs, self.ep_kind = float(rng.uniform(v - c['near_width'], v)), 'near'
            else:
                vs, self.ep_kind = float(M[int(rng.integers(len(M)))]), 'rehearsal'
            e.v_ep = vs
            e.ctrl = GoalController({**e.g, 'v_max': vs, 'accel': ba * vs, 'decel': ba * vs}, e.goal['D'])
            e.g['v_max'] = vs
        else:
            pool_a = sorted(set(M) | {c['low_speed']})
            v_a = float(pool_a[int(rng.integers(len(pool_a)))])
            if rng.uniform() < c['p_to_target'] or len(M) < 2:
                v_b = v
            else:
                others = [x for x in M if abs(x - v_a) > 1e-9] or [v]
                v_b = float(others[int(rng.integers(len(others)))])
            if abs(v_b - v_a) < 1e-9:
                v_b = v
            D = c['transition_goal_m']
            e.goal['D'] = D
            e.target = e.start_xy + D * e.ahead
            e.goal['d_prev'] = float(np.linalg.norm(e.data.qpos[0:2] - e.target))
            e.ctrl = make_schedule(e.g, D, v_a, v_b, float(rng.uniform(*c['hold_s'])), float(rng.uniform(*c['trans_accel'])), c['base_accel'], c['base_v'])
            e.v_ep = v_b
            e.g['v_max'] = v_a
            self.ep_kind = 'transition'
        return obs, info

    def step(self, action):
        e = self.env
        if isinstance(getattr(e, 'ctrl', None), ScheduleController):
            e.g['v_max'] = max(0.05, e.ctrl.target())               # progress normaliser = the current scheduled speed
        obs, r, term, trunc, info = super().step(action)
        if term or trunc:
            info = dict(info)
            info.setdefault('v06', {})['ep_kind'] = self.ep_kind
            info['v06']['stage_target'] = self.b3['target']
        return obs, r, term, trunc, info
