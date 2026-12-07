"""V7 training / evaluation environment (SIMULATION ONLY).

V7Env = V06-B3-A's training environment (b3_env.V06B3Env, experiment A) with
  * the V06-B3-A 300K cruise residual r FROZEN inside the env (it was the trainable part of V06-B3; here it is part of the parent);
  * a new trainable residual e (the PPO learner's action) added for the whole episode with authority K7;
  * the 1.806 kg mass model (common.MASS through cfg robust.juan; the env's own per-body / CoM randomization then acts on it).
Reward = V06-B3-A's reward unchanged (V05-A's full reward + V06-A2 startup / hand-over costs while t <= 2.5 s + V06-B's small cost on r,
now a constant because r is frozen) + a small effort / smoothness cost on e (the same weights V06-B used for r), for the whole episode.

Evaluation controls (set_eval): fixed mass (placement, kg), robot start (settle on the home pose, gait phase 0, no torso kick), and a
fixed command profile (cruise speed + linear ramp accel, long goal distance so the command never brakes), fixed duration.
With action = 0 the env produces V06-B3-A's exact action sequence (the preflight checks this against V06's own composite code).
"""
import math

import numpy as np

import common as CM  # noqa: F401  (paths, mass placements, local V06A_PASSED)
import v06_startup as S
import b_common as B
from b3_env import V06B3Env


class V7Env(V06B3Env):
    def __init__(self, cfg_d, overrides=None):
        super().__init__(cfg_d, overrides=overrides)
        v7 = cfg_d.get('robust', {}).get('v7', {})
        self.k7 = float(v7.get('k7', CM.K7))
        self.w_e, self.w_e_smooth = float(v7.get('w_e', 0.02)), float(v7.get('w_e_smooth', 0.02))
        self.cruise = S.StartupModule(str(CM.PARENT_FILES['b3a_zip']))           # V06-B3-A 300K cruise residual, frozen
        self.eval_cfg = None
        self.last_parts = {}

    # ------------------------------------------------------------------ evaluation controls
    def set_eval(self, placement, kg, v, accel, seconds, settle_s=1.0):
        self.eval_cfg = dict(placement=placement, kg=float(kg), v=float(v), accel=float(accel), seconds=float(seconds), settle_s=float(settle_s))
        e = self.env
        e.eval_case = 'randomized'
        e.forced_mass = (placement, float(kg))
        self.v.update({'p_robot': 1.0, 'kick_p': 0.0, 'p_phase0': 1.0, 'settle_s': (float(settle_s), float(settle_s)), 'max_resample': 0})
        return self.eval_cfg

    def reset(self, *, seed=None, options=None):
        if self.eval_cfg is not None:
            # EVALUATION ONLY. V06's env chain (BlueBotJuanEnv._apply_mass -> mass_variants.apply -> mj_setConst) computes the
            # mass-dependent solver constants and the weight-based contact thresholds BEFORE this episode's randomization, i.e. with
            # the PREVIOUS episode's randomized armature and tilted gravity (a ~0.1 % history effect, present in V06's training too).
            # Restoring the nominal physics first makes every evaluation episode identical to a fresh environment's first episode, so
            # matched comparisons do not depend on which episodes a worker ran before. Training is left exactly as V06 trained.
            self.env.set_nominal_physics()
        obs, info = super().reset(seed=seed, options=options)
        self._e_prev = np.zeros(8)
        self._ce = {'e_abs': 0.0, 'n': 0, 'cost_e': 0.0}
        if self.eval_cfg is not None:
            from blue_bot_rl.v2.env_goal import GoalController
            e, c = self.env, self.eval_cfg
            D = 50.0
            e.goal['D'] = D
            e.goal['d_prev'] = D
            e.target = e.start_xy + D * e.ahead
            e.v_ep = c['v']
            e.g['v_max'] = c['v']
            e.ctrl = GoalController({**e.g, 'v_max': c['v'], 'accel': c['accel'], 'decel': c['accel']}, D)
            e._max_steps = int(round(c['seconds'] / e.dt))
            info = dict(info)
            info['standable'] = bool(getattr(e, '_v06_standable', True))
        return obs, info

    # ------------------------------------------------------------------ step
    def step(self, action):
        e, ep = self.env, self._ep
        t0 = e.episode.t
        w = S.window(t0)
        e7 = np.clip(np.asarray(action, np.float64), -1.0, 1.0)
        x = S.learner_obs(self._bn, t0, self._a_base[None])
        d_s = self.su.delta(x)[0] if w > 0.0 else np.zeros(8)
        rho = self.cruise.delta(x)[0] if w < 1.0 else np.zeros(8)
        a06 = B.compose_b(self._a_base, d_s, self.k_s, rho, self.k_c, t0)             # V06-B3-A's action (exact arithmetic)
        a = np.clip(np.asarray(self._a_base) + self.k_s * w * d_s + self.k_c * (1.0 - w) * rho + self.k7 * e7, -1.0, 1.0)
        if not np.any(e7):
            a = a06                                                                   # bit-identical to V06-B3-A when e = 0
        self.last_parts = {'t': t0, 'w': w, 'a_base': np.asarray(self._a_base).copy(), 'd_s': d_s, 'rho': rho, 'e': e7, 'a06': a06, 'a': a}
        raw, r, term, trunc, info = e.step(a)
        cost = 0.0
        if t0 < S.W_END_S:
            cost += self._costs(d_s, w)
            ep['d_prev'] = d_s
            if e.episode.t >= S.W_END_S - 1e-9 and not ep['done_window']:
                ep['done_window'] = True
                if int(e.tracker.alt_steps) - ep['alt0'] < self.a2['min_alt_steps']:
                    cost += self.a2['w_stall_end']
                    ep['c']['stall'] += self.a2['w_stall_end']
        c_rho = (1.0 - w) * (self.b['w_rho'] * float(np.mean(rho ** 2)) + self.b['w_rho_smooth'] * float(np.mean((rho - self._rho_prev) ** 2)))
        self._rho_prev = rho
        c_e = self.w_e * float(np.mean(e7 ** 2)) + self.w_e_smooth * float(np.mean((e7 - self._e_prev) ** 2))
        self._e_prev = e7
        self._cr['rho_abs'] += (1.0 - w) * float(np.mean(np.abs(self.k_c * rho)))
        self._cr['n'] += 1
        self._cr['cost_rho'] += c_rho
        self._ce['e_abs'] += float(np.mean(np.abs(self.k7 * e7)))
        self._ce['n'] += 1
        self._ce['cost_e'] += c_e
        r = float(r) - self.lam * cost - c_rho - c_e
        obs = self._learner_obs(raw)
        if term or trunc:
            info = dict(info)
            lf = ep['lift']
            mm = info.get('episode_metrics', {})
            info['v06'] = {'kind': ep['kind'], 'fell': float(bool(term)), 'fell_window': float(bool(term) and e.episode.t < S.W_END_S),
                           'surge06_mm': ep['surge06_mm'], 'vx_peak06': ep['vx_peak'], 'pitch_max': ep['pitch_max'], 'pitch_min': ep['pitch_min'],
                           'lift_t': lf.get('t', float('nan')), 'v_ep': float(getattr(e, 'v_ep', float('nan'))),
                           'vx_avg_end': float(getattr(e.v2, 'vx_avg', float('nan'))), 'reached': float(mm.get('reached', 0.0)),
                           'rho_abs_mean': self._cr['rho_abs'] / max(self._cr['n'], 1), 'cost_rho': self._cr['cost_rho'],
                           'e_abs_mean': self._ce['e_abs'] / max(self._ce['n'], 1), 'cost_e': self._ce['cost_e'],
                           'corner_ep': float(self._corner_ep), 'corner_p': float(self.env.v03['corner_p']),
                           **{f'cost_{k}': c for k, c in ep['c'].items()}}
        return obs, r, bool(term), bool(trunc), info


def make_env(cfg_d, rank, seed):
    def _init():
        from stable_baselines3.common.monitor import Monitor
        import common as _CM  # noqa: F401
        env = Monitor(V7Env(cfg_d))
        env.reset(seed=seed + rank)
        return env
    return _init
