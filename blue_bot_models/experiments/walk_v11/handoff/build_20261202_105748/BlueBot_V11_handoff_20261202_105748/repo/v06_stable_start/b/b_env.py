"""V06-B training environment (SIMULATION ONLY): the PPO learner is the speed-conditioned cruising residual rho; V05-A 450K and
the V06-A2 400K startup correction are frozen inside the env (b_common.compose_b).

Inherits from V06-A2's env (a2/a2_env.V06A2Env -> v06_env.V06StartupEnv -> V05Env), so everything V06-A2 trained with is kept:
start states (robot 0.8: settled, unstandable resampled, phase 0 p 0.5, torso kicks; legacy 0.2), the V04 touchdown objective,
correlated stiff/slow servos and bus latency, CoM / IMU / friction / mass randomization, torque-speed limits, every stop rule,
and V06-A2's startup costs (early motion, weight transfer at the first lift, attitude, stall) at level 1 during 0-2.5 s - they
now also price any change the residual makes to the hand-over (1.5-2.5 s).
Differences from V06-A2's training env: the learner acts for the WHOLE episode (no V05-A continuation inside the last step);
the speed cap (V05Env's v_ep sampling: 30 % of goal episodes at 0.05 m/s, the rest U(0.05, cap)) is moved by the V06-B stage
schedule; a small residual effort / smoothness cost keeps rho at zero where it is not needed.
"""
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
V6 = HERE.parent
for p in (str(V6), str(V6 / 'a2'), str(HERE)):
    if p not in sys.path:
        sys.path.insert(0, p)
import v06_startup as S  # noqa: E402
import b_common as B  # noqa: E402
from a2_env import V06A2Env  # noqa: E402

BCFG = dict(w_rho=0.02, w_rho_smooth=0.02, startup_level=1.0)


class V06BResEnv(V06A2Env):
    def __init__(self, cfg_d, startup_zip=None, k_s=None, k_c=B.K_C, overrides=None):
        super().__init__(cfg_d)
        sp = B.a2_spec()
        self.su = S.StartupModule(startup_zip or sp[1])
        self.k_s = S.spec_k(sp) if k_s is None else float(k_s)
        self.k_c = float(k_c)
        self.b = {**BCFG, **(cfg_d.get('robust', {}).get('v06b2', {}).get('env', {}) or {}), **(overrides or {})}
        self.lam = self.b['startup_level']

    def set_v06_level(self, lam):                         # the startup costs stay at V06-A2's level 1 in V06-B
        return self.lam

    def reset(self, *, seed=None, options=None):
        obs, info = super().reset(seed=seed, options=options)
        self._rho_prev = np.zeros(8)
        self._cr = {'rho_abs': 0.0, 'n': 0, 'cost_rho': 0.0}
        return obs, info

    def step(self, action):
        e, ep = self.env, self._ep
        t0 = e.episode.t
        w = S.window(t0)
        rho = np.clip(np.asarray(action, np.float64), -1.0, 1.0)
        if w > 0.0:
            d_s = self.su.delta(S.learner_obs(self._bn, t0, self._a_base[None]))[0]
        else:
            d_s = np.zeros(8)
        a = B.compose_b(self._a_base, d_s, self.k_s, rho, self.k_c, t0)
        raw, r, term, trunc, info = e.step(a)
        cost = 0.0
        if t0 < S.W_END_S:
            cost += self._costs(d_s, w)                   # V06-A2's startup / hand-over costs (frozen module's effort is a constant)
            ep['d_prev'] = d_s
            if e.episode.t >= S.W_END_S - 1e-9 and not ep['done_window']:
                ep['done_window'] = True
                if int(e.tracker.alt_steps) - ep['alt0'] < self.a2['min_alt_steps']:
                    cost += self.a2['w_stall_end']
                    ep['c']['stall'] += self.a2['w_stall_end']
        c_rho = (1.0 - w) * (self.b['w_rho'] * float(np.mean(rho ** 2)) + self.b['w_rho_smooth'] * float(np.mean((rho - self._rho_prev) ** 2)))
        self._rho_prev = rho
        self._cr['rho_abs'] += (1.0 - w) * float(np.mean(np.abs(self.k_c * rho)))
        self._cr['n'] += 1
        self._cr['cost_rho'] += c_rho
        r = float(r) - self.lam * cost - c_rho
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
                           **{f'cost_{k}': c for k, c in ep['c'].items()}}
        return obs, r, bool(term), bool(trunc), info
