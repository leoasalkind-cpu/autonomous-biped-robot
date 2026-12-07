"""V9 environment (SIMULATION ONLY) = walk_v8 V8Env (V8-C's controller, observation handling, physics, randomization, stop rules,
1.806 kg mass model, Pi return-to-crouch) with:
  * the 10 s Pi floor profile (config9 'episode'), and
  * the V9 reward (reward9.R9) in place of the inherited reward:
        r = R9 tick part * exp(-hardware penalties) + R9 touchdown / startup credits
            + stop_penalty on a walking stop (episode ends)       + ret_ok / ret_fail after a completed walk (separate, small)
    Hardware penalties = the parent's own exponents for impact, servo overload / load, joint limits, leg collision, backdrive, plus
    V04's hard-landing cost and a smoothness cost on the learner's correction e.
  * a per-episode REWARD AUDIT: every inherited term (Goal V2 task terms and penalty exponents, V04 touchdown cost, V06-A2 startup costs,
    V8's R8, terminations) is still computed and its contribution to what the inherited reward would have paid is logged, next to the
    V9 terms (info['v9']).
Policy inputs are unchanged (V8's 116 Pi-available entries); every R9 measurement is simulation truth used for reward / evaluation only.
"""
import math

import numpy as np

import common9 as C9
import v06_startup as S
from env_v8 import V8Env
from pi_return import run_return
from reward9 import R9


class V9Env(V8Env):
    def __init__(self, cfg_d, overrides=None):
        super().__init__(cfg_d, overrides)
        self.c9 = cfg_d['robust']['v9']
        self.r9 = R9(self.c9, self.env.dt, C9.REF_PERIOD)
        m = self.env.model
        import mujoco
        self._hip_ids = [mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, n) for n in ('left_hip_carrier', 'right_hip_carrier')]
        self._alive = float(self.env.cfg2.rewards.alive)
        self.trace9 = None

    # ------------------------------------------------------------------ state for R9 (simulation truth)
    def _state(self):
        e = self.env
        d = e.data
        g = e.gravity_robot()
        pts, vel = e.soles()
        return {'t': float(e.episode.t), 'x_cmd': float(getattr(e.ctrl, 'est', 0.0)), 'v_cmd': float(e.command.vec[0]),
                'torso_xy': d.xpos[e.root][:2].copy(), 'yaw': float(e.yaw()), 'head_deg': math.degrees(e.heading_error()),
                'pitch': math.degrees(math.atan2(g[0], -g[2])) - self._m['p0'], 'feet_xy': d.xpos[e.foot_bodies][:, :2].copy(),
                'sole_z': pts[:, 2].copy(), 'sole_v': vel[:, :2].copy(), 'loads': np.asarray(e.tracker.loads, float) / e.weight,
                'hips_xy': d.xpos[self._hip_ids][:, :2].mean(axis=0)}

    def reset(self, *, seed=None, options=None):
        obs, info = super().reset(seed=seed, options=options)
        st = self._state()
        self.r9.reset(st)
        self._a = {'hw': 0.0, 'hw_factor_sum': 0.0, 'r9_paid': 0.0, 'stop_pen': 0.0, 'ret': 0.0, 'inh_total': 0.0, 'inh_v04': 0.0,
                   'inh_a2': 0.0, 'inh_r8': 0.0, 'inh_other': 0.0, 'task': {}, 'pen': {}}
        self._e_prev9 = np.zeros(8)
        self.trace9 = [] if self.trace is not None else None
        return obs, info

    # ------------------------------------------------------------------ step
    def step(self, action):
        e, ep, m, c9 = self.env, self._ep, self._m, self.c9
        t0 = e.episode.t
        w = S.window(t0)
        e8 = np.clip(np.asarray(action, np.float64), -1.0, 1.0)
        d_s = self.su.delta(S.learner_obs(self._bn, t0, self._a_base[None]))[0] if w > 0.0 else np.zeros(8)
        a_par = S.compose(self._a_base, d_s, t0, self.k_s)
        a = a_par if not np.any(e8) else np.clip(np.asarray(self._a_base) + self.k_s * w * d_s + self.k8 * e8, -1.0, 1.0)
        self.last_parts = {'t': t0, 'w': w, 'a_base': np.asarray(self._a_base).copy(), 'd_s': d_s, 'e': e8, 'a_par': a_par, 'a': a}
        raw, r_par, term, trunc, info = e.step(a)
        A = self._a
        # ---- inherited reward, audited (not paid)
        a2 = 0.0
        if t0 < S.W_END_S:
            a2 = self._costs(d_s, w)
            ep['d_prev'] = d_s
            if e.episode.t >= S.W_END_S - 1e-9 and not ep['done_window']:
                ep['done_window'] = True
                if int(e.tracker.alt_steps) - ep['alt0'] < self.a2['min_alt_steps']:
                    a2 += self.a2['w_stall_end']
        c8 = self._v8_terms(e8)                         # V8 metrics (slide, clean steps by V8's rule) + R8 for the audit
        scale = float(info.get('penalty_scale', 1.0))
        task = {k[4:]: float(v) for k, v in info.items() if k.startswith('rew/')}
        pen = {k[4:]: float(v) for k, v in info.items() if k.startswith('pen/')}
        base = (self._alive + sum(task.values())) * scale
        ptot = sum(pen.values())
        for k, v in task.items():
            A['task'][k] = A['task'].get(k, 0.0) + v * scale
        A['task']['alive'] = A['task'].get('alive', 0.0) + self._alive * scale
        if ptot > 0:
            lost = (self._alive + sum(task.values())) * (scale - 1.0)
            for k, v in pen.items():
                A['pen'][k] = A['pen'].get(k, 0.0) + lost * v / ptot
        v04 = float(info.get('v04/cost', 0.0))
        A['inh_v04'] -= v04
        A['inh_other'] += float(r_par) - base + v04
        A['inh_a2'] -= self.lam * a2
        A['inh_r8'] -= c8
        A['inh_total'] += float(r_par) - self.lam * a2 - c8
        # ---- V9 reward
        H = c9['hardware']
        hw = sum(pen.get(k, 0.0) for k in H['pen_keys']) + H['w_v04'] * v04 + H['w_e_smooth'] * float(np.mean((e8 - self._e_prev9) ** 2))
        self._e_prev9 = e8.copy()
        st = self._state()
        p = self.r9.tick(st)
        fac = math.exp(-hw)
        r = p['tick'] * fac + p['event']
        A['hw'] += hw
        A['hw_factor_sum'] += fac
        A['r9_paid'] += r
        if self.trace9 is not None:
            self.trace9.append({'t': st['t'], 'feet_xy': st['feet_xy'], 'torso_xy': st['torso_xy'], 'hips_xy': st['hips_xy'], 'sole_z': st['sole_z'],
                                'loads': st['loads'], 'yaw': st['yaw'], 'x': self.r9.x, 'y': self.r9.y, 'xc': self.r9.xc, 'swing': [self.r9.air[0] is not None, self.r9.air[1] is not None],
                                'q_prog': p['q_prog'], 'q_grip': p['q_grip'], 'q_str': p['q_str'], 'credit': self.r9.cum_credit})
        ticks_done = int(round(e.episode.t / e.dt))
        if term:
            stop = (getattr(e, 'goal', {}) or {}).get('stop') or ('broke' if info.get('broke', 0) > 0 else 'fell')
            m['stop'], m['stop_t'] = stop, e.episode.t
            r += c9['terminal']['stop_penalty']
            A['stop_pen'] += c9['terminal']['stop_penalty']
            self.r9.finish()                            # unscored touchdowns: metrics only (the stop already ended the walk)
        elif m['kind'] == 'pi' and ticks_done >= m['ticks']:
            fin = self.r9.finish()
            r += fin
            A['r9_paid'] += fin
            rec = [] if self.trace is not None else None
            ret = run_return(e, np.asarray(e.episode.target_buf[-1], float), record=rec, frame=(m['xy0'], m['fwd'], m['p0'], m['r0']))
            m['ret'] = ret
            if rec is not None:
                self.ret_trace = rec
            rr = c9['terminal']['ret_ok'] if ret['success'] else c9['terminal']['ret_fail']
            r += rr
            A['ret'] += rr
            term, trunc = True, False
        obs = self._learner_obs(raw)
        if term or trunc:
            info = dict(info)
            info['v9'] = self.episode_summary9()
            info['v8'] = info['v9']
        return obs, r, bool(term), bool(trunc), info

    def episode_summary9(self):
        out = self.episode_summary()                    # V8's metrics (travel, slide, V8 steps, stop, return ...)
        A, R = self._a, self.r9
        n = max(R.n, 1)
        out.update(R.summary())
        out.update({'r_total': A['r9_paid'] + A['stop_pen'] + A['ret'], 'r_walk': A['r9_paid'], 'r_stop': A['stop_pen'], 'r_ret': A['ret'],
                    'hw_factor_mean': A['hw_factor_sum'] / n, 'inh_total': A['inh_total'], 'inh_v04': A['inh_v04'], 'inh_a2': A['inh_a2'],
                    'inh_r8': A['inh_r8'], 'inh_other': A['inh_other'], 'planned_m': C9.planned_distance(self.c9), 'n_ticks9': R.n,
                    'slide9_mm': R.slide_mm, 'drag9_ticks': R.drag_ticks, 'yaw_rate_max_dps': R.yaw_rate_max, 'lat9_max_m': R.lat_max})
        out.update({f'inh_task_{k}': v for k, v in A['task'].items()})
        out.update({f'inh_pen_{k}': v for k, v in A['pen'].items()})
        out['tds'] = [{k: (float(v) if isinstance(v, (int, float, np.floating, bool)) else v) for k, v in td.items() if k != 'path'} for td in R.tds]
        return out


def make_env(cfg_d, rank, seed):
    def _init():
        from stable_baselines3.common.monitor import Monitor
        import common9 as _C9  # noqa: F401
        inner = V9Env(cfg_d)
        inner.rank = rank
        env = Monitor(inner)
        env.reset(seed=seed + rank)
        return env
    return _init
