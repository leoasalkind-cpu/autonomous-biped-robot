#!/usr/bin/env python3
"""V124 environment (SIMULATION ONLY), 12-17: V122's run imitation, now WALK -> FAST WALK -> RUN from a standing start, with balance,
on servos matched to the real robot. User 12-17 ~12:20: "take v122 and teach it first to walk, then to walk fast, then to run all while
keeping balance ... the main issue is acceleration and balance ... top speed as much as possible, eg 50+ cm/s".

Differences from imit120.RunImitEnv (everything else - observation, action pipeline, imitation reward terms, Pi step cost - is V122's):
  * reference = the teacher FAMILY (results/family_v124.json: walks with double support -> runs with flight, all at the real servo
    speed 4.2 rad/s, toe push-off), blended by the CURRENT SPEED: each teacher's left-leg cycle is resampled on a stance-normalised phase
    (u < 0.5 stance, u >= 0.5 swing) so walks and runs blend touchdown-to-touchdown; duty, period and lean are interpolated; right leg =
    left leg half a cycle later. The clock runs at the blended period. Targets = blend(phase + 80 ms).
  * speed schedule per episode: RAMP (p_ramp): stand in the home crouch, the reference fades in from home over blend_s, the speed starts at
    the slowest teacher (a walk) and rises at `accel` (random per episode) to the curriculum's top speed v_top; RSI (1 - p_ramp): starts
    mid-gait at a random speed, then also ramps to v_top. The speed target of the speed reward = the schedule (one-sided: faster is fine).
  * observation: the command input carries the scheduled speed / cmd_div (<= 0.05 at 0.6 m/s, inside the Pi's command range);
  * optional speed terms (13:35, CFG k_speed_wide / speed_band_wide / k_speed_lin; default off)
  * straightness (13:55, user: 'make sure the diagonal walk away from the green line is fixed'; CFG k_head / k_vlat / k_y, default off)
    and a weak right hip-roll servo in p_weak_r of the episodes (the real robot's known asymmetry)
  * balance terms (per tick, subtracted): k_w (|roll/pitch rate| - w_free)+^2, k_tilt (|pitch - teacher lean| - tilt_free)+^2,
    k_roll (|roll| - roll_free)+^2;
  * gyro stop OFF (user); falls (tilt > 30 deg), hard steps and breaks still end the episode;
  * servos matched to the 12-17 floor logs: no-load speed x speed_scale (real p99 4.0-4.5 vs sim 6.3 rad/s) and bus dead time dead_ms
    (real delays hip 105-110 / knee 115-130 ms vs sim 70 / 85 ms); 12 s episodes.
Settings live in CFG (hot-reloadable by the trainer: set_cfg)."""
import json
import math
import os
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
V120 = HERE.parent / 'v120_20261217'
sys.path.insert(0, str(V120))
sys.path.insert(0, str(HERE.parent))
os.environ.setdefault('V120_EXPERT', str(V120 / 'results' / 'expert_v120_A7_run_45cms.json'))
os.environ.setdefault('V120_KNEE_HI_DEG', '85')
os.environ.setdefault('V120_J_SOFT_DEG', '6.0')
import imit120 as I  # noqa: E402

FAMILY = Path(os.environ.get('V124_FAMILY', str(HERE / 'results' / 'family_v124.json')))
NB = 400
NU = 240
CFG = dict(p_ramp=0.70, accel=[0.10, 0.25], hold_s=0.3, blend_s=0.5, v_top=0.45, ep_s=12.0, cmd_div=12.0,
           k_w=0.02, w_free=1.5, k_tilt=2.0, tilt_free_deg=8.0, k_roll=2.0, roll_free_deg=6.0,
           speed_scale=[0.62, 0.85], dead_ms=[40.0, 95.0], gyro_stop=1e9, use_infeasible=False,
           k_speed_wide=0.0, speed_band_wide=0.20, k_speed_lin=0.0,      # 13:35 prepared (0 = off): extra speed terms with a gradient far below the target
           k_head=0.0, head_db_deg=1.0, head_sc_deg=4.0, head_cap=16.0,   # 13:55 STRAIGHT (0 = off): nose vs the start heading, per tick
           k_vlat=0.0, vlat_sc=0.03, vlat_cap=9.0,                         #   sideways speed (EMA 0.3 s) vs the start line, m/s
           k_y=0.0, y_sc=0.05, y_cap=16.0,                                 #   distance from the green line (start line), m
           p_weak_r=0.0, weak_r_kp=[0.4, 0.8],                             #   weak RIGHT hip roll (servo index 4) in this share of episodes
           pace='time', gov_lead=0.06, gov_a_max=0.30, gov_d_max=0.30, est_tau=0.6,   # 16:55 pace 'self' (user: 'the speed should
           k_speed_top=0.0, p_pace_time=0.0)                               #   increase naturally'): speed_gov.LegSpeed + Governor; pull to v_top;
                                                                           #   p_pace_time = share of episodes on the timed ramp (fallback)


def phi_to_u(phi, duty):
    phi = np.mod(phi, 1.0)
    return np.where(phi < duty, 0.5 * phi / duty, 0.5 + 0.5 * (phi - duty) / (1.0 - duty))


def u_to_phi(u, duty):
    u = np.mod(u, 1.0)
    return np.where(u < 0.5, u / 0.5 * duty, duty + (u - 0.5) / 0.5 * (1.0 - duty))


class Family:
    """speed-blended teacher cycles (stance-normalised phase)"""

    def __init__(self, path=FAMILY, use_infeasible=False):
        F = json.loads(Path(path).read_text())
        T = sorted([t for t in F['teachers'] if t['ok'] or use_infeasible], key=lambda t: t['v'])
        if not T:
            raise SystemExit(f'{path}: no feasible teacher')
        self.v = np.array([t['v'] for t in T])
        self.duty = np.array([t['duty'] for t in T])
        self.T = np.array([t['T'] for t in T])
        self.pitch = np.array([t['pitch_rad'] for t in T])
        ug = (np.arange(NU) + 0.5) / NU
        pg = (np.arange(NB) + 0.5) / NB
        self.L, self.S = [], []
        for t in T:
            ql = np.asarray(t['q_left'], float)
            ph = u_to_phi(ug, t['duty'])
            self.L.append(np.stack([np.interp(ph, pg, ql[:, j], period=1.0) for j in range(3)], 1))
            self.S.append(np.interp(ph, pg, np.asarray(t['sole_h'], float), period=1.0))
        self.L, self.S = np.array(self.L), np.array(self.S)
        self.ug = ug
        self.names = [f"{t['v']:.2f}" for t in T]

    def blend(self, v):
        v = float(np.clip(v, self.v[0], self.v[-1]))
        k = int(np.clip(np.searchsorted(self.v, v) - 1, 0, len(self.v) - 2)) if len(self.v) > 1 else 0
        if len(self.v) == 1:
            return self.L[0], self.S[0], self.duty[0], self.T[0], self.pitch[0]
        w = (v - self.v[k]) / (self.v[k + 1] - self.v[k])
        lerp = lambda a: (1 - w) * a[k] + w * a[k + 1]          # noqa: E731
        return lerp(self.L), lerp(self.S), lerp(self.duty), lerp(self.T), lerp(self.pitch)

    def tables(self, v):
        """the blended cycle at speed v in the env's X layout (400 phase bins, phase 0 = left touchdown)"""
        L, S, duty, T, pitch = self.blend(v)
        ph = (np.arange(NB) + 0.5) / NB
        uL, uR = phi_to_u(ph, duty), phi_to_u(ph + 0.5, duty)
        q = np.zeros((NB, 8))
        for j in range(3):
            q[:, 1 + j] = np.interp(uL, self.ug, L[:, j], period=1.0)
            q[:, 5 + j] = np.interp(uR, self.ug, L[:, j], period=1.0)
        qd = (np.roll(q, -1, 0) - np.roll(q, 1, 0)) / (2.0 / NB) / T
        stance = np.stack([uL < 0.5, uR < 0.5], 1).astype(float)
        sole = np.stack([np.interp(uL, self.ug, S, period=1.0), np.interp(uR, self.ug, S, period=1.0)], 1)
        vv = float(np.clip(v, 0.0, None))
        return {'q': q, 'qd': qd, 'stance': stance, 'sole_z': sole, 'root_vx': np.full(NB, vv), 'root_vz': np.zeros(NB),
                'root_z': np.zeros(NB), 'period_s': float(T), 'duty': float(duty), 'speed_mps': vv, 'pitch_rad': float(pitch),
                'bins': NB, 'flight_s_per_step': float(max(0.0, (0.5 - duty) * T)), 'step_m': vv * float(T) / 2}


def env_class():
    Base = I.env_class()

    class FamilyReference:
        def __init__(self, env, base):
            self.env, self.base = env, base
            self.last_clipped = np.zeros(8, bool)
            self.lo = getattr(base, 'lo', None)

        def targets(self, phase, speed=None, t=0.0, amplitude=1.0):
            e = self.env
            q = I.at(e.X['q'], phase + I.REF_LEAD_S / float(e.X['period_s']))
            b = e.blend_now()
            return (e.home_joint + b * (q - e.home_joint)).copy() if b < 1.0 else q.copy()

        def desired_clearance(self, phase, t=0.0):
            return np.maximum(I.at(self.env.X['sole_z'], phase), 0.0)

        def __getattr__(self, k):
            return getattr(self.base, k)

    class RunRampEnv(Base):
        def __init__(self, config=None, v_tgt=None, rsi=True, seed=0):
            self.c = dict(CFG)
            self.fam = Family(use_infeasible=self.c['use_infeasible'])
            super().__init__(config, v_tgt=v_tgt, rsi=rsi)
            self.X.update(self.fam.tables(self.fam.v[0]))
            self.T = self.X['period_s']
            self.reference = FamilyReference(self, self.reference.base)
            self.reference.lo = self.joint_lo.copy()
            self._rng = np.random.default_rng(seed)
            self.sched = {'mode': 'ramp', 'v0': float(self.fam.v[0]), 'a': 0.15, 'v_top': self.c['v_top'], 'hold': self.c['hold_s']}
            self.v_built = None
            self.pi_gyro = self.c['gyro_stop']
            self.rb['dead_ms'] = tuple(self.c['dead_ms'])
            self._max_steps = int(round(self.c['ep_s'] / self.dt))
            self.bal = None

        # ------------------------------------------------------------- settings (trainer)
        def set_cfg(self, d):
            for k, v in (d or {}).items():
                if k in self.c:
                    self.c[k] = v
            self.rb['dead_ms'] = tuple(self.c['dead_ms'])
            self.pi_gyro = self.c['gyro_stop']
            self._max_steps = int(round(self.c['ep_s'] / self.dt))
            return self.c

        def set_vtop(self, v):
            self.c['v_top'] = float(v)
            return self.c['v_top']

        def set_limits(self, gyro=None, v_tgt=None):          # V122's trainer interface: gyro ignored (off), v_tgt = top speed
            if v_tgt is not None:
                self.c['v_top'] = float(v_tgt)
            return self.pi_gyro, self.c['v_top']

        # ------------------------------------------------------------- schedule
        def t_now(self):
            ep = getattr(self, 'episode', None)
            return float(ep.t) if ep is not None and hasattr(ep, 't') else 0.0

        def v_sched(self, t=None):
            if getattr(self, 'ep_pace', 'time') == 'self' and getattr(self, 'gov', None) is not None:
                return float(self.gov.v)
            s = self.sched
            t = self.t_now() if t is None else t
            return float(min(s['v_top'], s['v0'] + s['a'] * max(0.0, t - s['hold'])))

        def blend_now(self):
            if self.sched['mode'] != 'ramp':
                return 1.0
            return float(min(1.0, self.t_now() / max(self.c['blend_s'], 1e-3)))

        def _apply_speed(self, v):
            if self.v_built is None or abs(v - self.v_built) > 0.004:
                self.X.update(self.fam.tables(v))
                self.T = self.X['period_s']
                self.v_built = v
            self.v_tgt = v
            self.command.vec[0] = v / self.c['cmd_div']

        # ------------------------------------------------------------- episode start
        def reset(self, *, seed=None, options=None):
            if seed is not None:
                self._rng = np.random.default_rng(seed)
            r = self._rng
            ramp = bool(r.uniform() < self.c['p_ramp'])
            v_top = float(self.c['v_top'])
            a = float(r.uniform(*self.c['accel']))
            if ramp:
                v0 = float(self.fam.v[0])
                self.sched = {'mode': 'ramp', 'v0': v0, 'a': a, 'v_top': max(v_top, v0), 'hold': float(self.c['hold_s'])}
            else:
                v0 = float(r.uniform(self.fam.v[0], max(self.fam.v[0], min(v_top, self.fam.v[-1]))))
                self.sched = {'mode': 'rsi', 'v0': v0, 'a': a, 'v_top': max(v_top, v0), 'hold': 0.0}
            self.rsi = not ramp
            self.v_built = None
            self._apply_speed(v0)
            out = super().reset(seed=seed, options=options)
            k = float(r.uniform(*self.c['speed_scale']))
            self.servo.speed = self.servo.speed * k
            if ramp:
                self.command.phase = float(r.choice([0.0, 0.5]) + r.uniform(-0.04, 0.04)) % 1.0
            self._apply_speed(v0)
            import speed_gov as G                                          # 16:55 self pace (Pi-available estimate)
            self.legspeed = G.LegSpeed(self.home_joint, tau_s=float(self.c['est_tau']), v_init=0.0 if ramp else v0)
            self.gov = G.Governor(float(self.fam.v[0]), self.sched['v_top'], lead=float(self.c['gov_lead']), a_max=float(self.c['gov_a_max']),
                                  d_max=float(self.c['gov_d_max']))
            self.gov.reset(v0)
            self.pace = {'est_err_sq': 0.0, 'n': 0, 't_reach': None, 'v_est': 0.0}
            self.ep_pace = 'time' if (self.c['pace'] != 'self' or r.uniform() < float(self.c['p_pace_time'])) else 'self'
            weak = bool(r.uniform() < self.c['p_weak_r'])
            if weak:                                                       # 13:55: the real robot's weak right hip-roll servo
                self.servo.kp[4] = self.servo.kp[4] * float(r.uniform(*self.c['weak_r_kp']))
            self.bal = {'speed_scale': k, 'pitch_sq': 0.0, 'roll_sq': 0.0, 'w_sq': 0.0, 'n': 0, 'v_peak': 0.0, 'end_v': [], 'cost': 0.0,
                        'vlat': 0.0, 'her_sq': 0.0, 'vlat_sq': 0.0, 'y_last': 0.0, 'st_cost': 0.0, 'weak_r': weak}
            obs = self.observe()
            return obs, (out[1] if isinstance(out, tuple) else {})

        # ------------------------------------------------------------- step
        def step(self, action):
            self._apply_speed(self.v_sched())
            obs, r, term, trunc, info = super().step(action)
            c, B = self.c, self.bal
            g = self.gravity_robot()
            w = self.gyro_robot()
            pitch = math.atan2(g[0], -g[2])
            roll = math.atan2(-g[1], -g[2])
            wxy = math.hypot(float(w[0]), float(w[1]))
            cost = (c['k_w'] * max(0.0, wxy - c['w_free']) ** 2
                    + c['k_tilt'] * max(0.0, abs(pitch - self.X['pitch_rad']) - math.radians(c['tilt_free_deg'])) ** 2
                    + c['k_roll'] * max(0.0, abs(roll) - math.radians(c['roll_free_deg'])) ** 2)
            r -= cost
            gap = max(0.0, self.v_tgt - self.stats['v_ema'])                     # 13:35: V122's speed term fades out 0.15 m/s below the target
            r_sp = (c['k_speed_wide'] * math.exp(-(gap / max(c['speed_band_wide'], 1e-3)) ** 2)
                    + c['k_speed_lin'] * min(1.0, max(0.0, self.stats['v_ema']) / max(self.v_tgt, 1e-3)))
            r += r_sp
            if self.ep_pace == 'self':                                           # 16:55: estimate from the observation + gait clock -> plan
                P_ = self.pace
                ve_ = self.legspeed.update(obs, I.nearest(self.X['stance'], self.phase()), self.dt)
                started_ = self.sched['mode'] != 'ramp' or self.t_now() >= self.sched['hold'] + c['blend_s']
                self.gov.update(ve_, self.dt, active=started_)
                P_['v_est'] = ve_
                if self.t_now() >= 1.0:
                    P_['est_err_sq'] += (ve_ - self.stats['v_ema']) ** 2
                    P_['n'] += 1
            if c['k_speed_top'] > 0:                                             # 16:55: pull toward the top speed (actual speed / v_top)
                r += c['k_speed_top'] * min(1.0, max(0.0, self.stats['v_ema']) / max(self.sched['v_top'], 1e-3))
            if self.pace['t_reach'] is None and self.stats['v_ema'] >= 0.9 * self.sched['v_top']:
                self.pace['t_reach'] = self.t_now()
            her = math.degrees(float(self.heading_error()))                 # 13:55 straight: nose, sideways speed, distance from the line
            hv_ = np.array([math.cos(self.command.heading_target), math.sin(self.command.heading_target)])
            lat_ = np.array([-hv_[1], hv_[0]])
            vl = float(self.data.qvel[0:2] @ lat_)
            B['vlat'] += (vl - B['vlat']) * self.dt / 0.3
            y_ = float((self.data.qpos[0:2] - self.stats['x0']) @ lat_)
            c_st = (c['k_head'] * min(c['head_cap'], (max(0.0, abs(her) - c['head_db_deg']) / c['head_sc_deg']) ** 2)
                    + c['k_vlat'] * min(c['vlat_cap'], (B['vlat'] / c['vlat_sc']) ** 2)
                    + c['k_y'] * min(c['y_cap'], (y_ / c['y_sc']) ** 2))
            r -= c_st
            B['her_sq'] += her ** 2
            B['vlat_sq'] += B['vlat'] ** 2
            B['y_last'] = y_
            B['st_cost'] += c_st
            B['n'] += 1
            B['pitch_sq'] += (pitch - self.X['pitch_rad']) ** 2
            B['roll_sq'] += roll ** 2
            B['w_sq'] += wxy ** 2
            B['cost'] += cost
            v_ema = self.stats['v_ema']
            B['v_peak'] = max(B['v_peak'], v_ema)
            if self.t_now() >= c['ep_s'] - 2.0:
                B['end_v'].append(v_ema)
            if 'imit' in info:
                n = max(B['n'], 1)
                info['imit'].update({'mode': self.sched['mode'], 'accel': self.sched['a'], 'v_start': self.sched['v0'], 'v_top': self.sched['v_top'],
                                     'v_sched_end': self.v_sched(), 'v_peak': B['v_peak'],
                                     'v_end': float(np.mean(B['end_v'])) if B['end_v'] else None,
                                     'pitch_rms_deg': math.degrees(math.sqrt(B['pitch_sq'] / n)), 'roll_rms_deg': math.degrees(math.sqrt(B['roll_sq'] / n)),
                                     'w_rms': math.sqrt(B['w_sq'] / n), 'bal_cost': B['cost'] / n, 'speed_scale': B['speed_scale'],
                                     'y_end_cm': 100 * B['y_last'], 'head_rms_deg': math.sqrt(B['her_sq'] / n), 'vlat_rms': math.sqrt(B['vlat_sq'] / n),
                                     'st_cost': B['st_cost'] / n, 'weak_r': B['weak_r'],
                                     'drift_cm_per_m': 100 * B['y_last'] / max(float(info['imit'].get('dist_m') or 0.0), 0.3),
                                     'pace': self.ep_pace, 't_reach_s': self.pace['t_reach'],
                                     'est_err_rms': math.sqrt(self.pace['est_err_sq'] / self.pace['n']) if self.pace['n'] else None})
            return obs, float(r), term, trunc, info

    return RunRampEnv


def make_env(rank, seed, v_top=None):
    def _init():
        import speed as V
        import common132  # noqa: F401
        import common13  # noqa: F401
        import dual_env as DE
        from stable_baselines3.common.monitor import Monitor
        Env = env_class()
        e = Env(V.cfg_d('v113'), rsi=True, seed=seed)
        if v_top is not None:
            e.set_vtop(v_top)
        DE.install(e)
        DE.STATE['cfg'] = 'A'
        e.reset(seed=seed)
        return Monitor(e)
    return _init
