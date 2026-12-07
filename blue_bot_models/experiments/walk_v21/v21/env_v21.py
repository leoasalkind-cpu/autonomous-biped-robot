"""BlueBot Walk V21 environment (SIMULATION ONLY): V13Env (parent V13 CL clearance 3500k) walking toward a HUMAN-LIKE gait.

Reference curriculum (level L in [0, 1], set by the trainer; each episode draws L_ep = L, or a replay level U(0, L) with p 0.2):
  every stepping-reference parameter p(L) = p0 + L * (p1 - p0), p0 = the V13 reference, p1 = TARGET below:
  swing ankle lift 8.6 -> 40 mm (much higher arch), stride gain 1.0 -> 2.5 and walk command 0.025 -> 0.06 m/s (much longer step),
  crouch 12.8 -> 9 mm (straighter legs), walking amplitude 0.73 -> 0.90. Observation and actuation both use the changed reference (as on the
  Pi, where reference parameters are set per walker by ref_override), so a trained V21 walker is deployable with its reference.
BARRIERS REMOVED FOR V21 ONLY (simulation): protective stops tilt 15 -> 35 deg, body rotation 3 -> 8 rad/s, heading 20 -> 60 deg; the
broken-hardware detector relaxed (impact 3 -> 6 body weights, loaded joint over-speed 1.3 -> 2.0 x no-load speed); the
simulated speed cap 0.05/0.065 -> 0.15 m/s; episodes 10 -> 15 s. Kept: falls and broken-hardware detection end the episode; robot geometry,
physical joint limits, servo / bus / IMU model, mass. (The Pi keeps every protection: a V21 gait needing > 15 deg tilt cannot run there.)
Extra reward (simulation truth): swing-foot height vs the level's target height during each scheduled swing, step length at touchdown, an
upright torso. Everything else = the V13 clearance objective.
"""
import math

import numpy as np

from env_v13 import V13Env

V13_REF = {'lift_m': 0.008568707491773601, 'speed_gain': 1.0, 'crouch_m': 0.012805535206633172}
TARGET = {'lift_m': 0.040, 'speed_gain': 2.5, 'crouch_m': 0.009, 'ref_amp': 0.90, 'v_cmd': 0.060}
V13_AMP, V13_V = 0.7324999999999997, 0.025
RELAX = {'stop_tilt_deg': 35.0, 'stop_gyro': 8.0, 'stop_heading_deg': 60.0, 'speed_cap': 0.15, 'break_impact_bw': 6.0, 'break_joint_speed': 2.0}
HUMAN = {'w_height': 0.6, 'h_base_m': 0.025, 'h_gain_m': 0.030, 'w_step': 1.5, 'w_upright': 0.4, 'up_free_deg': 6.0, 'up_full_deg': 20.0,
         'p_replay': 0.2, 'episode_s': 15.0}


def lerp(a, b, x):
    return a + (b - a) * x


def level_params(L):
    return {'lift_m': lerp(V13_REF['lift_m'], TARGET['lift_m'], L), 'speed_gain': lerp(V13_REF['speed_gain'], TARGET['speed_gain'], L),
            'crouch_m': lerp(V13_REF['crouch_m'], TARGET['crouch_m'], L), 'ref_amp': lerp(V13_AMP, TARGET['ref_amp'], L),
            'v_cmd': lerp(V13_V, TARGET['v_cmd'], L)}


def c2(x, free, full):
    return min(1.0, (max(0.0, x - free) / max(full - free, 1e-9)) ** 2)


class V21Env(V13Env):
    def __init__(self, cfg_d, overrides=None):
        wt = int(round(HUMAN['episode_s'] / 0.02))
        cfg_d['robust']['v10']['episode']['walk_ticks'] = wt
        cfg_d['robust'].setdefault('v8', {}).setdefault('episodes', {}).setdefault('pi', {})['walk_ticks'] = wt
        cfg_d['base']['rewards']['break_joint_speed'] = RELAX['break_joint_speed']     # broken-hardware detector relaxed (V21 only)
        cfg_d['break_impact_bw'] = RELAX['break_impact_bw']
        for blk, key in (('v05', 'cap_max'), ('v06', 'cruise_cap')):
            if blk in cfg_d['robust']:
                cfg_d['robust'][blk][key] = RELAX['speed_cap']
        super().__init__(cfg_d, overrides)
        self.level = 0.0
        self.L_ep = 0.0
        self.fixed_level = None
        self._lrng = None
        self.h = {}

    # -- curriculum control (trainer: env_method)
    def set_level(self, L):
        self.level = float(min(max(L, 0.0), 1.0))
        return True

    def set_fixed_level(self, L):
        self.fixed_level = None if L is None else float(L)
        return True

    def set_ankle_intervals(self, intervals):
        """measured ankle intervals {3: (lo, hi), 7: (lo, hi)} rad (ankle21.load_intervals) applied to the final ankle targets; None = off."""
        import ankle21
        if intervals is None:
            if getattr(self, '_ankle_clamp', None) is not None:
                self._ankle_clamp.uninstall(self.env)
            self._ankle_clamp = None
        else:
            self._ankle_clamp = ankle21.AnkleClamp({int(k): tuple(v) for k, v in intervals.items()})
            self._ankle_clamp.install(self.env)
        return True

    def get_h(self):
        return dict(self.h)

    def _apply_level(self, L):
        P = level_params(L)
        p = self.env.reference.p
        p.lift_m, p.speed_gain, p.crouch_m = P['lift_m'], P['speed_gain'], P['crouch_m']
        self.env.ref_amp = P['ref_amp']
        self.L_params = P

    def _relax(self):
        e = self.env
        e.g['stop_tilt_deg'], e.g['stop_gyro'], e.g['stop_heading_deg'] = RELAX['stop_tilt_deg'], RELAX['stop_gyro'], RELAX['stop_heading_deg']
        if hasattr(e, 'speed_cap'):
            e.speed_cap = max(float(e.speed_cap), RELAX['speed_cap'])

    def reset(self, *a, **k):
        if self.fixed_level is not None:
            L = self.fixed_level
        else:
            if self._lrng is None:
                self._lrng = np.random.default_rng([int(getattr(self, 'rank', 0)), 2121])
            L = self.level if self._lrng.uniform() >= HUMAN['p_replay'] else float(self._lrng.uniform(0.0, self.level))
        self.L_ep = L
        self._apply_level(L)
        self.set_cmd(level_params(L)['v_cmd'])
        out = super().reset(*a, **k)
        if getattr(self, '_ankle_clamp', None) is not None:
            self._ankle_clamp.install(self.env)
        self._apply_level(L)                       # (in case a reset path rebuilt the reference parameters)
        self._relax()
        H = level_params(L)
        tgt = HUMAN['h_base_m'] + HUMAN['h_gain_m'] * L                 # toe apex above rest: parent ~25 mm -> 55 mm at L = 1
        self.h = {'L': L, 'h_target_m': tgt, 'apex': [], 'cur': [0.0, 0.0], 'in_swing': [False, False], 'steps_len': [], 'pitch_abs_max': 0.0,
                  'xy0': self.env.data.qpos[0:2].copy(), 'ticks': 0, 'stop': None, 'z0': self.toe_points()[:, 2].copy()}
        return out

    def _foot_xy(self):
        """foot body position per REFERENCE leg index (the body of that leg's first foot geom)."""
        e = self.env
        return [e.data.xpos[int(e.model.geom_bodyid[e.foot_geoms[leg][0]])][:2].copy() for leg in (0, 1)]

    def step(self, action):
        self._relax()
        obs, r, term, trunc, info = super().step(action)
        e, H = self.env, self.h
        H['ticks'] += 1
        ref = e.reference
        ph = float(e.phase()) % 1.0 if callable(getattr(e, 'phase', None)) else float(e.command.phase) % 1.0
        toe = self.toe_points()[:, 2]
        tgt = H['h_target_m']
        extra = 0.0
        # torso upright (simulation truth)
        g = e.gravity_robot()
        pitch = math.degrees(math.atan2(g[0], -g[2]))
        H['pitch_abs_max'] = max(H['pitch_abs_max'], abs(pitch))
        extra -= HUMAN['w_upright'] * c2(abs(pitch), HUMAN['up_free_deg'], HUMAN['up_full_deg'])
        # legs: 0 = right (joint indices 0-3), 1 = left; LEGS order of the reference: swing_u(phase, leg)
        for leg in (0, 1):
            u = ref.swing_u(ph, leg)
            sw = u is not None
            if sw:
                z = float(toe[leg] - H['z0'][leg])                                   # toe height above its resting height
                H['cur'][leg] = max(H['cur'][leg], z)
                extra += HUMAN['w_height'] * min(1.0, max(z, 0.0) / tgt) / 25.0      # ~ per-tick height credit during swing
            if H['in_swing'][leg] and not sw:                                         # touchdown of this leg (scheduled)
                H['apex'].append(H['cur'][leg])
                H['cur'][leg] = 0.0
                try:
                    f = self._foot_xy()
                    yaw = float(e.yaw())
                    fwd = np.array([math.cos(yaw), math.sin(yaw)])
                    other = 1 - leg
                    L_step = float((f[leg] - f[other]) @ fwd)                         # landed foot ahead of the stance foot
                    H['steps_len'].append(L_step)
                    stride_t = 0.5 * self.L_params['ref_amp'] * self.L_params['speed_gain'] * self.L_params['v_cmd'] * 0.6 * 0.5135 + 0.005
                    extra += HUMAN['w_step'] * min(1.0, max(L_step, 0.0) / max(stride_t, 1e-3))
                except Exception:                                                    # noqa: BLE001
                    pass
            H['in_swing'][leg] = sw
        r = float(r) + extra
        if term or trunc:
            v9 = (info or {}).get('v9') or {}
            H['stop'] = v9.get('stop') if term else None
            ap = H['apex'] or [0.0]
            d = self.env.data.qpos[0:2] - H['xy0']
            info = dict(info)
            info['v21'] = {'L': H['L'], 'h_target_mm': 1000 * tgt, 'apex_med_mm': 1000 * float(np.median(ap)), 'apex_n': len(H['apex']),
                           'step_len_med_mm': 1000 * float(np.median(H['steps_len'])) if H['steps_len'] else 0.0, 'pitch_abs_max_deg': H['pitch_abs_max'],
                           'completed': not H['stop'], 'stop': H['stop'], 'seconds': H['ticks'] * 0.02, 'travel_m': float(np.linalg.norm(d))}
        return obs, r, term, trunc, info


def make_env(cfg_d, rank, seed):
    def _init():
        import copy
        from stable_baselines3.common.monitor import Monitor
        inner = V21Env(copy.deepcopy(cfg_d))
        inner.rank = rank
        env = Monitor(inner)
        env.reset(seed=seed + rank)
        return env
    return _init
