"""V13.2 training environment (SIMULATION ONLY) = the parent's own V13Env with the CL_straight objective (same config block, same saved
training state via push_state, same randomisation and protective stops: total tilt 15 deg, rotation 3 rad/s, heading 20 deg, fall,
broken hardware), episodes 15 s, plus:

  forward-pitch cost   per tick, on the ESTIMATED robot forward pitch = the Pi's pitch formula (atan2(g_x, -g_z); + = nose down, verified by
                       sign_check132.py) on the simulated gravity vector + 3.2 deg (measured standing offset robot vs sim):
                       k * max(0, est - 13)^3 (zero through 13 deg; 13.5 = 1/8 and 15 = 8x the 14-deg cost; smooth, no jumps).
                       Shaping only: the training stop stays the simulator's plain 15 deg total tilt.
  stride straightness  at each gait-cycle wrap after 1 s: w * q_prog * mean(1 - c2(|net heading vs start|), 1 - c2(|offset from the start
                       line|)), q_prog = forward progress over that cycle / (0.5 x commanded distance), capped at 1: it pays for bringing the
                       heading back by the end of the cycle WHILE moving forward (zero when standing still); the yaw swing inside a
                       cycle is not charged.
  logging              per episode: time with total tilt / forward pitch above 13, 14, 15 deg, max pitch, pitch cost and stride credit paid.
Policy inputs are unchanged (the parent's 116 Pi-available entries with the parent's fixed in-env scaling)."""
import math

import numpy as np

import common132 as C
from env_v13 import V13Env


def est_pitch(p_sim_deg, P=C.PITCH):
    return p_sim_deg + P['offset_deg']


def est_tilt(p_sim_deg, roll_deg, P=C.PITCH):
    pe, r = math.radians(est_pitch(p_sim_deg, P)), math.radians(roll_deg)
    return math.degrees(math.acos(max(-1.0, min(1.0, math.cos(pe) * math.cos(r)))))


def pitch_cost(p_sim_deg, P=C.PITCH):
    """k * max(0, estimated forward pitch - 13)^power (continuous value, slope and curvature at 13 deg)."""
    return P['k'] * max(0.0, est_pitch(p_sim_deg, P) - P['free_deg']) ** P['power']


def c2(x, free, full):
    return min(1.0, (max(0.0, x - free) / max(full - free, 1e-9)) ** 2)


class V132Env(V13Env):
    def __init__(self, cfg_d, overrides=None, shaping=True):
        super().__init__(cfg_d, overrides)
        self.shaping = shaping
        self.k = None

    def reset(self, *a, **k):
        obs, info = super().reset(*a, **k)
        e = self.env
        y0 = float(e.yaw())
        f = np.array([math.cos(y0), math.sin(y0)])
        self.k = {'yaw0': y0, 'xy0': e.data.qpos[0:2].copy(), 'fwd': f, 'lat': np.array([-f[1], f[0]]), 'ph': None, 'cyc': None, 'n': 0,
                  'above': {f'tilt_{t:.0f}': 0 for t in C.THRESH} | {f'est_tilt_{t:.0f}': 0 for t in C.THRESH}, 'pitch_max': -90.0, 'tilt_max': 0.0,
                  'pitch_cost': 0.0, 'stride_credit': 0.0, 'strides': 0, 'stride_head': [], 'stride_lat': []}
        return obs, info

    def step(self, action):
        obs, r, term, trunc, info = super().step(action)
        e, K = self.env, self.k
        K['n'] += 1
        t = K['n'] * 0.02
        g = e.gravity_robot()
        pitch = math.degrees(math.atan2(g[0], -g[2]))
        tilt = math.degrees(math.acos(float(np.clip(-g[2] / max(np.linalg.norm(g), 1e-9), -1, 1))))
        roll = math.degrees(math.atan2(-g[1], -g[2]))
        et = est_tilt(pitch, roll)
        for th in C.THRESH:
            K['above'][f'tilt_{th:.0f}'] += int(tilt > th)
            K['above'][f'est_tilt_{th:.0f}'] += int(et > th)
        K['pitch_max'] = max(K['pitch_max'], pitch)
        K['tilt_max'] = max(K['tilt_max'], tilt)
        extra = 0.0
        pc = pitch_cost(pitch)
        K['pitch_cost'] += pc
        extra -= pc
        d = e.data.qpos[0:2] - K['xy0']
        x, y = float(d @ K['fwd']), float(d @ K['lat'])
        h = math.degrees((float(e.yaw()) - K['yaw0'] + math.pi) % (2 * math.pi) - math.pi)
        ph = float(e.phase()) % 1.0
        if K['ph'] is not None and ph < K['ph'] - 0.5 and t > 1.0:       # gait-cycle wrap
            if K['cyc'] is not None:
                S = C.STRIDE
                v = max(float(e.command.vec[0]), 0.0)
                exp = S['prog_frac'] * v * (t - K['cyc']['t'])
                q = min(1.0, max(0.0, (x - K['cyc']['x']) / exp)) if exp > 1e-5 else 0.0
                cr = S['w'] * q * 0.5 * ((1.0 - c2(abs(h), S['head_free_deg'], S['head_full_deg'])) + (1.0 - c2(abs(y), S['lat_free_m'], S['lat_full_m'])))
                K['stride_credit'] += cr
                K['strides'] += 1
                K['stride_head'].append(abs(h))
                K['stride_lat'].append(abs(y))
                extra += cr
            K['cyc'] = {'t': t, 'x': x}
        K['ph'] = ph
        if self.shaping:
            r = float(r) + extra
        if term or trunc:
            info = dict(info)
            info['v132'] = {'t': t, 'above_s': {k: 0.02 * v for k, v in K['above'].items()}, 'pitch_max': K['pitch_max'], 'tilt_max': K['tilt_max'],
                            'pitch_cost': K['pitch_cost'], 'stride_credit': K['stride_credit'], 'strides': K['strides'], 'dist_m': x, 'lat_m': y, 'head_deg': h,
                            'stride_head_abs_mean': float(np.mean(K['stride_head'])) if K['stride_head'] else None,
                            'stride_lat_abs_mean': float(np.mean(K['stride_lat'])) if K['stride_lat'] else None}
        return obs, r, term, trunc, info


def cfg_d():
    import json
    import common13 as C13
    root = C13.RUNS / 'v13_20261203'
    cfg = C13.load_config(root / 'config_used.json')
    cal = json.loads((root / 'calibration.json').read_text())
    return C13.cfg_d_for(cfg, 'CL', 'straight', cal, seconds=15.0), cfg


def make_env(cfg, rank, seed, shaping=True):
    def _init():
        from stable_baselines3.common.monitor import Monitor
        import common13 as C13
        inner = V132Env(cfg, shaping=shaping)
        inner.rank = rank
        C13.push_state(inner)
        env = Monitor(inner)
        env.reset(seed=seed + rank)
        return env
    return _init
