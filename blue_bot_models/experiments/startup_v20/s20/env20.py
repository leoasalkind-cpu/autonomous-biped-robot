"""startup_v20 environment (SIMULATION ONLY): turn_90_v4 Pres4Env (continuous presentation sequence, frozen V13 / V17 / V3 stack, 1.76 kg,
50 Hz Pi profile, robust servo / bus / IMU model, every protective stop, clock-anchored turn watchdog) plus

  StartProxy  on every segment start (initial walk from the settled homing crouch; every soft restart = walk after STOP, turn from standing,
              walk after a turn, turn after a turn's hold) the ACTUATED joint target becomes
                  (1 - b) * held + b * (q_ref + 0.25 * res_f) + corr
              b = smoothstep(t / blend_s) (blend_s 0 = parent), held = the last commanded target before the start; the reference amplitude ramp
              may be stretched (ramp_k). corr = learned bounded offset (CORR), only inside the start window. Observation unchanged except ramp_k.
  stress      fixed CoM / ankle-offset / servo-delay offsets on top of the evaluation draw (common20.STRESS).
  startlog    per segment, the first 6 s: signed pitch (+ = nose down) and pitch rate (+ = rotating nose down), roll, protective stops,
              first alternating step, progress (walk: mm along the segment heading; turn: deg toward the commanded direction), target jumps.
Simulation truth is used only for metrics / rewards.
"""
import math

import numpy as np

import common20 as C20
import common4 as C4
from env4 import Pres4Env


def smoothstep(x):
    x = min(max(x, 0.0), 1.0)
    return x * x * (3.0 - 2.0 * x)


def corr_window(t, full=C20.CORR['full_s'], end=C20.CORR['end_s']):
    if t <= full:
        return 1.0
    if t >= end:
        return 0.0
    return 0.5 * (1.0 + math.cos(math.pi * (t - full) / (end - full)))


class StartProxy:
    def __init__(self, inner, owner):
        self.inner, self.o = inner, owner

    def __getattr__(self, k):
        return getattr(self.inner, k)

    def targets(self, phase, speed=0.0, t=1e9, amplitude=1.0):
        o = self.o
        k = o.ramp_k
        q = self.inner.targets(phase, speed=speed, t=(t / k if k != 1.0 else t), amplitude=amplitude)
        if not o.in_act or not o.armed:                          # never during reset / settle
            return q
        e = o.env
        if o.held is None:                                       # first actuation of this segment: remember the held target
            o.held = np.array(o._last_target if o._last_target is not None else e.home_joint, float)
        bs = o.blend_s
        if bs > 0.0 and o.req_t is None:
            b = smoothstep(t / bs)
            if b < 1.0:
                rs = float(e.cfg2.residual.residual_scale)
                q = (1.0 - b) * (o.held - rs * e.v2.res_f) + b * q
        if o.corr_active and o.req_t is None:
            q = q + C20.CORR['k_rad'] * o.corr_w * o.corr_f           # filter / window updated ONCE per tick (in _actuate)
        return q


class StartEnv(Pres4Env):
    def __init__(self, *a, blend='B0', stress='nominal', **k):
        self.blend_name = blend
        B = C20.BLENDS[blend]
        self.blend_s, self.ramp_k = float(B['blend_s']), float(B['ramp_k'])
        self.stress = dict(C20.STRESS[stress])
        self.in_act, self.held, self._last_target, self.armed = False, None, None, False
        self.corr_active, self.corr_cmd, self.corr_f, self.corr_w = False, np.zeros(8), np.zeros(8), 0.0
        self.startlog = []
        super().__init__(*a, **k)
        self._wrap_inner()

    def set_variant(self, blend=None, stress=None):
        if blend is not None:
            self.blend_name = blend
            B = C20.BLENDS[blend]
            self.blend_s, self.ramp_k = float(B['blend_s']), float(B['ramp_k'])
        if stress is not None:
            self.stress = dict(C20.STRESS[stress])

    # ------------------------------------------------------------------ hooks on the inner MuJoCo env
    def _wrap_inner(self):
        e = self.env
        if getattr(e, '_s20_wrapped', False):
            return
        orig_act = e._actuate

        def act(action, _orig=orig_act):
            if self.armed and self.corr_active and self.req_t is None:
                self.corr_w = corr_window(float(e.episode.t))
                self.corr_f = C20.CORR['filter'] * np.asarray(self.corr_cmd, float) + (1 - C20.CORR['filter']) * self.corr_f
            self.in_act = True
            try:
                return _orig(action)
            finally:
                self.in_act = False
                self._last_target = np.array(e.episode.target_buf[-1], float) if e.episode.target_buf else None
        e._actuate = act
        orig_phys = e._apply_physics_v2

        def phys(rng, _orig=orig_phys):
            _orig(rng)
            self._apply_stress()
        e._apply_physics_v2 = phys
        e._s20_wrapped = True

    def _apply_stress(self):
        e, S = self.env, self.stress
        if not (S['com_mm'] or S['ankle_deg'] or S['delay']):
            return
        import sys
        goal_mod = next(sys.modules[c.__module__] for c in type(e).__mro__ if c.__name__ == 'BlueBotGoalEnv')
        fwd = goal_mod.R.BODY_FROM_ROBOT[:, 0]
        e.model.body_ipos[e.root] += S['com_mm'] / 1000.0 * fwd
        sv = e.servo
        sv.joint_offset = np.array(sv.joint_offset, float)
        sv.joint_offset[[3, 7]] += math.radians(S['ankle_deg'])
        sv.action_delay = int(sv.action_delay) + int(S['delay'])
        if hasattr(e, 'phys') and isinstance(e.phys, dict):
            e.phys['s20_stress'] = dict(S)

    def _ensure_proxy(self):
        """exactly ONE StartProxy, installed INSIDE V15's RefProxy (V15 re-wraps whenever the outermost object is not a RefProxy, so an
        outer StartProxy would stack one more layer on every reset)."""
        e = self.env
        r = e.reference
        if type(r).__name__ == 'RefProxy':
            if not isinstance(r.inner, StartProxy):
                r.inner = StartProxy(r.inner, self)
        elif not isinstance(r, StartProxy):
            e.reference = StartProxy(r, self)
        n, x = 0, e.reference
        while x is not None:
            n += isinstance(x, StartProxy)
            x = getattr(x, 'inner', None) if not isinstance(x, StartProxy) else x.inner
        assert n == 1, f'{n} StartProxy layers'

    # ------------------------------------------------------------------ start bookkeeping
    def _start_open(self):
        e = self.env
        seg = self.seq[self.si]
        prev = self.seq[self.si - 1]['kind'] if self.si > 0 else None
        if seg['kind'] == 'turn':
            label = ('turn_L' if seg['angle'] > 0 else 'turn_R') + ('_after_turn' if prev == 'turn' else '')
            sign = 1.0 if seg['angle'] > 0 else -1.0
        else:
            label = 'initial' if self.si == 0 else ('walk_after_turn' if prev == 'turn' else 'restart')
            sign = 0.0
        self.held = None
        self.corr_f, self.corr_w = np.zeros(8), 0.0
        self.armed = True
        h = float(e.command.heading_target)
        self._sl = {'i': self.si, 'label': label, 'sign': sign, 'xy0': e.data.qpos[0:2].copy(), 'yaw0': float(e.yaw()), 'h': h,
                    'alt0': int(e.tracker.alt_steps), 'pitch_max': -99.0, 'pitch_min': 99.0, 'rate_max': -999.0, 'rate_min': 999.0,
                    'roll_abs_max': 0.0, 'tilt_max': 0.0, 'first_step_t': None, 'useful_t': None, 'prog_3': None, 'prog_6': None,
                    'stop': None, 'stop_t': None, 'tgt_jump_max_deg': 0.0, 'tgt_jump_t': None, 'prev_tgt': None, 'done': False,
                    'pitch_at_tilt_stop': None, 'trace': []}
        self.corr_active = self._corr_policy is not None

    def _start_tick(self, term, info):
        S = getattr(self, '_sl', None)
        if S is None or S['done']:
            return
        e = self.env
        t = float(e.episode.t)
        if t > C20.EARLY_S + 1e-9 or (self.req_t is not None and S['label'] in ('initial', 'restart', 'walk_after_turn') and t > 3.0):
            if S['prog_6'] is None:                                  # STOP before 6 s: progress at the STOP request
                S['prog_6'], S['prog_6_at_s'] = self._progress(S), round(t, 2)
            self._start_close()
            return
        g = e.gravity_robot()
        pitch = math.degrees(math.atan2(g[0], -g[2]))
        roll = math.degrees(math.atan2(-g[1], -g[2]))
        tilt = math.degrees(math.acos(float(np.clip(-g[2] / np.linalg.norm(g), -1, 1))))
        w = e.data.qvel[3:6]
        # body-frame angular rate about the robot's y axis (+ = nose down), from MuJoCo truth
        try:
            rate = math.degrees(float(e.gyro_robot()[1]))
        except Exception:                                          # noqa: BLE001
            rate = 0.0
        S['pitch_max'], S['pitch_min'] = max(S['pitch_max'], pitch), min(S['pitch_min'], pitch)
        S['rate_max'], S['rate_min'] = max(S['rate_max'], rate), min(S['rate_min'], rate)
        S['roll_abs_max'] = max(S['roll_abs_max'], abs(roll))
        S['tilt_max'] = max(S['tilt_max'], tilt)
        tgt = self._last_target
        if tgt is not None and t <= 3.0:
            if S['prev_tgt'] is not None:
                j = float(np.degrees(np.abs(tgt - S['prev_tgt'])).max())
                if j > S['tgt_jump_max_deg']:
                    S['tgt_jump_max_deg'], S['tgt_jump_t'] = j, round(t, 3)
            S['prev_tgt'] = tgt.copy()
        if S['first_step_t'] is None and int(e.tracker.alt_steps) > S['alt0']:
            S['first_step_t'] = round(t, 3)
        prog = self._progress(S)
        thr = 5.0 if S['sign'] else 10.0
        if S['useful_t'] is None and prog >= thr:
            S['useful_t'] = round(t, 3)
        if S['prog_3'] is None and t >= 3.0 - 1e-9:
            S['prog_3'] = prog
        if S['prog_6'] is None and t >= 6.0 - 1e-9:
            S['prog_6'] = prog
        if len(S['trace']) == 0 or t - S['trace'][-1][0] >= 0.04 - 1e-9:
            S['trace'].append((round(t, 3), round(pitch, 2), round(rate, 1), round(roll, 2), round(prog, 2)))
        if term:
            v = (info or {}).get('v9') or {}
            S['stop'] = v.get('stop') or self._m.get('stop') or 'ended'
            S['stop_t'] = round(t, 3)
            S['pitch_at_stop'] = round(pitch, 2)
            S['roll_at_stop'] = round(roll, 2)
            self._start_close()

    def _progress(self, S):
        e = self.env
        if S['sign']:
            return S['sign'] * math.degrees(C4.wrap(float(e.yaw()) - S['yaw0']))
        d = e.data.qpos[0:2] - S['xy0']
        return 1000.0 * float(d @ np.array([math.cos(S['h']), math.sin(S['h'])]))

    def _start_close(self):
        S = self._sl
        if S['done']:
            return
        S['done'] = True
        S.pop('prev_tgt', None)
        self.corr_active = False
        self.startlog.append({k: (v.tolist() if hasattr(v, 'tolist') else v) for k, v in S.items()})

    # ------------------------------------------------------------------ gym API
    _corr_policy = None

    def reset(self, *a, **k):
        self.startlog = []
        self._sl = None
        self._last_target = None
        self.armed, self.corr_active, self.held = False, False, None          # settle with the plain parent controller
        self.corr_cmd, self.corr_f, self.corr_w = np.zeros(8), np.zeros(8), 0.0
        obs, info = super().reset(*a, **k)
        self._ensure_proxy()
        self._start_open()
        return obs, info

    def _restart(self, seg):
        if getattr(self, '_sl', None) is not None and not self._sl['done']:
            self._start_close()
        obs = super()._restart(seg)
        self._start_open()
        return obs

    def step(self, action):
        si0 = self.si
        obs, r, term, trunc, info = super().step(action)
        if self.si == si0 or term:
            self._start_tick(term, info)
        if term or (trunc and self.si == len(self.seq) - 1 and 'seq4' in (info or {})):
            if getattr(self, '_sl', None) is not None and not self._sl['done']:
                self._start_close()
            if 'seq4' in (info or {}):
                info['seq4']['starts'] = self.startlog
        return obs, r, term, trunc, info


def pi_features(env):
    """Pi-available inputs of the startup correction: the newest sensor frame the walker sees (gravity direction, 4 Hz low-pass gyro,
    joint angles - home, 0.1 * joint speeds), the time since the start command, the correction window, gait phase, command, turn sign."""
    e = env.env
    fr = np.asarray(e.episode.sensor_buf[-1], np.float32).ravel()[:22]
    t = float(e.episode.t)
    ph = 2 * math.pi * (float(e.command.phase) % 1.0)
    S = getattr(env, '_sl', None) or {}
    v = float(e.command.vec[0]) / C20.V
    return np.concatenate([fr, [corr_window(t), min(t, C20.CORR['end_s']) / C20.CORR['end_s'], math.sin(ph), math.cos(ph), v, float(S.get('sign', 0.0))]]).astype(np.float32)


N_FEAT = 28
