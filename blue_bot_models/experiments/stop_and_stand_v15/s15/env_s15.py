"""Stop and Stand V15 environment (SIMULATION ONLY).

V15Env = the V14 walking environment (V8-stack composite: frozen V05-A base + V06-A2 startup + the learner's residual, 1.76 kg mass model,
Pi profile, robust bus / servo model, every protective stop) with Stop_and_Stand():

  REQUEST   latched when the next control tick's observation is assembled (end of the previous env step): that tick's policy input
            carries it and the command brake starts on that tick (latency <= 20 ms, as on the Pi).
  TRANSITION (stop_and_stand_v1 baseline pieces): command brakes at brake_decel; the stepping reference's amplitude gate fades to 0
            over fade_s; the action cross-fades over blend_s from the walking composite to the STAND action =
            ankle pitch-rate damping (v1 stand controller) + k_learn x the learner's output (mode 'learner'; 0 in modes
            'parent' / 'baseline' = the scripted v1 routine on that walker).
  STANDING  v1 test: 0.5 s mean IMU rate < settle_gyro and every servo speed < settle_qd for settle_hold_s, after fade and blend.
  POLICY INPUTS (mode 'learner'): the parent's 116 Pi-available inputs + 5 stop inputs [request, min(t since request, 3) / 3, reference
            amplitude, stand blend, standing] inserted at 116..120 (critic-only entries follow), so the actor mask covers them.
  REWARD    before the request / no-stop: the V13 shared base + V14 balance terms (walking scorer); after: config15 reward (stop scorer).
  PROTECTIVE stops are the environment's own (independent of the command); any of them after a request = failed stop.
"""
import math

import numpy as np

from env_v14 import V14Env

I_GRAV, I_GYRO, I_QD = slice(60, 63), slice(63, 66), slice(74, 82)
ANKLES = (3, 7)
N_ACT = 116
N_FEAT = 5


def smooth(x):
    x = min(max(x, 0.0), 1.0)
    return x * x * (3.0 - 2.0 * x)


def c2(x, free, full):
    return min(1.0, (max(0.0, x - free) / max(full - free, 1e-9)) ** 2)


class CtrlProxy:
    """env.ctrl: the walking goal controller until the request, then the v1 brake (command -> 0 at brake_decel)."""
    def __init__(self, inner, owner):
        self.inner, self.o = inner, owner
        self.v = 0.0

    def step(self, dt):
        if self.o.req_t is None:
            self.v = float(self.inner.step(dt))
        else:
            self.v = max(0.0, self.v - self.o.S1['brake_decel'] * dt)
        return self.v

    def __getattr__(self, k):
        return getattr(self.inner, k)


class GateProxy:
    """env.gate: the environment's own gate while walking; x (1 - fade) after the request."""
    def __init__(self, inner, owner):
        self.inner, self.o = inner, owner

    @property
    def s(self):
        return float(self.inner.s) * (1.0 - self.o.fade)

    def step(self, cmd, dt):
        return self.inner.step(cmd, dt) * (1.0 - self.o.fade) if self.o.req_t is None else self.s

    def __getattr__(self, k):
        return getattr(self.inner, k)


class RefProxy:
    """env.reference: the stepping reference with its amplitude x (1 - fade) after the request (the v1 fade; on the Pi the same scaling of
    ref_amp in the controller's ref_targets). Observation and actuation both use it, as the plant did in stop_and_stand_v1."""
    def __init__(self, inner, owner):
        self.inner, self.o = inner, owner

    def targets(self, phase, speed=0.0, t=1e9, amplitude=1.0):
        return self.inner.targets(phase, speed=speed, t=t, amplitude=amplitude * (1.0 - self.o.fade))

    def __getattr__(self, k):
        return getattr(self.inner, k)


class V15Env(V14Env):
    def __init__(self, cfg_d, s15=None, mode='learner'):
        self.s15 = s15 or cfg_d['robust']['v10']['s15']
        self.mode15 = mode
        self.S1 = self.s15['stop']['scripted_v1']
        self.req_t, self.fade, self.beta, self.standing = None, 0.0, 0.0, False
        self.splan = None
        super().__init__(cfg_d)
        import gymnasium as gym
        if mode == 'learner':
            lo, hi = self.observation_space.low, self.observation_space.high
            self.observation_space = gym.spaces.Box(np.concatenate([lo[:N_ACT], -np.ones(N_FEAT) * 10, lo[N_ACT:]]),
                                                    np.concatenate([hi[:N_ACT], np.ones(N_FEAT) * 10, hi[N_ACT:]]), dtype=self.observation_space.dtype)
        self.stop_eval = 'random'
        self._srng = None

    # ------------------------------------------------------------------ command schedule
    def set_stop(self, spec):
        """evaluation: None = no stop; {'t_stop': s, 'hold': s} = fixed request time and hold; 'random' = training distribution."""
        self.stop_eval = spec
        return True

    def _draw_plan(self):
        S = self.s15['stop']
        if self.eval_cfg is not None and self.stop_eval != 'random':
            return None if self.stop_eval is None else dict(self.stop_eval)
        if self._srng is None:
            self._srng = np.random.default_rng([int(getattr(self, 'rank', 0)), 1515])
        r = self._srng
        if r.uniform() < S['p_nostop']:
            return None
        return {'t_stop': float(r.uniform(*S['t_stop_s'])), 'hold': float(r.uniform(*S['hold_s']))}

    # ------------------------------------------------------------------ observation
    def features(self):
        if self.req_t is None:
            return np.zeros(N_FEAT)
        t = float(self.env.episode.t)
        return np.array([1.0, min(t - self.req_t, 3.0) / 3.0, 1.0 - self.fade, self.beta, float(self.standing)])

    def _learner_obs(self, raw):
        o = super()._learner_obs(raw)
        if self.mode15 != 'learner':
            return o
        return np.concatenate([o[:N_ACT], self.features(), o[N_ACT:]]).astype(o.dtype)

    # ------------------------------------------------------------------ gym API
    def reset(self, *a, **k):
        self.req_t, self.fade, self.beta, self.standing = None, 0.0, 0.0, False
        self.splan = self._draw_plan()
        self.m15 = {'plan': self.splan, 'req_t': None, 'swing_at_req': None, 'phase_at_req': None, 'standing_t': None, 'settle_s': None, 'steps_after': 0,
                    'peak_pitch_deg': 0.0, 'peak_roll_deg': 0.0, 'travel_req_to_standing_m': None, 'travel_req_to_end_m': None, 'hold': {}, 'result': None,
                    'reward_stop': 0.0, 'pen': {}}
        obs, info = super().reset(*a, **k)
        e = self.env
        e.ctrl = CtrlProxy(e.ctrl, self)
        if not isinstance(e.reference, RefProxy):
            e.reference = RefProxy(e.reference, self)
        if self.splan is not None:
            e._max_steps = 10 ** 9
            self._m['ticks'] = 10 ** 9                        # no Pi return: the episode ends after the hold
        self._gwin, self._settle_acc = [], 0.0
        return obs, info

    def _latch(self):
        e = self.env
        t = float(e.episode.t)
        self.req_t = t
        loads = np.asarray(e.tracker.loads, float) / e.weight
        air = float(e.tracker.unload / e.weight)
        sw = 'left swing' if loads[0] < air <= loads[1] else 'right swing' if loads[1] < air <= loads[0] else 'double support' if min(loads) >= air else 'both unloaded'
        self.m15.update({'req_t': t, 'swing_at_req': sw, 'phase_at_req': float(e.phase()) % 1.0, 'xy_req': e.data.qpos[0:2].copy(),
                         'td_req': int(e.tracker.alt_steps), 'end_t': t + self.s15['stop']['settle_max_s'] + self.splan['hold']})

    def stand_action(self, raw, e8):
        S = self.S1
        a = np.zeros(8)
        a[list(ANKLES)] = S['stand_kd_pitch'] * float(raw[I_GYRO][1]) / 0.25
        a = np.clip(a, -S['stand_limit'], S['stand_limit'])
        if self.mode15 == 'learner':
            a = a + self.s15['stop']['k_learn_stand'] * np.asarray(e8, float)
        return a

    def step(self, action):
        e = self.env
        if self.req_t is None:
            out = self._walk_step(action)
            obs, r, term, trunc, info = out
        else:
            obs, r, term, trunc, info = self._stop_step(action)
        return obs, r, term, trunc, info

    # walking: the V14 step (unchanged walking stack), then latch the request if due before the next observation
    def _walk_step(self, action):
        if self.splan is None:
            return super().step(action)
        e = self.env
        # the request is latched while assembling the NEXT observation: intercept _learner_obs for this step
        orig = self._learner_obs

        def lo(raw):
            if self.req_t is None and float(e.episode.t) >= self.splan['t_stop'] - 1e-9:
                self._latch()
                e.ctrl.v = float(e.command.vec[0])
            return orig(raw)
        self._learner_obs = lo
        try:
            out = super().step(action)
        finally:
            del self._learner_obs
        obs, r, term, trunc, info = out
        # If the episode ends before the stop request is latched (e.g. fall during walking),
        # _stop_step never runs and info['v9']['s15'] is absent; inject it so eval15 doesn't crash.
        if (term or trunc) and self.req_t is None and 'v9' in info and 's15' not in info['v9']:
            info['v9']['s15'] = self.summary15()
        return obs, r, term, trunc, info

    # after the request: the v1 transition + the stop scorer (the walking scorer is no longer charged)
    def _stop_step(self, action):
        e, m = self.env, self._m
        S1, R = self.S1, self.s15['reward']
        t0 = float(e.episode.t)
        e8 = np.clip(np.asarray(action, np.float64), -1.0, 1.0) if self.mode15 == 'learner' else np.zeros(8)
        import v06_startup as S
        w = S.window(t0)
        d_s = self.su.delta(S.learner_obs(self._bn, t0, self._a_base[None]))[0] if w > 0.0 else np.zeros(8)
        ew = np.clip(np.asarray(action, np.float64), -1.0, 1.0)
        a_walk = np.clip(np.asarray(self._a_base) + self.k_s * w * d_s + self.k8 * ew, -1.0, 1.0)
        ts = t0 - self.req_t
        self.fade = smooth(ts / S1['fade_s'])
        self.beta = smooth(ts / S1['blend_s'])
        raw = np.asarray(self._raw, float)
        a = np.clip((1.0 - self.beta) * a_walk + self.beta * self.stand_action(raw, e8), -1.0, 1.0)
        self.last_parts = {'t': t0, 'w': w, 'a_base': np.asarray(self._a_base).copy(), 'd_s': d_s, 'e': ew, 'a': a, 'beta': self.beta, 'fade': self.fade}
        raw2, _, term, trunc, info = e.step(a)
        t = float(e.episode.t)
        # ---- 'standing' (v1 test on Pi-available signals of the NEW observation)
        if self.fade >= 1.0 and self.beta >= 1.0:
            o = np.asarray(raw2, float)
            self._gwin.append(o[I_GYRO].copy())
            n = max(1, int(round(S1['settle_avg_s'] / e.dt)))
            self._gwin = self._gwin[-n:]
            full = len(self._gwin) >= n
            quiet = full and float(np.linalg.norm(np.mean(self._gwin, axis=0))) < S1['settle_gyro'] and float(np.abs(10.0 * o[I_QD]).max()) < S1['settle_qd']
            self._settle_acc = self._settle_acc + e.dt if quiet else 0.0
            if not self.standing and self._settle_acc >= S1['settle_hold_s'] - 1e-9:
                self.standing = True
                self.m15['standing_t'] = t
                self.m15['settle_s'] = t - self.req_t
                self.m15['travel_req_to_standing_m'] = float(np.linalg.norm(e.data.qpos[0:2] - self.m15['xy_req']))
                self._hold0 = self._hold_snapshot()
        # ---- measurements (simulation truth; scoring only)
        g = e.gravity_robot()
        pitch, roll = math.degrees(math.atan2(g[0], -g[2])), math.degrees(math.atan2(-g[1], -g[2]))
        self.m15['peak_pitch_deg'] = max(self.m15['peak_pitch_deg'], abs(pitch))
        self.m15['peak_roll_deg'] = max(self.m15['peak_roll_deg'], abs(roll))
        loads = np.asarray(e.tracker.loads, float) / e.weight
        gyro = float(np.linalg.norm(e.gyro_robot()))
        vel = float(np.linalg.norm(e.data.qvel[0:2]))
        if self.standing:
            self._hold_tick(loads, gyro, vel, pitch, roll)
        # ---- stop reward
        P = self.m15['pen']
        tilt_c = 0.0
        if self.standing:
            tilt_c = math.hypot(pitch - self._hold0['pitch'], roll - self._hold0['roll'])
        cr = R['w_rate'] * min(1.0, (gyro / R['rate_full']) ** 2)
        ct = R['w_tilt'] * c2(tilt_c, R['tilt_free_deg'], R['tilt_full_deg'])
        cv = R['w_speed'] * min(1.0, (vel / R['speed_full']) ** 2) if ts >= R['speed_after_s'] else 0.0
        sp = self._loaded_sole_speed(loads)
        cs = R['w_slip'] * c2(1000 * sp, R['slip_free_mmps'], R['slip_full_mmps'])
        cl = R['w_lift'] * float(self.standing and min(loads) < float(e.tracker.unload / e.weight))
        bonus = R['w_stand'] * float(self.standing)
        r = R['w_alive'] - cr - ct - cv - cs - cl + bonus
        for k, v in (('rate', cr), ('tilt', ct), ('speed', cv), ('slip', cs), ('lift', cl)):
            P[k] = P.get(k, 0.0) - v
        P['stand'] = P.get('stand', 0.0) + bonus
        if self.standing and self.m15['standing_t'] == t:
            c = R['w_travel'] * c2(self.m15['travel_req_to_standing_m'], R['travel_free_m'], R['travel_full_m'])
            r -= c
            P['travel'] = P.get('travel', 0.0) - c
        if self.m15.get('_last_td') is None:
            self.m15['_last_td'] = int(e.tracker.alt_steps)
        self.m15['steps_after'] = int(e.tracker.alt_steps) - self.m15['td_req']
        end = t >= self.m15['end_t'] - 1e-9
        if not self.standing and ts > self.s15['stop']['settle_max_s'] + 1e-9 and not term:
            pass                                               # not standing within the limit: failed (judged at the end, hold continues)
        if term:
            stop = (getattr(e, 'goal', {}) or {}).get('stop') or ('broke' if info.get('broke', 0) > 0 else 'fell')
            m['stop'], m['stop_t'] = stop, t
            rem = max(0.0, (self.m15['end_t'] - t) / e.dt)
            x = R['fail_penalty'] - R['charge_remaining'] * rem
            r += x
            P['fail'] = x
            self.m15['result'] = self._judge(stop)
        elif end:
            ok = self._judge(None)
            self.m15['result'] = ok
            x = R['success_bonus'] if ok['success'] else 0.0
            r += x
            P['success'] = x
            term, trunc = False, True
        self.m15['reward_stop'] += r
        if term or trunc:
            self.m15['travel_req_to_end_m'] = float(np.linalg.norm(e.data.qpos[0:2] - self.m15['xy_req']))
        obs = self._learner_obs(raw2)
        if term or trunc:
            info = dict(info)
            info['v9'] = self.episode_summary9()
            info['v9']['s15'] = self.summary15()
        return obs, r, bool(term), bool(trunc), info

    # ------------------------------------------------------------------ hold measurements and the frozen success rules
    def _sole_xy15(self):
        e = self.env
        sg = getattr(self, '_sole_geoms15', None)
        if sg is None:
            m = e.model
            sg = self._sole_geoms15 = [next(g for g in gs if 'sole' in m.geom(g).name) for gs in e.foot_geoms]
        return e.data.geom_xpos[sg, :2].copy()

    def _loaded_sole_speed(self, loads):
        e = self.env
        try:
            v = np.asarray(self._state()['sole_v'], float)
        except Exception:                                       # noqa: BLE001
            return 0.0
        sp = [float(np.linalg.norm(v[f, :2])) for f in range(2) if loads[f] >= 0.25]
        return max(sp) if sp else 0.0

    def _hold_snapshot(self):
        e = self.env
        g = e.gravity_robot()
        return {'t': float(e.episode.t), 'xy': e.data.qpos[0:2].copy(), 'soles': self._sole_xy15(), 'pitch': math.degrees(math.atan2(g[0], -g[2])),
                'roll': math.degrees(math.atan2(-g[1], -g[2]))}

    def _hold_tick(self, loads, gyro, vel, pitch, roll):
        e = self.env
        H = self.m15['hold']
        air = float(e.tracker.unload / e.weight)
        loaded = float(e.tracker.load / e.weight)
        H['n'] = H.get('n', 0) + 1
        H['both_loaded'] = H.get('both_loaded', 0) + int(min(loads) >= loaded)
        if min(loads) < air:
            H['liftoffs'] = H.get('liftoffs', 0) + int(not H.get('_in_air', False))
            H['_in_air'] = True
        else:
            H['_in_air'] = False
        H['drift_m'] = max(H.get('drift_m', 0.0), float(np.linalg.norm(e.data.qpos[0:2] - self._hold0['xy'])))
        H['slide_m'] = max(H.get('slide_m', 0.0), float(np.linalg.norm(self._sole_xy15() - self._hold0['soles'], axis=1).max()))
        gw = H.setdefault('_g', [])
        vw = H.setdefault('_v', [])
        gw.append(gyro)
        vw.append(vel)
        n = int(round(0.5 / e.dt))
        if len(gw) >= n:
            H['gyro_avg_max'] = max(H.get('gyro_avg_max', 0.0), float(np.mean(gw[-n:])))
            H['speed_avg_max'] = max(H.get('speed_avg_max', 0.0), float(np.mean(vw[-n:])))
        if len(gw) > 2 * n:
            del gw[:-n]
            del vw[:-n]
        H['tilt_change_max'] = max(H.get('tilt_change_max', 0.0), math.hypot(pitch - self._hold0['pitch'], roll - self._hold0['roll']))

    def _judge(self, stop):
        Rl = self.s15['success']['rules']
        H = self.m15['hold']
        e = self.env
        hold_len = (float(e.episode.t) - self.m15['standing_t']) if self.m15['standing_t'] is not None else 0.0
        checks = {
            'no_fall_or_protective_stop': stop is None,
            'standing_within_limit': self.m15['settle_s'] is not None and self.m15['settle_s'] <= Rl['settle_max_s'] + 1e-9,
            'hold_completed': stop is None and hold_len >= self.splan['hold'] - 1e-6,
            'both_feet_loaded': H.get('n', 0) > 0 and H.get('both_loaded', 0) / H['n'] >= Rl['hold_both_feet_loaded_min'],
            'no_liftoffs': H.get('liftoffs', 0) <= Rl['hold_liftoffs_max'],
            'drift': H.get('drift_m', 1.0) <= Rl['hold_drift_max_m'],
            'foot_slide': H.get('slide_m', 1.0) <= Rl['hold_foot_slide_max_m'],
            'low_rotation': H.get('gyro_avg_max', 1.0) <= Rl['hold_gyro_avg_max_rad_s'],
            'low_body_speed': H.get('speed_avg_max', 1.0) <= Rl['hold_body_speed_avg_max_m_s'],
            'tilt_change': H.get('tilt_change_max', 99.0) <= Rl['hold_tilt_change_max_deg'],
        }
        return {'success': all(checks.values()), 'checks': checks, 'hold_measured_s': hold_len, 'stop': stop}

    def summary15(self):
        m = {k: v for k, v in self.m15.items() if not k.startswith('_') and k not in ('xy_req',)}
        m['hold'] = {k: v for k, v in self.m15['hold'].items() if not k.startswith('_')}
        m['mode'] = self.mode15
        return m


def make_env(cfg_d, rank, seed, mode='learner'):
    def _init():
        from stable_baselines3.common.monitor import Monitor
        inner = V15Env(cfg_d, mode=mode)
        inner.rank = rank
        env = Monitor(inner)
        env.reset(seed=seed + rank)
        return env
    return _init
