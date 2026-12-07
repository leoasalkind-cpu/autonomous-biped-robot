"""V17 Turn_Left() / Turn_Right() environment (SIMULATION ONLY).

TurnEnv = V15Env (V14 walking stack on the V13 straight parent: frozen V05-A base + V06-A2 startup + the learner's residual, 1.76 kg, Pi
profile to 0.025 m/s, robust bus / servo model, every protective stop) with a TURN command:

  COMMAND   Turn_Left(A) / Turn_Right(A): signed target angle A (+ = left / CCW). Latched like V15's request (while the next observation is
            assembled, <= 20 ms latency) at any walking time = any gait phase. Target heading = the IMU heading AT THE COMMAND + A.
  TURN      the walker keeps walking (same speed command) while its heading target follows a minimum-jerk profile from the current heading
            target to the final heading over T = |A| / turn_rate (the arc method of turn_compare_v1 / turn_90_v1: rotating the walker's IMU
            heading target was the only steering input that worked). The environment's heading watchdog (|IMU heading - heading target| >
            20 deg -> protective stop) therefore measures the deviation from the INTENDED TURN TRAJECTORY, not from the initial heading.
  STOP      when the profile is complete and the heading is within settle_deg of the final heading (or extra_s later at the latest), the V15
            Stop_and_Stand() transition starts (v1 brake, reference fade, cross-fade to the stand controller + the learner's stand residual)
            and the robot must reach the v1 'standing' test and hold.
  INPUTS    the parent's 116 Pi-available inputs + 9 command inputs inserted at 116..124: V15's 5 stop inputs [request, t since request / 3 s,
            reference amplitude, stand blend, standing] + 4 turn inputs [turn active, A / 90 deg, sin(heading - final heading), profile progress]
            (zero first-layer weights at the handoff: step 0 = the parent + scripted turn + scripted v1 stop = the BASELINE).
  REWARD    walking before the command: V13 base + V14 balance (V15's walking scorer); during the turn: the turn scorer (heading tracking,
            rate, tilt, slip); after the stop request: V15's stop scorer + a heading term; end: turn success bonus.
  SUCCESS   (turn) no fall / protective stop; 'standing' within 4 s of the stop request; hold completed with both feet loaded >= 99 %, no
            lift-off, drift <= 30 mm, tilt change <= 3 deg (a STABLE STANCE); final heading within head_tol_deg of the target for the whole hold.
            The strict V15 hold rules (sole slide <= 5 mm, 0.5 s torso speed <= 10 mm/s, IMU rate <= 0.10 rad/s) are reported separately
            as 'successful hold'.
"""
import math

import numpy as np

from env_s15 import V15Env, c2, N_ACT

N_TURN = 4
N_FEAT17 = 5 + N_TURN


def wrap(a):
    return (a + math.pi) % (2 * math.pi) - math.pi


def minjerk(x):
    x = min(max(x, 0.0), 1.0)
    return x * x * x * (10.0 - 15.0 * x + 6.0 * x * x)


def minjerk_d(x):
    if x <= 0.0 or x >= 1.0:
        return 0.0
    return 30.0 * x * x * (1.0 - x) ** 2


class TurnEnv(V15Env):
    def __init__(self, cfg_d, mode='learner'):
        self.t17 = cfg_d['robust']['v10']['t17']
        self.turn_eval = 'random'
        self._trng = None
        self._tcount = 0
        self.tplan, self.turn = None, None
        super().__init__(cfg_d, mode=mode)
        import gymnasium as gym
        if mode == 'learner':
            lo, hi = self.observation_space.low, self.observation_space.high       # V15 already inserted 5 stop inputs at 116..120
            self.observation_space = gym.spaces.Box(np.concatenate([lo[:N_ACT + 5], -np.ones(N_TURN) * 10, lo[N_ACT + 5:]]),
                                                    np.concatenate([hi[:N_ACT + 5], np.ones(N_TURN) * 10, hi[N_ACT + 5:]]), dtype=self.observation_space.dtype)

    # ------------------------------------------------------------------ command schedule
    def set_curriculum(self, max_deg):
        self.curr_max_deg = float(max_deg)
        return True

    def set_turn(self, spec):
        """evaluation: None = plain walk (no command); {'t_cmd': s, 'angle_deg': signed, 'hold': s} = fixed; 'random' = training distribution."""
        self.turn_eval = spec
        return True

    def _draw_plan(self):
        T = self.t17
        if self.eval_cfg is not None and self.turn_eval != 'random':
            self.tplan = None if self.turn_eval is None else dict(self.turn_eval)
        else:
            if self._trng is None:
                self._trng = np.random.default_rng([int(getattr(self, 'rank', 0)), 1717])
            r = self._trng
            self._tcount += 1
            if r.uniform() < T['train']['p_noturn']:
                self.tplan = None
            else:
                sign = 1.0 if (self._tcount + int(getattr(self, 'rank', 0))) % 2 == 0 else -1.0      # left and right in strict alternation
                cmax = float(getattr(self, 'curr_max_deg', 90.0))                  # angle curriculum (train17 raises it with the step count)
                lo_a = min(float(T['train']['angle_deg'][0]), cmax)
                mag = cmax if r.uniform() < T['train']['p_90'] else float(r.uniform(lo_a, cmax))
                self.tplan = {'t_cmd': float(r.uniform(*T['train']['t_cmd_s'])), 'angle_deg': sign * mag, 'hold': float(r.uniform(*T['train']['hold_s']))}
        if self.tplan is None:
            return None
        return {'t_stop': float('inf'), 'hold': float(self.tplan['hold'])}           # V15 machinery: no Pi return; the stop is latched by the turn

    # ------------------------------------------------------------------ observation
    def turn_features(self):
        tr = self.turn
        if tr is None:
            return np.zeros(N_TURN)
        e = self.env
        err = wrap(float(e.yaw()) - tr['h_final'])
        return np.array([1.0, tr['A'] / (math.pi / 2), math.sin(err), tr.get('s', 0.0)])

    def _learner_obs(self, raw):
        o = super()._learner_obs(raw)                         # V15: parent obs with 5 stop inputs at 116..120 (learner mode)
        if self.mode15 != 'learner':
            return o
        return np.concatenate([o[:N_ACT + 5], self.turn_features(), o[N_ACT + 5:]]).astype(o.dtype)

    # ------------------------------------------------------------------ gym API
    def reset(self, *a, **k):
        self.turn = None
        obs, info = super().reset(*a, **k)
        self.m17 = {'plan': self.tplan, 'cmd_t': None, 'swing_at_cmd': None, 'phase_at_cmd': None, 'h_cmd': None, 'stop_req_t': None,
                    'overshoot_deg': None, 'final_err_deg': None, 'head_ok_since': None, 'slip_turn_mm': 0.0, 'max_dev_ref_deg': 0.0,
                    'anchored_rule_trip_t': None, 'max_abs_from_cmd_deg': 0.0, 'reward_turn': 0.0, 'pen': {}, 'trace': [], 'result': None}
        return obs, info

    def _classify(self):
        e = self.env
        loads = np.asarray(e.tracker.loads, float) / e.weight
        air = float(e.tracker.unload / e.weight)
        return 'left swing' if loads[0] < air <= loads[1] else 'right swing' if loads[1] < air <= loads[0] else 'double support' if min(loads) >= air else 'both unloaded'

    def _latch_turn(self):
        e = self.env
        t = float(e.episode.t)
        A = math.radians(float(self.tplan['angle_deg']))
        h_cmd = float(e.yaw())
        h0 = float(e.command.heading_target)
        h_final = h_cmd + A
        rate = math.radians(float(self.t17['turn_rate_dps']))
        delta = wrap(h_final - h0) if abs(A) < math.pi else (h_final - h0)
        wmin = math.radians(float(self.t17['min_rate_dps']))
        self.turn = {'t0': t, 'A': A, 'h_cmd': h_cmd, 'h_start': h0, 'delta': delta, 'sgn': 1.0 if delta >= 0 else -1.0, 'p_ref': 0.0,
                     'p_prev': 0.0, 'h_final': h_final, 'T': max(abs(delta) / rate, 0.5), 'T_max': abs(delta) / wmin + self.t17['extra_s'],
                     's': 0.0, 'xy0': e.data.qpos[0:2].copy(), 'stopped': False}
        self.m17.update({'cmd_t': t, 'swing_at_cmd': self._classify(), 'phase_at_cmd': float(e.phase()) % 1.0, 'h_cmd': h_cmd, 'A_deg': math.degrees(A),
                         'xy_cmd': e.data.qpos[0:2].copy()})

    def step(self, action):
        if self.req_t is not None:
            return self._stop_step17(action)
        if self.turn is not None:
            return self._turn_step(action)
        if self.tplan is None:
            return self._walk_step(action)
        e = self.env
        orig = self._learner_obs

        def lo(raw):
            if self.turn is None and float(e.episode.t) >= self.tplan['t_cmd'] - 1e-9:
                self._latch_turn()
            return orig(raw)
        self._learner_obs = lo
        try:
            out = self._walk_step(action)                       # (V15 wraps and then removes the instance override itself)
        finally:
            self.__dict__.pop('_learner_obs', None)
        obs, r, term, trunc, info = out
        if (term or trunc) and 'v9' in info:
            info['v9']['t17'] = self.summary17()
        return obs, r, term, trunc, info

    # ------------------------------------------------------------------ turn phase
    def _compose_walk(self, action):
        import v06_startup as S
        e = self.env
        t0 = float(e.episode.t)
        w = S.window(t0)
        d_s = self.su.delta(S.learner_obs(self._bn, t0, self._a_base[None]))[0] if w > 0.0 else np.zeros(8)
        ew = np.clip(np.asarray(action, np.float64), -1.0, 1.0)            # the walker's residual (parent or learner) keeps acting while turning
        a = np.clip(np.asarray(self._a_base) + self.k_s * w * d_s + self.k8 * ew, -1.0, 1.0)
        self.last_parts = {'t': t0, 'w': w, 'a_base': np.asarray(self._a_base).copy(), 'd_s': d_s, 'e': ew, 'a': a}
        return a

    def _track(self, e, tr):
        """per-tick turn measurements (simulation truth; scoring only)."""
        t = float(e.episode.t)
        yaw = float(e.yaw())
        sgn = 1.0 if tr['A'] >= 0 else -1.0
        prog = sgn * wrap(yaw - tr['h_cmd']) if abs(tr['A']) < math.pi else sgn * (yaw - tr['h_cmd'])
        ov = math.degrees(prog) - abs(math.degrees(tr['A']))
        self.m17['overshoot_deg'] = ov if self.m17['overshoot_deg'] is None else max(self.m17['overshoot_deg'], ov)
        dev = abs(math.degrees(e.heading_error()))
        self.m17['max_dev_ref_deg'] = max(self.m17['max_dev_ref_deg'], dev)
        afc = abs(math.degrees(wrap(yaw - tr['h_cmd'])))
        self.m17['max_abs_from_cmd_deg'] = max(self.m17['max_abs_from_cmd_deg'], afc)
        if self.m17['anchored_rule_trip_t'] is None and afc > 20.0:
            self.m17['anchored_rule_trip_t'] = t - tr['t0']           # when a rule anchored to the heading at the command would have stopped the turn
        err = math.degrees(wrap(yaw - tr['h_final']))
        tol = float(self.t17['success']['head_tol_deg'])
        if abs(err) <= tol:
            if self.m17['head_ok_since'] is None:
                self.m17['head_ok_since'] = t
        else:
            self.m17['head_ok_since'] = None
        tr_ = self.m17['trace']
        if not tr_ or t - tr_[-1][0] >= 0.1 - 1e-9:
            p = e.data.qpos
            tr_.append((round(t, 2), round(float(p[0]), 4), round(float(p[1]), 4), round(math.degrees(yaw), 2), round(math.degrees(float(e.command.heading_target)), 2)))
        return err

    def _turn_step(self, action):
        e, tr, R = self.env, self.turn, self.t17['reward']
        t0 = float(e.episode.t)
        tau = t0 - tr['t0']
        x = tau / tr['T']
        D = abs(tr['delta'])
        # INTENDED TURN TRAJECTORY: the minimum-jerk profile at turn_rate_dps, never more than lead_deg ahead of the measured heading, never
        # moving backwards (a wrong-way turn or an overshoot of > 20 deg still trips the watchdog)
        p_yaw = tr['sgn'] * wrap(float(e.yaw()) - tr['h_start'])
        cand = min(D * minjerk(x), p_yaw + math.radians(self.t17['lead_deg']))
        tr['p_ref'] = min(D, max(tr['p_ref'], cand))
        tr['s'] = tr['p_ref'] / max(D, 1e-9)
        e.command.heading_target = tr['h_start'] + tr['sgn'] * tr['p_ref']           # the watchdog reference
        if self.t17.get('feed_cwz'):                                                # also the walker's own yaw-rate command input (cmd.vec[2])
            e.command.vec[2] = tr['delta'] * minjerk_d(x) / tr['T']
        a = self._compose_walk(action)
        raw2, _, term, trunc, info = e.step(a)
        t = float(e.episode.t)
        err = self._track(e, tr)
        g = e.gravity_robot()
        tilt = math.degrees(math.acos(float(np.clip(-g[2], -1, 1))))
        gyro = float(np.linalg.norm(e.gyro_robot()))
        loads = np.asarray(e.tracker.loads, float) / e.weight
        sp = self._loaded_sole_speed(loads)
        self.m17['slip_turn_mm'] += 1000.0 * sp * e.dt
        dev = abs(math.degrees(e.heading_error()))
        P = self.m17['pen']
        ch = R['w_track'] * c2(dev, R['track_free_deg'], R['track_full_deg'])
        cr = R['w_rate'] * c2(gyro, R['rate_free'], R['rate_full'])
        ct = R['w_tilt'] * c2(tilt, R['tilt_free_deg'], R['tilt_full_deg'])
        cs = R['w_slip'] * c2(1000 * sp, R['slip_free_mmps'], R['slip_full_mmps'])
        p_now = min(tr['sgn'] * wrap(float(e.yaw()) - tr['h_start']), abs(tr['delta']))
        dp = max(-0.05, min(0.05, p_now - tr['p_prev']))
        tr['p_prev'] = p_now
        rp = R['w_prog'] * dp / (math.radians(self.t17['turn_rate_dps']) * e.dt)   # speed-neutral: sums to w_prog x angle / (rate x dt)
        r = rp - R['w_time'] - ch - cr - ct - cs
        P['prog'] = P.get('prog', 0.0) + rp
        P['time'] = P.get('time', 0.0) - R['w_time']
        for k, v in (('track', ch), ('rate', cr), ('tilt', ct), ('slip', cs)):
            P[k] = P.get(k, 0.0) - v
        if term:
            stop = (getattr(e, 'goal', {}) or {}).get('stop') or ('broke' if info.get('broke', 0) > 0 else 'fell')
            self._m['stop'], self._m['stop_t'] = stop, t
            x_ = R['fail_penalty'] - R['charge_remaining'] * max(0.0, (tr['T_max'] - (t - tr['t0'])) / e.dt)   # a stop never beats carrying on
            r += x_
            P['fail'] = x_
            self.m17['result'] = self._judge17(stop)
        else:
            done = tr['p_ref'] >= abs(tr['delta']) - 1e-6
            if (done and abs(err) <= self.t17['settle_deg']) or tau + e.dt >= tr['T_max'] - 1e-9:
                self._latch()                                   # V15 Stop_and_Stand(): latched for the NEXT tick's observation
                e.command.vec[2] = 0.0
                e.ctrl.v = float(e.command.vec[0])
                self.m17['stop_req_t'] = t
                self.m17['turn_s'] = t - tr['t0']
        self.m17['reward_turn'] += r
        obs = self._learner_obs(raw2)
        if term or trunc:
            info = dict(info)
            info['v9'] = self.episode_summary9()
            info['v9']['s15'] = self.summary15()
            info['v9']['t17'] = self.summary17()
        return obs, r, bool(term), bool(trunc), info

    # ------------------------------------------------------------------ after the stop request: V15 + heading
    def _stop_step17(self, action):
        e, tr, R = self.env, self.turn, self.t17['reward']
        obs, r, term, trunc, info = self._stop_step(action)
        err = self._track(e, tr) if tr is not None else 0.0
        c = R['w_head_hold'] * c2(abs(err), R['head_free_deg'], R['head_full_deg'])
        r -= c
        P = self.m17['pen']
        P['head_hold'] = P.get('head_hold', 0.0) - c
        if term or trunc:
            stop = self._m.get('stop') if term else None
            res = self._judge17(stop)
            self.m17['result'] = res
            if res['success']:
                r += R['success_bonus']
                P['success'] = R['success_bonus']
            info = dict(info)
            info['v9']['t17'] = self.summary17()
        self.m17['reward_turn'] += r
        return obs, r, term, trunc, info

    def _judge17(self, stop):
        e = self.env
        m15 = self.m15
        s = self.t17['success']
        tr = self.turn
        err = math.degrees(wrap(float(e.yaw()) - tr['h_final'])) if tr is not None else float('nan')
        sgn = 1.0 if (tr is None or tr['A'] >= 0) else -1.0
        self.m17['final_err_deg'] = sgn * err                                     # + = turned too far, - = short
        if tr is not None:
            self.m17['displacement_m'] = float(np.linalg.norm(e.data.qpos[0:2] - tr['xy0']))
        H = m15['hold']
        res15 = m15.get('result') or (self._judge(stop) if m15.get('req_t') is not None else {'success': False, 'checks': {}})
        hold_len = (float(e.episode.t) - m15['standing_t']) if m15.get('standing_t') is not None else 0.0
        ok_since = self.m17['head_ok_since']
        checks = {
            'no_fall_or_protective_stop': stop is None,
            'turn_completed': m15.get('req_t') is not None,
            'standing_within_limit': m15.get('settle_s') is not None and m15['settle_s'] <= s['settle_max_s'] + 1e-9,
            'hold_completed': stop is None and m15.get('standing_t') is not None and hold_len >= self.splan['hold'] - 1e-6,
            'both_feet_loaded': H.get('n', 0) > 0 and H.get('both_loaded', 0) / H['n'] >= s['hold_both_feet_loaded_min'],
            'no_liftoffs': H.get('liftoffs', 0) <= 0,
            'drift': H.get('drift_m', 1.0) <= s['hold_drift_max_m'],
            'tilt_change': H.get('tilt_change_max', 99.0) <= s['hold_tilt_change_max_deg'],
            'heading_within_tol': abs(err) <= s['head_tol_deg'] and ok_since is not None and m15.get('standing_t') is not None and ok_since <= m15['standing_t'] + 1e-9,
        }
        return {'success': all(checks.values()), 'checks': checks, 'strict_hold_success': bool(res15.get('success')) and all(checks.values()),
                'strict_checks': res15.get('checks', {}), 'stop': stop}

    def summary17(self):
        m = {k: v for k, v in self.m17.items() if k not in ('xy_cmd',)}
        m['settle_s'] = (self.m15['standing_t'] - self.m17['cmd_t']) if (self.m15.get('standing_t') is not None and self.m17.get('cmd_t') is not None) else None
        m['mode'] = self.mode15
        return m


def make_env(cfg_d, rank, seed, mode='learner'):
    def _init():
        from stable_baselines3.common.monitor import Monitor
        inner = TurnEnv(cfg_d, mode=mode)
        inner.rank = rank
        env = Monitor(inner)
        env.reset(seed=seed + rank)
        return env
    return _init
