"""turn_90_v4 / night_v19 continuous presentation environment (SIMULATION ONLY).

Pres4Env = turn_90_v3 Turn3Env (V17 walking stack: frozen V05-A base + V06-A2 startup + residual, 1.76 kg with both covers, 50 Hz Pi profile, robust
bus / servo / IMU model, every protective stop; V18 K3 closed-loop finish; fixed 0.8 s stop handoff to k_post 0.15; the physical clock-anchored
turn watchdog) extended to a SEQUENCE OF SEGMENTS in ONE continuous MuJoCo state (no reset, re-homing or repositioning between segments):

  walkstop   walk on a heading at speed v; Stop_and_Stand() at t_stop (V15 latch: brake, reference fade, blend to the v1 stand controller,
             fixed-delay handoff); hold until the V15 episode end (request + 4 s settle limit + hold).
  turn       Turn_Left(90) / Turn_Right(90): the walker walks with its heading target on the profile (V17 arc method, lead-limited steering
             target, K3 PI finish), then the stop and hold as above. From rest (after a walkstop) or while walking (first segment, t_cmd > 0).

SOFT RESTART between segments = what a fresh Pi WalkController does when the next command starts from a standing hold: the walker's clock
restarts at 0 (V06-A2 start-up window w(t), its time input, the reference ramp), gait phase 0, observation history = copies of the current
reading with zero previous actions, residual filter 0, command ramp 0 -> v at the Pi's 0.010 m/s^2, heading target = the current IMU yaw
(turn: the turn plan is anchored there) or the commanded heading (walk along the new heading after a turn). The plant (positions, velocities,
contacts, servo state, mass model, friction) is untouched.

WATCHDOG: the Turn3Env rule throughout: before a turn command |yaw - heading target| > 20 deg; from the command |yaw - PLAN(t)| > 20 deg with PLAN
anchored once at the command and advanced by the clock (profile below), then the commanded final heading through braking and standing; reset
to the straight-walk rule (heading target) when the next walk starts. The moving reference exists only during an intentional turn.

PROFILES (common4.PROFILES): minimum jerk over T (P50 = 12 s, P40 = 15 s) or LATE (65 deg in 7 s, the last 25 deg over 7 s). The steering target
and the watchdog plan use the same profile. RADIUS = the forward speed command during the turn (common4.RADII).

DRIVERS: evaluation picks the acting policy per segment (walk driver before the request, stop driver after it). Training: frozen 'prefix'
segments (presentation walker + S_hybrid_res stop) run inside reset(); the learner acts from the first learner segment on.
V4 reward additions (training only, rew4): plan tracking, overshoot and continued rotation near the finish, a one-shot reached-under-control
bonus, a partial-turn penalty at the brake, +-5 deg hold credit. Pi-available inputs only; simulation truth for reward and evaluation.
"""
import copy
import math

import numpy as np

import common4 as C4
import env_t17 as ET
from env3 import Turn3Env
from env_s15 import CtrlProxy, c2

N_ACT = 116
TURN_FEATS = list(range(121, 125))
CMD_FEATS = list(range(116, 125))


class Ramp:
    """the Pi command ramp (command_accel_mps2) as the env's command source; other attributes from the original goal controller."""
    def __init__(self, inner, v_target, accel=0.01):
        self.inner, self.v_target, self.accel, self.v = inner, float(v_target), float(accel), 0.0

    def step(self, dt):
        self.v = min(self.v_target, self.v + self.accel * dt)
        return self.v

    def __getattr__(self, k):
        return getattr(self.inner, k)


def m15_fresh(splan):
    return {'plan': splan, 'req_t': None, 'swing_at_req': None, 'phase_at_req': None, 'standing_t': None, 'settle_s': None, 'steps_after': 0,
            'peak_pitch_deg': 0.0, 'peak_roll_deg': 0.0, 'travel_req_to_standing_m': None, 'travel_req_to_end_m': None, 'hold': {}, 'result': None,
            'reward_stop': 0.0, 'pen': {}}


def m17_fresh(tplan):
    return {'plan': tplan, 'cmd_t': None, 'swing_at_cmd': None, 'phase_at_cmd': None, 'h_cmd': None, 'stop_req_t': None,
            'overshoot_deg': None, 'final_err_deg': None, 'head_ok_since': None, 'slip_turn_mm': 0.0, 'max_dev_ref_deg': 0.0,
            'anchored_rule_trip_t': None, 'max_abs_from_cmd_deg': 0.0, 'reward_turn': 0.0, 'pen': {}, 'trace': [], 'result': None}


def m18_fresh():
    return {'err_brake': None, 'err_feet': None, 'err_stand': None, 'err_end': None, 'feet_t_after_brake': None, 'handoff_after_brake': None,
            'loads_at_handoff': None, 'brake_waited_s': None, 'brake_timeout': False}


REW4 = {'w_plan': 0.3, 'plan_free_deg': 3.0, 'plan_full_deg': 15.0,
        'near_deg': 20.0, 'w_over': 0.6, 'over_free_deg': 1.0, 'over_full_deg': 8.0,
        'w_spin': 0.4, 'spin_free_dps': 4.0, 'spin_full_dps': 20.0,
        'w_reach': 30.0, 'reach_deg': 3.0, 'reach_rate_dps': 5.0,
        'w_partial': 100.0, 'partial_deg': 10.0,
        'w_in5': 0.3}


class Pres4Env(Turn3Env):
    def __init__(self, cfg_d, fin, stop, profile='P50', v_turn=C4.V_PRIMARY, plan_watchdog=True, train_overrides=None, rew4=None, train_spec=None):
        self.prof_name = profile
        self.prof = C4.PROFILES[profile]
        T = C4.profile_T(self.prof)
        scale = (90.0 / T) / 15.0                     # V17 turn_rate 15 deg/s, min_rate 6 deg/s scaled together (finish timeout scales with T)
        self.v_turn = float(v_turn)
        self.rew4 = rew4
        self.train_spec = train_spec
        self.seq, self.si = None, 0
        self._frozen = {}
        self._erng = None
        self._ecount = 0
        super().__init__(cfg_d, fin, stop, rate_scale=scale, plan_watchdog=plan_watchdog, train_overrides=train_overrides)

    # ------------------------------------------------------------------ profile (steering target and watchdog plan)
    def planned(self, t):
        P = self.plan3
        return P['h0'] + P['sgn'] * abs(P['delta']) * C4.profile_g(self.prof, (t - P['t0']) / P['T'], math.degrees(abs(P['delta'])))

    def _turn_step_profiled(self, action):
        old = ET.minjerk
        ang = math.degrees(abs(self.turn['delta'])) if self.turn is not None else 90.0
        ET.minjerk = lambda x: C4.profile_g(self.prof, x, ang)
        try:
            return super()._turn_step(action)
        finally:
            ET.minjerk = old

    def err_deg(self):
        if self.turn is None:                                     # walk / stop segment: error from the walk's heading target
            return math.degrees(C4.wrap(float(self.env.yaw()) - float(self.env.command.heading_target)))
        return super().err_deg()

    # ------------------------------------------------------------------ sequence definition
    def set_sequence(self, seq):
        """evaluation: list of segment dicts (see module doc); each may carry 'walk_drv' / 'stop_drv' names for the runner."""
        self.seq_eval = copy.deepcopy(seq)
        return True

    def _seg_plans(self, seg):
        if seg['kind'] == 'walkstop':
            return None, {'t_stop': float(seg['t_stop']), 'hold': float(seg['hold'])}
        return ({'t_cmd': float(seg.get('t_cmd', 0.0)), 'angle_deg': float(seg['angle']), 'hold': float(seg['hold'])},
                {'t_stop': float('inf'), 'hold': float(seg['hold'])})

    def _draw_plan(self):                                     # called by V15Env.reset: plans of the FIRST segment
        seg = self.seq[0]
        self.tplan, sp = self._seg_plans(seg)
        return sp

    def _draw_train_seq(self):
        if self._erng is None:
            self._erng = np.random.default_rng([int(getattr(self, 'rank', 0)), 4040])
        r, S = self._erng, self.train_spec
        self._ecount += 1
        sign = 1.0 if (self._ecount + int(getattr(self, 'rank', 0))) % 2 == 0 else -1.0
        u = r.uniform()
        kinds = S['p']
        acc = 0.0
        kind = 'rest_turn'
        for k, p in kinds.items():
            acc += p
            if u < acc:
                kind = k
                break
        prefix = {'kind': 'walkstop', 'v': C4.V_PRIMARY, 't_stop': float(r.uniform(3.0, 7.0)), 'hold': float(r.uniform(0.5, 2.0)),
                  'walk_drv': 'W', 'stop_drv': 'S17', 'learner': False}
        turn = {'kind': 'turn', 'angle': sign * 90.0, 't_cmd': float(r.uniform(0.0, 0.5)), 'hold': float(r.uniform(2.0, 4.0)), 'learner': True}
        away = {'kind': 'walkstop', 'v': C4.V_PRIMARY, 't_stop': float(r.uniform(3.0, 5.0)), 'hold': float(r.uniform(1.5, 3.0)), 'heading': 'final',
                'learner': True}
        if kind == 'rest_turn':
            seq = [prefix, turn] + ([away] if r.uniform() < S.get('p_away_after_turn', 0.5) else [])
        elif kind == 'walk_turn':
            seq = [dict(turn, t_cmd=float(r.uniform(2.5, 10.0)), hold=float(r.uniform(3.0, 6.0)))]
        elif kind == 'walkaway':
            seq = [prefix, dict(away, heading='keep', t_stop=float(r.uniform(2.6, 5.0)), hold=float(r.uniform(2.0, 4.0)))]
        else:                                                   # plain walk with the learner's own stop
            seq = [{'kind': 'walkstop', 'v': C4.V_PRIMARY, 't_stop': float(r.uniform(4.0, 10.0)), 'hold': float(r.uniform(2.0, 4.0)), 'learner': True}]
        return kind, seq

    # ------------------------------------------------------------------ frozen drivers (training prefix)
    def _frozen_pol(self, name):
        if name not in self._frozen:
            from stable_baselines3 import PPO
            z = {'W': C4.W_CLR_ZIP, 'S17': C4.S_ZIP}[name]
            self._frozen[name] = PPO.load(z, device='cpu')
        return self._frozen[name]

    @staticmethod
    def view(obs, drv_kind):
        if drv_kind == 'walker':
            return np.delete(obs, CMD_FEATS)
        if drv_kind == 'stop':
            return np.delete(obs, TURN_FEATS)
        return obs

    def driver(self):
        seg = self.seq[self.si]
        if self.req_t is None:
            return seg.get('walk_drv')
        return seg.get('stop_drv')

    # ------------------------------------------------------------------ gym API
    def reset(self, *a, **k):
        if self.train_spec is not None:
            self.ep_kind, self.seq = self._draw_train_seq()
        else:
            self.ep_kind, self.seq = 'eval', copy.deepcopy(self.seq_eval)
        self.si = 0
        self.t_off = 0.0
        self.segs = []
        self.trace4 = []
        self.prefix_failed = None
        self._rew4_state = {}
        obs, info = super().reset(*a, **k)
        self._seg_open(first=True)
        e = self.env
        e.command.vec[0] = float(e.command.vec[0])
        self._set_speed(self.seq[0])
        if self.train_spec is not None:
            obs = self._run_prefix(obs)
        return obs, info

    def _set_speed(self, seg):
        """first segment: the Pi floor profile ramp to the segment's speed (training env default 0.025)."""
        v = float(seg.get('v', self.v_turn if seg['kind'] == 'turn' else C4.V_PRIMARY))
        e = self.env
        base = e.ctrl.inner if isinstance(e.ctrl, CtrlProxy) else e.ctrl
        if abs(v - C4.V_PRIMARY) > 1e-9 or seg['kind'] == 'turn':
            e.ctrl = CtrlProxy(Ramp(base, v), self)

    def _run_prefix(self, obs):
        while not self.seq[self.si].get('learner', True):
            seg = self.seq[self.si]
            drv = self.driver()
            kind = 'walker' if drv == 'W' else 'stop'
            a = self._frozen_pol(drv).predict(self.view(obs, kind)[None], deterministic=True)[0][0]
            obs, r, term, trunc, info = self.step(a)
            if term:
                self.prefix_failed = self.segs[-1] if self.segs else {'stop': 'prefix'}
                return self.reset(seed=None)[0]                    # a fall before the learner acts: draw a new episode (counted in prefix stats)
            if trunc:                                               # (only if the sequence had no learner segment)
                return obs
            del seg
        return obs

    # ------------------------------------------------------------------ segments
    def _seg_open(self, first=False):
        e = self.env
        seg = self.seq[self.si]
        self._seg = {'i': self.si, 'kind': seg['kind'], 'angle': seg.get('angle'), 'xy0': e.data.qpos[0:2].copy(), 'yaw0': float(e.yaw()),
                     'h_ref': float(e.command.heading_target), 't0_glob': self.t_off + float(e.episode.t), 'walk_max_head_deg': 0.0,
                     'xy_req': None, 'cmd_prev': None, 'brake_latency_s': None, 'req_t': None, 'learner': seg.get('learner', True)}

    def _seg_tick(self):
        e = self.env
        S = self._seg
        t = float(e.episode.t)
        yaw = float(e.yaw())
        if self.req_t is None and self.turn is None:
            S['walk_max_head_deg'] = max(S['walk_max_head_deg'], abs(math.degrees(C4.wrap(yaw - float(e.command.heading_target)))))
        if self.req_t is not None and S['req_t'] is None:
            S['req_t'] = self.req_t
            S['xy_req'] = e.data.qpos[0:2].copy()
            S['v_at_req'] = float(e.command.vec[0])
        if S['req_t'] is not None and S['brake_latency_s'] is None:
            v = float(e.ctrl.v) if hasattr(e.ctrl, 'v') else float(e.command.vec[0])
            if v < S['v_at_req'] - 1e-12 or S['v_at_req'] <= 1e-12:
                S['brake_latency_s'] = round(t - S['req_t'] + e.dt, 4)       # request -> first tick whose command is lower (the tick it acts on)
        ref = self.planned(t) if self.plan3 is not None else float(e.command.heading_target)
        tr = self.trace4
        tg = self.t_off + t
        if not tr or tg - tr[-1][0] >= 0.1 - 1e-9:
            p = e.data.qpos
            tr.append((round(tg, 2), round(float(p[0]), 4), round(float(p[1]), 4), round(math.degrees(yaw), 2), round(math.degrees(ref), 2),
                       self.si, self._phase4()))

    def _phase4(self):
        if self.req_t is not None:
            return 'standing' if self.standing else 'braking'
        if self.turn is not None:
            return 'finish' if getattr(self, '_done_t', None) is not None else 'turn'
        return 'walk' if self.seq[self.si]['kind'] == 'walkstop' else 'start'

    def _seg_close(self, info, term):
        e = self.env
        S = self._seg
        v = info.get('v9') or {}
        s15 = v.get('s15') or self.summary15()
        t17 = v.get('t17') or {}
        res15 = s15.get('result') or {}
        res17 = t17.get('result') or {}
        stop = (v.get('stop') or self._m.get('stop') or '') if term else ''
        H = s15.get('hold') or {}
        h = S['h_ref'] if self.turn is None else self.turn['h_final']
        fwd = np.array([math.cos(S['h_ref']), math.sin(S['h_ref'])])
        lat = np.array([-fwd[1], fwd[0]])
        d_req = (S['xy_req'] - S['xy0']) if S['xy_req'] is not None else (e.data.qpos[0:2] - S['xy0'])
        row = {'i': S['i'], 'kind': S['kind'], 'angle': S['angle'], 'learner': S['learner'], 'stop': stop, 'protective': float(bool(stop)),
               'standing': s15.get('standing_t') is not None, 'settle_s': s15.get('settle_s'), 'steps_after': s15.get('steps_after'),
               'swing_at_req': s15.get('swing_at_req'), 'travel_req_to_standing_m': s15.get('travel_req_to_standing_m'),
               'brake_latency_s': S['brake_latency_s'], 'stop_success': float(bool(res15.get('success'))), 'stop_checks': res15.get('checks'),
               'hold_slide_mm': 1000 * H['slide_m'] if 'slide_m' in H else None, 'hold_speed_mmps': 1000 * H['speed_avg_max'] if 'speed_avg_max' in H else None,
               'hold_tilt_change_deg': H.get('tilt_change_max'), 'peak_pitch_deg': s15.get('peak_pitch_deg'),
               'advance_m': float(d_req @ fwd), 'lateral_m': float(d_req @ lat), 'walk_max_head_deg': S['walk_max_head_deg'],
               't0_glob': S['t0_glob'], 't_end_glob': self.t_off + float(e.episode.t), 'final_heading_err_deg': math.degrees(C4.wrap(float(e.yaw()) - h))}
        if S['kind'] == 'turn':
            ck = res17.get('checks') or {}
            m18 = self.m18
            row.update({'turn_v17_success': float(bool(res17.get('success'))), 'turn_strict': float(bool(res17.get('strict_hold_success')) and bool(ck.get('heading_within_tol'))),
                        'heading_ok': float(bool(ck.get('heading_within_tol'))), 'final_err_deg': t17.get('final_err_deg'), 'overshoot_deg': t17.get('overshoot_deg'),
                        'turn_s': t17.get('turn_s'), 'displacement_m': t17.get('displacement_m'), 'plan_err_max_deg': self.x3['plan_err_max_deg'],
                        'plan_trip_t': self.x3['plan_trip_t'], 'plan_trip_phase': self.x3['plan_trip_phase'], 'peak_rate_dps': self.x3['peak_rate_dps'],
                        'brake_timeout': m18.get('brake_timeout'), 'err_brake_deg': m18.get('err_brake'), 'err_stand_deg': m18.get('err_stand'),
                        'cmd_to_brake_s': (t17.get('stop_req_t') - t17.get('cmd_t')) if t17.get('stop_req_t') is not None and t17.get('cmd_t') is not None else None,
                        'strict_checks': res17.get('strict_checks'), 'checks': ck})
            if self.turn is not None:
                row['radius_m'] = float(np.linalg.norm(e.data.qpos[0:2] - self.turn['xy0']))
        self.segs.append(row)
        return row

    def _restart(self, seg):
        e = self.env
        ep = e.episode
        self.t_off += float(ep.t)
        ep.t = 0.0
        e.command.phase = 0.0
        last = copy.deepcopy(ep.sensor_buf[-1])
        for i in range(len(ep.sensor_buf)):
            ep.sensor_buf[i] = copy.deepcopy(last)
        for i in range(len(ep.action_buf)):
            ep.action_buf[i] = np.zeros_like(np.asarray(ep.action_buf[i], float))
        e.v2.res_f = np.zeros_like(e.v2.res_f)
        ep.last_action = np.zeros(8)
        ep.last_action2 = np.zeros(8)
        base = e.ctrl.inner if isinstance(e.ctrl, CtrlProxy) else e.ctrl
        while isinstance(base, Ramp):
            base = base.inner
        v = float(seg.get('v', self.v_turn if seg['kind'] == 'turn' else C4.V_PRIMARY))
        e.ctrl = CtrlProxy(Ramp(base, v), self)
        e.command.vec[0] = 0.0
        e.command.vec[2] = 0.0
        yaw = float(e.yaw())
        if seg['kind'] == 'walkstop' and seg.get('heading') == 'final' and self.turn is not None:
            h = float(self.turn['h_final'])                        # walk along the commanded new heading
        else:
            h = yaw
        e.command.heading_target = h
        tplan, splan = self._seg_plans(seg)
        # V15 / V17 / V18 / V3 per-segment state (as their reset())
        self.req_t, self.fade, self.beta, self.standing = None, 0.0, 0.0, False
        self.splan = splan
        self.m15 = m15_fresh(splan)
        self._m['ticks'] = 10 ** 9
        e._max_steps = 10 ** 9
        self._gwin, self._settle_acc = [], 0.0
        self.lam, self._ho_t = 1.0, None
        self._acc, self._qacc, self._fin_acc = 0.0, 0.0, 0.0
        self._done_t = None
        self.m18 = m18_fresh()
        self.turn, self.tplan = None, tplan
        self.m17 = m17_fresh(tplan)
        self.plan3 = None
        self.x3 = {'plan_err_max_deg': 0.0, 'plan_trip_t': None, 'plan_trip_phase': None, 'peak_rate_dps': 0.0, 'trace': self.x3.get('trace', []), 'h0_deg': None}
        self._rew4_state = {}
        # walking scorer bookkeeping (V8): the new line starts here, along the new heading target
        fwd = np.array([math.cos(h), math.sin(h)])
        self._m.update({'xy0': e.data.qpos[0:2].copy(), 'fwd': fwd, 'lat': np.array([-fwd[1], fwd[0]]), 'h0': h})
        if hasattr(self, '_ep') and isinstance(self._ep, dict):
            self._ep['done_window'] = False
            self._ep['alt0'] = int(e.tracker.alt_steps)
        raw = e.observe()
        obs = self._learner_obs(raw)
        self._seg_open()
        return obs

    # ------------------------------------------------------------------ step
    def _turn_step(self, action):
        R = self.rew4
        e = self.env
        before_req = self.req_t is None
        out = self._turn_step_profiled(action)
        if R is None or self.turn is None:
            return out
        obs, r, term, trunc, info = out
        if not term:
            tr = self.turn
            t = float(e.episode.t)
            yaw = float(e.yaw())
            ep = abs(math.degrees(C4.wrap(yaw - self.planned(t))))
            r -= R['w_plan'] * c2(ep, R['plan_free_deg'], R['plan_full_deg'])
            x = (t - tr['t0']) / tr['T']
            remaining = math.degrees(abs(tr['delta'])) * (1.0 - C4.profile_g(self.prof, x, math.degrees(abs(tr['delta']))))
            es = self.err_deg()
            rate = abs(math.degrees(float(e.gyro_robot()[2])))
            if remaining <= R['near_deg'] or x >= 1.0:
                r -= R['w_over'] * c2(max(0.0, es), R['over_free_deg'], R['over_full_deg'])
            if x >= 1.0:
                r -= R['w_spin'] * c2(rate, R['spin_free_dps'], R['spin_full_dps'])
                if not self._rew4_state.get('reached') and abs(es) <= R['reach_deg'] and rate <= R['reach_rate_dps']:
                    self._rew4_state['reached'] = True
                    r += R['w_reach']
            if before_req and self.req_t is not None and abs(es) > R['partial_deg']:
                r -= R['w_partial']                                  # braked (finish timeout) well short of / past the target
        return obs, r, term, trunc, info

    def _stop_step17(self, action):
        out = super()._stop_step17(action)
        R = self.rew4
        if R is None or self.turn is None or not self.standing:
            return out
        obs, r, term, trunc, info = out
        r += R['w_in5'] if abs(self.err_deg()) <= 5.0 else -R['w_in5']
        return obs, r, term, trunc, info

    def step(self, action):
        obs, r, term, trunc, info = super().step(action)
        self._seg_tick()
        if term or trunc:
            row = self._seg_close(info, term)
            if (not term) and self.si < len(self.seq) - 1:
                self.si += 1
                obs = self._restart(self.seq[self.si])
                return obs, r, False, False, {}
            info = dict(info)
            info['seq4'] = {'kind': self.ep_kind, 'segs': self.segs, 'n_segs': len(self.seq), 'completed_segs': len(self.segs) - int(bool(term)),
                            'last': row, 'trace': self.trace4}
        return obs, r, term, trunc, info


def make_env(cfg_d, rank, seed, **kw):
    def _init():
        from stable_baselines3.common.monitor import Monitor
        inner = Pres4Env(cfg_d, **kw)
        inner.rank = rank
        env = Monitor(inner)
        env.reset(seed=seed + rank)
        return env
    return _init
