"""V8 training / evaluation environment (SIMULATION ONLY).

V8Env = V06-B's full-episode composite env (b/b_env.V06BResEnv: V05Env inside, frozen V05-A 450K + frozen V06-A2 400K startup
correction, V06-A2's start states and startup / hand-over costs, V05-A's full reward with the V04 touchdown terms, every
randomization and stop rule) with:
  * the learner's action e added for the WHOLE episode with authority K8 = 0.5 (not gated by the startup window):
        a = clip(a_V05A + K_s w(t) d_A2 + K8 e, -1, 1)          (e = 0 -> exactly V06-A2's composite, the Pi walker)
  * the 1.806 kg mass model (common.MASS via robust.juan);
  * EPISODES: the Pi floor launcher ('pi': settled crouch, gait phase 0, 0 -> 0.025 m/s at 0.010 m/s^2, 250 policy ticks = 5 s, then
    the Pi's return-to-crouch sequence, pi_return) with probability p_pi, otherwise V06-A2's native profile ('native': 0.065 m/s,
    V05's time-scaled ramp 0.013 m/s^2, 8 s training / 10 s evaluation, no return);
  * the branch's FRICTION treatment (the ONLY difference between V8-A / B / C), applied after the env's own physics randomization
    so every other random draw is identical: 'fixed' mu, 'bands' (one band per episode in strict rotation -> exactly balanced
    exposure, mu uniform inside the band, own RNG stream), or 'parent' (V06-A2's own U(0.5, 1.2) draw, unchanged);
  * the V8 objective (R8) on top of the parent's reward, identical for every branch. Simulation-only truth (contacts, foot slip,
    true displacement) is used for reward / evaluation only; e's inputs are the Pi-available 116 entries.

V8 objective (per 20 ms tick, costs subtracted, all bounded):
  lag      w_lag   x min(1, ((x_cmd - x - 15 mm) / 30 mm)^2)       torso behind the integrated command  -> no standing / shuffling
  ahead    w_ahead x min(1, ((x - x_cmd - 30 mm) / 30 mm)^2)       torso ahead of the command           -> no lunging
  slip     w_slip  x sum over PLANTED feet (load >= 0.25 BW) min(1, (sole speed / 40 mm/s)^2)       -> no sliding the feet
  drag     w_drag  per foot touching (< 1 mm), lightly loaded (< 0.25 BW) and sliding forward (> 30 mm/s)
  lateral  w_lat   x min(1, ((|y| - 20 mm) / 30 mm)^2);  heading w_head x min(1, ((|heading error| - 5 deg) / 10 deg)^2)
  attitude (after 2.5 s, where V06-A2's startup attitude cost ends) w_att x min(1, ((|dpitch| - 4) / 4)^2 + 0.5 ((|droll| - 4) / 4)^2)
  step     + w_step per CLEAN ALTERNATING step: foot unloaded (< 0.05 BW) >= 40 ms, peak clearance >= 3 mm, lands >= 8 mm further
           forward than it lifted, opposite foot to the previous clean step
  effort   w_e mean(e^2) + w_e_smooth mean((e - e_prev)^2)
  Per tick the V8 part of the reward is  w_alive8 (1.0) - min(c8_cap 1.0, sum of the costs above) + step bonuses, i.e. in [0, 1] plus
  bonuses: every walking tick is worth >= 0, so ending the episode early can only forfeit V8 reward (standing still: ~0.2 / tick
  from the saturated lag cost; walking at the command: ~1.0 / tick).
  PROTECTIVE STOP during walking (the env's floor limits: tilt 15 deg, rotation 3 rad/s, heading 20 deg; fall; 3 BW break):
           the parent's -10, plus in 'pi' episodes the return-failure penalty (an unfinished walk never reaches the return).
           v8_preflight checks on the parent's own episodes that no early stop collects more return than walking on.
  RETURN ('pi' episodes, after tick 250): + w_ret_ok if the Pi return sequence completes, else w_ret_fail (negative)
"""
import math

import numpy as np

import common as CM  # noqa: F401  (paths, mass placements, local V06A_PASSED, Juan stub)
import v06_startup as S
from b_env import V06BResEnv

EPISODES = dict(p_pi=0.6, pi=dict(v=0.025, accel=0.010, walk_ticks=250), native=dict(v=0.065, accel=0.013, seconds=8.0),
                native_eval_seconds=10.0, p_robot=1.0, p_phase0=1.0, kick_p=0.5, settle_s=[0.5, 1.5], eval_settle_s=2.0)
R8 = dict(w_alive8=1.0, c8_cap=1.0, w_lag=0.8, lag_free=0.015, lag_scale=0.030, w_ahead=0.3, ahead_free=0.030, ahead_scale=0.030,
          w_slip=0.4, slip_scale=0.040, planted_bw=0.25, w_drag=0.2, drag_mm=1.0, drag_bw=0.25, drag_v=0.03,
          w_lat=0.3, lat_free=0.020, lat_scale=0.030, w_head=0.3, head_free=5.0, head_scale=10.0,
          w_att=0.2, att_free=4.0, att_scale=4.0, w_step=0.5, step_min_fwd=0.008, step_min_clear=0.003, swing_bw=0.05, land_bw=0.15,
          swing_min_s=0.04, w_e=0.02, w_e_smooth=0.02, w_ret_ok=5.0, w_ret_fail=-10.0)


def c8_max(r):
    return (r['w_lag'] + r['w_ahead'] + 2 * r['w_slip'] + 2 * r['w_drag'] + r['w_lat'] + r['w_head'] + 1.5 * r['w_att']
            + r['w_e'] + 4 * r['w_e_smooth'])


def planned_distance(v, accel, seconds):
    tr = v / accel
    return 0.5 * accel * min(seconds, tr) ** 2 + v * max(0.0, seconds - tr)


class V8Env(V06BResEnv):
    def __init__(self, cfg_d, overrides=None):
        super().__init__(cfg_d)
        v8 = cfg_d.get('robust', {}).get('v8', {})
        self.k8 = float(v8.get('k8', CM.K8))
        self.r8 = {**R8, **(v8.get('reward') or {}), **((overrides or {}).get('reward') or {})}
        self.epi = {**EPISODES, **(v8.get('episodes') or {})}
        self.friction = dict(v8.get('friction') or {'kind': 'parent'})
        self.c8max = c8_max(self.r8)
        e = self.env
        e.eval_mode = 'goal'
        self.v.update({'p_robot': self.epi['p_robot'], 'p_phase0': self.epi['p_phase0'], 'kick_p': self.epi['kick_p'],
                       'settle_s': tuple(self.epi['settle_s'])})
        self._orig_rp = e.randomize_physics
        e.randomize_physics = self._randomize_physics
        self._mu_next, self._mu_eff = None, float('nan')
        self._fcount, self._fseed, self.rank = 0, None, 0
        self.eval_cfg, self.trace, self.last_parts = None, None, {}
        self.realized = []                     # (band, mu) per training episode, for the realized-distribution log

    # ------------------------------------------------------------------ friction
    def _randomize_physics(self):
        self._orig_rp()                         # the env's own draws (friction included) -> every other draw unchanged
        mu = self._mu_next
        if mu is not None:
            e = self.env
            e.model.geom_friction[:, 0] = e.nominal['friction'][:, 0] * float(mu)
            e.domain.friction_scale = float(mu)

    def _draw_friction(self, rng_seed):
        fr = self.friction
        if self.eval_cfg is not None:
            return self.eval_cfg['mu'], 'eval'
        kind = fr['kind']
        if kind == 'parent':
            return None, 'parent'
        if kind == 'fixed':
            return float(fr['mu']), 'fixed'
        if kind == 'bands':
            bands = fr['bands']
            i = (self._fcount + self.rank) % len(bands)
            g = np.random.default_rng([int(rng_seed), int(self._fcount), 8])
            lo, hi = bands[i]
            return float(g.uniform(lo, hi)), f'band{i}'
        raise ValueError(f'unknown friction treatment {fr}')

    def effective_mu(self):
        """MuJoCo's combined sliding friction of the active sole / floor contacts (nan if no sole contact)."""
        e = self.env
        d = e.data
        soles = set(int(g) for g in self._soles)
        vals = [float(d.contact[i].friction[0]) for i in range(d.ncon) if int(d.contact[i].geom1) in soles or int(d.contact[i].geom2) in soles]
        return float(np.mean(vals)) if vals else float('nan')

    # ------------------------------------------------------------------ evaluation controls
    def set_eval(self, placement, kg, profile, mu, settle_s=None, trace=False):
        """fixed mass, fixed friction mu (None = the env's own draw), robot start (settled crouch, phase 0, no kick), fixed profile."""
        self.eval_cfg = dict(placement=placement, kg=float(kg), profile=profile, mu=None if mu is None else float(mu),
                             settle_s=float(self.epi['eval_settle_s'] if settle_s is None else settle_s))
        e = self.env
        e.eval_case = 'randomized'
        e.forced_mass = (placement, float(kg))
        s = self.eval_cfg['settle_s']
        # a start that cannot hold the crouch is re-drawn (up to 6 times, V06's training rule): the Pi's 2 s static check refuses to
        # start a trial whose robot is not standing, so such a state never precedes a real trial. The policy does not act during
        # the settle, so every policy gets the identical start; a start still unstandable after 6 re-draws stays in the counts.
        self.v.update({'p_robot': 1.0, 'kick_p': 0.0, 'p_phase0': 1.0, 'settle_s': (s, s), 'max_resample': 6})
        self.trace = [] if trace else None
        return self.eval_cfg

    # ------------------------------------------------------------------ gym API
    def reset(self, *, seed=None, options=None):
        e = self.env
        if seed is not None:
            self._fseed = int(seed)
        if self._fseed is None:
            self._fseed = 0
        if self.eval_cfg is not None:
            e.set_nominal_physics()             # evaluation only: no carry-over of the previous episode's physics (see Walk V7)
        self._mu_next, band = self._draw_friction(self._fseed)
        self._fcount += 1
        obs, info = super().reset(seed=seed, options=options)
        rng = e.np_random
        if self.eval_cfg is not None:
            kind = self.eval_cfg['profile']
        else:
            kind = 'pi' if rng.uniform() < self.epi['p_pi'] else 'native'
        if kind == 'pi':
            v, acc, ticks = self.epi['pi']['v'], self.epi['pi']['accel'], int(self.epi['pi']['walk_ticks'])
        else:
            sec = self.epi['native_eval_seconds'] if self.eval_cfg is not None else self.epi['native']['seconds']
            v, acc, ticks = self.epi['native']['v'], self.epi['native']['accel'], int(round(sec / e.dt))
        from blue_bot_rl.v2.env_goal import GoalController
        D = 50.0
        e.goal['D'] = D
        e.goal['d_prev'] = D
        e.target = e.start_xy + D * e.ahead
        e.v_ep = v
        e.g['v_max'] = v
        e.ctrl = GoalController({**e.g, 'v_max': v, 'accel': acc, 'decel': acc}, D)
        e._max_steps = ticks
        d = e.data
        h0 = e.yaw()
        fwd = np.array([math.cos(h0), math.sin(h0)])
        pts = e.soles()[0]
        mu_eff = self._measure_mu()
        self._mu_eff = mu_eff
        if self.eval_cfg is None:
            self.realized.append((band, float(e.domain.friction_scale), mu_eff))
        g = e.gravity_robot()
        self._m = {'kind': kind, 'ticks': ticks, 'v': v, 'accel': acc, 'band': band, 'mu': float(e.domain.friction_scale), 'mu_eff': mu_eff,
                   'xy0': d.xpos[e.root][:2].copy(), 'fwd': fwd, 'lat': np.array([-fwd[1], fwd[0]]), 'h0': h0,
                   'p0': math.degrees(math.atan2(g[0], -g[2])), 'r0': math.degrees(math.atan2(-g[1], -g[2])),
                   'soles_prev': pts[:, :2].copy(), 'air': [None, None], 'last_step_foot': -1, 'steps': 0, 'swings': 0, 'shuffles': 0,
                   'clear_peaks': [], 'slide_mm': 0.0, 'slide_mm_feet': [0.0, 0.0], 'drag_ticks': 0, 'n': 0, 'e_prev': np.zeros(8),
                   'pitch_fwd_15': 0.0, 'pitch_back_15': 0.0, 'roll_abs_15': 0.0, 'lat_max': 0.0, 'head_max': 0.0,
                   'c': {k: 0.0 for k in ('lag', 'ahead', 'slip', 'drag', 'lat', 'head', 'att', 'step', 'effort', 'stop', 'ret', 'a2')},
                   'standable': info.get('v06_start', 'robot') == 'robot', 'stop': '', 'stop_t': None, 'ret': None, 'e_abs': 0.0}
        info = dict(info)
        info['v8_start'] = {'kind': kind, 'band': band, 'mu': self._m['mu'], 'mu_eff': mu_eff, 'standable': self._m['standable']}
        return obs, info

    def _measure_mu(self):
        mu = self.effective_mu()
        return mu

    # ------------------------------------------------------------------ V8 objective terms (simulation truth)
    def _v8_terms(self, e8):
        e, r, m = self.env, self.r8, self._m
        d = e.data
        dt = e.dt
        t = e.episode.t
        xy = d.xpos[e.root][:2] - m['xy0']
        x, y = float(xy @ m['fwd']), float(xy @ m['lat'])
        xc = float(getattr(e.ctrl, 'est', 0.0))
        c = {}
        c['lag'] = r['w_lag'] * min(1.0, (max(0.0, xc - x - r['lag_free']) / r['lag_scale']) ** 2)
        c['ahead'] = r['w_ahead'] * min(1.0, (max(0.0, x - xc - r['ahead_free']) / r['ahead_scale']) ** 2)
        pts, vel = e.soles()
        loads = np.asarray(e.tracker.loads, float) / e.weight
        slip, drag = 0.0, 0.0
        fxy = d.xpos[e.foot_bodies][:, :2]
        for f in range(2):
            # sliding speed = horizontal velocity of the foot's lowest (contact) point as a material point of the foot
            # (soles()' POSITION jumps between box corners as the foot rocks, its velocity does not)
            sp = float(np.linalg.norm(vel[f, :2]))
            disp = sp * dt
            if loads[f] >= r['planted_bw']:
                slip += min(1.0, (sp / r['slip_scale']) ** 2)
                m['slide_mm'] += 1000 * disp
                m['slide_mm_feet'][f] += 1000 * disp
            fwd_v = float(vel[f, :2] @ m['fwd'])
            if pts[f, 2] < r['drag_mm'] / 1000 and loads[f] < r['drag_bw'] and fwd_v > r['drag_v']:
                drag += 1.0
                m['drag_ticks'] += 1
            # swing / clean-step detection
            a = m['air'][f]
            if a is None and loads[f] < r['swing_bw']:
                m['air'][f] = {'t': t, 'xy': fxy[f].copy(), 'peak': float(pts[f, 2])}
            elif a is not None:
                a['peak'] = max(a['peak'], float(pts[f, 2]))
                if loads[f] >= r['land_bw']:
                    if t - a['t'] >= r['swing_min_s'] - 1e-9:
                        m['swings'] += 1
                        m['clear_peaks'].append(1000 * a['peak'])
                        if a['peak'] < r['step_min_clear']:
                            m['shuffles'] += 1
                        fwd = float((fxy[f] - a['xy']) @ m['fwd'])
                        if a['peak'] >= r['step_min_clear'] and fwd >= r['step_min_fwd'] and f != m['last_step_foot']:
                            m['steps'] += 1
                            m['last_step_foot'] = f
                            c['step'] = c.get('step', 0.0) - r['w_step']           # a bonus (negative cost)
                    m['air'][f] = None
        m['soles_prev'] = pts[:, :2].copy()
        c['slip'] = r['w_slip'] * slip
        c['drag'] = r['w_drag'] * drag
        c['lat'] = r['w_lat'] * min(1.0, (max(0.0, abs(y) - r['lat_free']) / r['lat_scale']) ** 2)
        head = abs(math.degrees(e.heading_error()))
        c['head'] = r['w_head'] * min(1.0, (max(0.0, head - r['head_free']) / r['head_scale']) ** 2)
        g = e.gravity_robot()
        dp = math.degrees(math.atan2(g[0], -g[2])) - m['p0']
        dr = math.degrees(math.atan2(-g[1], -g[2])) - m['r0']
        c['att'] = 0.0
        if t > S.W_END_S:
            c['att'] = r['w_att'] * min(1.5, (max(0.0, abs(dp) - r['att_free']) / r['att_scale']) ** 2
                                        + 0.5 * (max(0.0, abs(dr) - r['att_free']) / r['att_scale']) ** 2)
        c['effort'] = r['w_e'] * float(np.mean(e8 ** 2)) + r['w_e_smooth'] * float(np.mean((e8 - m['e_prev']) ** 2))
        m['e_prev'] = e8.copy()
        if t <= 1.5 + 1e-9:
            m['pitch_fwd_15'], m['pitch_back_15'] = max(m['pitch_fwd_15'], dp), min(m['pitch_back_15'], dp)
            m['roll_abs_15'] = max(m['roll_abs_15'], abs(dr))
        m['lat_max'], m['head_max'] = max(m['lat_max'], abs(y)), max(m['head_max'], head)
        m['x'], m['y'], m['xc'], m['head'] = x, y, xc, head
        m['e_abs'] += float(np.mean(np.abs(self.k8 * e8)))
        m['n'] += 1
        for k, v in c.items():
            m['c'][k] += v
        costs = sum(v for k, v in c.items() if k != 'step')
        bonus = -c.get('step', 0.0)
        capped = min(r['c8_cap'], costs)
        m['c8_capped'] = m.get('c8_capped', 0.0) + capped
        if self.trace is not None:
            self.trace.append({'t': t, 'x': x, 'y': y, 'xc': xc, 'cmd': float(e.command.vec[0]), 'head': math.degrees(e.heading_error()),
                               'pitch': dp, 'roll': dr, 'tilt': math.degrees(math.acos(float(np.clip(-g[2], -1, 1)))),
                               'gyro': float(np.linalg.norm(e.gyro_robot())), 'loads': loads.copy(), 'clear': pts[:, 2].copy(),
                               'slide_mm': m['slide_mm'], 'slide_feet': list(m['slide_mm_feet']), 'steps': m['steps'],
                               'q_cmd': np.asarray(e.episode.target_buf[-1], float).copy(),
                               'q_meas': (d.qpos[e.qpos_idx] - e.servo.joint_offset).copy(), 'e_abs': float(np.mean(np.abs(self.k8 * e8)))})
        return capped - r['w_alive8'] - bonus          # subtracted from the reward: + alive allowance - capped costs + step bonus

    # ------------------------------------------------------------------ step
    def step(self, action):
        e, ep, m, r8 = self.env, self._ep, self._m, self.r8
        t0 = e.episode.t
        w = S.window(t0)
        e8 = np.clip(np.asarray(action, np.float64), -1.0, 1.0)
        d_s = self.su.delta(S.learner_obs(self._bn, t0, self._a_base[None]))[0] if w > 0.0 else np.zeros(8)
        a_par = S.compose(self._a_base, d_s, t0, self.k_s)                   # V06-A2's composite action (the Pi walker)
        a = a_par if not np.any(e8) else np.clip(np.asarray(self._a_base) + self.k_s * w * d_s + self.k8 * e8, -1.0, 1.0)
        self.last_parts = {'t': t0, 'w': w, 'a_base': np.asarray(self._a_base).copy(), 'd_s': d_s, 'e': e8, 'a_par': a_par, 'a': a}
        raw, r, term, trunc, info = e.step(a)
        cost = 0.0
        if t0 < S.W_END_S:                                                   # V06-A2's startup / hand-over costs (parent objective)
            cost += self._costs(d_s, w)
            ep['d_prev'] = d_s
            if e.episode.t >= S.W_END_S - 1e-9 and not ep['done_window']:
                ep['done_window'] = True
                if int(e.tracker.alt_steps) - ep['alt0'] < self.a2['min_alt_steps']:
                    cost += self.a2['w_stall_end']
                    ep['c']['stall'] += self.a2['w_stall_end']
        m['c']['a2'] += self.lam * cost
        c8 = self._v8_terms(e8)
        r = float(r) - self.lam * cost - c8
        ticks_done = int(round(e.episode.t / e.dt))
        if term:
            mm = info.get('episode_metrics', {})
            stop = (getattr(e, 'goal', {}) or {}).get('stop') or ('broke' if info.get('broke', 0) > 0 else 'fell')
            m['stop'], m['stop_t'] = stop, e.episode.t
            pen = -r8['w_ret_fail'] if m['kind'] == 'pi' else 0.0      # (+ the parent's own -10 already in r)
            r -= pen
            m['c']['stop'] += pen
            del mm
        elif m['kind'] == 'pi' and ticks_done >= m['ticks']:
            rec = [] if self.trace is not None else None
            ret = __import__('pi_return').run_return(e, np.asarray(e.episode.target_buf[-1], float), record=rec,
                                                     frame=(m['xy0'], m['fwd'], m['p0'], m['r0']))
            m['ret'] = ret
            if rec is not None:
                self.ret_trace = rec
            bonus = r8['w_ret_ok'] if ret['success'] else r8['w_ret_fail']
            r += bonus
            m['c']['ret'] -= bonus
            term, trunc = True, False
        obs = self._learner_obs(raw)
        if term or trunc:
            info = dict(info)
            info['v8'] = self.episode_summary()
        return obs, r, bool(term), bool(trunc), info

    def _learner_obs(self, raw):
        self._raw = np.asarray(raw, float).copy()          # the raw observation this tick's action is computed from (parity checks)
        return super()._learner_obs(raw)

    def episode_summary(self):
        m = self._m
        ret = m['ret'] or {}
        travel = float(m.get('x', 0.0))
        plan = planned_distance(m['v'], m['accel'], m['ticks'] * self.env.dt)
        return {'kind': m['kind'], 'band': m['band'], 'mu': m['mu'], 'mu_eff': m['mu_eff'], 'standable': float(m['standable']),
                'stopped': float(bool(m['stop'])), 'stop': m['stop'], 'stop_t': m['stop_t'] if m['stop_t'] is not None else float('nan'),
                'completed': float(not m['stop']), 'travel_m': travel, 'planned_m': plan, 'cmd_dist_m': float(m.get('xc', 0.0)),
                'travel_ratio': travel / plan, 'slide_mm': m['slide_mm'], 'slide_l_mm': m['slide_mm_feet'][0], 'slide_r_mm': m['slide_mm_feet'][1],
                'steps': m['steps'], 'swings': m['swings'], 'shuffles': m['shuffles'],
                'clear_mm': float(np.median(m['clear_peaks'])) if m['clear_peaks'] else 0.0,
                'drag_share': m['drag_ticks'] / max(2 * m['n'], 1), 'lat_m': float(m.get('y', 0.0)), 'lat_max_m': m['lat_max'],
                'head_deg': float(m.get('head', 0.0)), 'head_max_deg': m['head_max'],
                'pitch_fwd_15': m['pitch_fwd_15'], 'pitch_back_15': m['pitch_back_15'], 'roll_abs_15': m['roll_abs_15'],
                'e_abs_mean': m['e_abs'] / max(m['n'], 1), 'n_ticks': m['n'],
                'ret_attempted': float(m['ret'] is not None), 'ret_success': float(bool(ret.get('success', False))),
                'ret_reason': ret.get('reason', ''), 'ret_t_trip': ret.get('t_trip') if ret.get('t_trip') is not None else float('nan'),
                'ret_tilt_max': ret.get('tilt_max', float('nan')), 'ret_final_tilt': ret.get('final_tilt', float('nan')),
                'ret_slide_mm': float(sum(ret.get('slide_mm', [0.0, 0.0]))) if ret else float('nan'),
                **{f'c8_{k}': v for k, v in m['c'].items()}}


def make_env(cfg_d, rank, seed):
    def _init():
        from stable_baselines3.common.monitor import Monitor
        import common as _CM  # noqa: F401
        inner = V8Env(cfg_d)
        inner.rank = rank
        env = Monitor(inner)
        env.reset(seed=seed + rank)
        return env
    return _init
