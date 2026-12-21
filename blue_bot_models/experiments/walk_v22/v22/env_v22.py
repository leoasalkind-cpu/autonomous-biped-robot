"""BlueBot Walk V22 environment (SIMULATION ONLY) = V21Env (V13 stack, Pi-matched servo / bus / IMU model, 50 Hz) with:

  PATTERN    a fixed stepping pattern (common22.PATTERNS: period, swing fraction, lift, crouch, amplitude, stride gain); the phase clock and the
             reference share the parameter object, so a retiming changes both. No level curriculum.
  COMMAND    eval: fixed; train: 0.025 m/s (p 0.7) or 0.05 m/s (p 0.3); 0 -> v at 0.01 m/s^2 from the first walking tick (Pi profile).
  PI STOPS   IMU tilt > 15 deg, body rotation > 3 rad/s, heading > 20 deg (the env's own stops), a joint > 6 deg behind its command for 0.6 s,
             a target step > 0.12 rad in one tick on any of the 8 joints. Active in training AND evaluation.
  ANKLES     final ankle targets (after reference + policy) clamped to the measured calibration interval (calibration/ankle_clearance_20261207)
             intersected with the powered motion window -19.68 .. +18.96 deg; commanded / achieved / unconstrained extremes logged.
  IMPACTS    the simulator's broken-hardware detector: train = V21's relaxed bounds (6 BW, 2.0 x no-load speed); eval = never a stop, logged.
  REWARD     (train) V21's terms (height target 35 mm toe apex) + straight line anchored at the start pose (progress along it, lateral offset,
             heading error, separately) + per-touchdown step quality (cleared, landed ahead, accepted weight) + stance slip, hard landings,
             sustained pitch / roll toward a fall, joint step 4.5 -> 6.88 deg / tick. Every stop pays the stack terminal charge (see FIX).
  METRICS    per episode, launch (0-3 s) and sustained (3 s -> end) separately; per PHYSICAL foot (leg 0 = physical LEFT, ankle ID 5;
             leg 1 = physical RIGHT, ankle ID 1).
"""
import math

import numpy as np

import common22 as C
from env_v21 import V21Env, level_params

LEG_NAME = ('phys_left', 'phys_right')
RW = {'w_prog': 0.05, 'w_lat': 0.10, 'lat_free': 0.005, 'lat_full': 0.06, 'w_head': 0.10, 'head_free': 2.0, 'head_full': 15.0,
      'w_slip': 0.05, 'slip_free': 0.015, 'slip_full': 0.06, 'w_imp': 0.30, 'imp_free': 2.5, 'imp_full': 5.0,
      'w_tilt': 0.20, 'tilt_free': 8.0, 'tilt_full': 14.0, 'w_td': 0.5, 'td_clear_m': 0.030, 'td_ahead_m': 0.025, 'td_load_frac': 0.25,
      'w_jump': 0.30, 'jump_free_deg': 4.5, 'jump_full_deg': 6.88, 'h_target_m': 0.035}
# FIX 2026-12-08 (V22 rerun). The first V22 run (archive_v22_broken_20261207) paid only -10 for a V22 Pi stop (target jump / joint lag),
# while every stop of the inherited V9-V13 stack pays stop_penalty (-50) + R11 stop_charge (all remaining expected penalties at their
# maximum, ~ -1600 early in an episode). A deliberate target jump was therefore ~160x cheaper than falling: the policy learned to end
# episodes with it (353 / 400 stops at 38M). Now every stop in training pays the SAME terminal charge, plus the V22 shaping terms for the
# remaining ticks at their maximum, so stopping is never cheaper than continuing; and a smooth joint-step term (4.5 -> 6.88 deg / tick)
# gives a gradient before the 0.12 rad cliff.
# GENTLE CURRICULUM (2026-12-08, rerun): level c in [0, 1] (trainer: set_cur). c = 0 is V21's own world (its R0 timing, its relaxed stops);
# c = 1 is the target pattern under every Pi protection (evaluation always runs at c = 1). Timing and every stop threshold move together:
# period / swing fraction R0 -> target (stride geometry held equal), tilt 35 -> 15 deg, rotation 8 -> 3 rad/s, heading 60 -> 20 deg,
# target-step stop 0.30 -> 0.12 rad / tick, joint lag 12 -> 6 deg. Height is never penalised: a swing BELOW the pre-registered
# retention floor costs a little (w_low), the V21 height credit stays.
CUR = {'relaxed': {'tilt_deg': 35.0, 'gyro': 8.0, 'heading_deg': 60.0, 'jump_rad': 0.30, 'lag_deg': 12.0}, 'p_replay': 0.2}
RW['w_low'] = 0.5
LOW_FLOOR_M = 0.001 * min(C.MIN_RETAINED['toe_apex_mm'].values())
SHAPING_MAX_PER_TICK = RW['w_lat'] + RW['w_head'] + 2 * RW['w_slip'] + RW['w_imp'] + 2 * RW['w_tilt'] + RW['w_jump'] + 0.05


def lerp(a, b, x):
    return a + (b - a) * x


def c2(x, free, full):
    return min(1.0, (max(0.0, x - free) / max(full - free, 1e-9)) ** 2)


class V22Env(V21Env):
    def __init__(self, cfg_d, pattern='R0', mode='train', cmd=None, train_cmds=((0.025, 0.7), (0.05, 0.3)), ankle=True):
        self.pattern = dict(C.PATTERNS[pattern]) if isinstance(pattern, str) else dict(pattern)
        self.mode, self.cmd_fixed22, self.train_cmds = mode, cmd, train_cmds
        self.cur_cmd = cmd or 0.025
        super().__init__(cfg_d)
        self.set_fixed_level(0.95)
        e = self.env
        if mode == 'eval':
            e.cfg2.break_impact_bw = 1e9
            e.cfg.rewards.break_joint_speed = 1e9
            e.cfg.rewards.break_leg_penetration = 1e9
        self.ankle_iv, self.ankle_files = C.ankle_intervals() if ankle else (None, None)
        if self.ankle_iv:
            self.set_ankle_intervals(self.ankle_iv)
        self._crng = np.random.default_rng([int(getattr(self, 'rank', 0)), 2222])
        self.m = None
        self.target_pattern = dict(self.pattern)
        self.cur, self.c_ep = None, 1.0                  # None = no curriculum (evaluation): target pattern, full Pi protections
        self.rw, self.shaping_max, self.low_floor_m = dict(RW), SHAPING_MAX_PER_TICK, LOW_FLOOR_M     # per-env (V23 arms override)

    # ------------------------------------------------------------------ pattern / command / protections
    def set_pattern(self, pattern):
        self.pattern = dict(C.PATTERNS[pattern]) if isinstance(pattern, str) else dict(pattern)
        self.target_pattern = dict(self.pattern)
        return True

    def set_cur(self, c):
        self.cur = None if c is None else float(min(max(c, 0.0), 1.0))
        return True

    def lim(self, k):
        """the stop threshold in force this episode (Pi value at c_ep = 1)."""
        return lerp(CUR['relaxed'][k], C.PI[k], self.c_ep) if k in CUR['relaxed'] else C.PI[k]

    def _episode_pattern(self):
        T, R0 = self.target_pattern, C.PATTERNS['R0']
        if self.c_ep >= 1.0 - 1e-9 or T['name'] == 'V13':
            return dict(T)
        P = C.pattern(f"{T['name']}@c{self.c_ep:.2f}", lerp(R0['period'], T['period'], self.c_ep), lerp(R0['swing_frac'], T['swing_frac'], self.c_ep))
        return P

    def set_eval_cmd(self, v):
        self.cmd_fixed22 = float(v)
        return True

    def _apply_level(self, L):
        P, p, e = self.pattern, self.env.reference.p, self.env
        p.period, p.swing_frac, p.lift_m, p.crouch_m, p.speed_gain = P['period'], P['swing_frac'], P['lift_m'], P['crouch_m'], P['speed_gain']
        e.cfg.command.gait_period = e.cfg.command.gait_period_fast = P['period']    # the phase clock (env.gait_period) - as gait_lab.py retimes
        e.ref_amp = P['ref_amp']
        if abs(getattr(self.r9, 'period', P['period']) - P['period']) > 1e-12:     # V10-V13 scorer windows / expected swings at this cadence
            from reward13 import R13
            self.r9 = R13(self.c10, e.dt, P['period'])
        self.L_params = dict(level_params(0.95), v_cmd=self.cur_cmd)

    def set_cmd(self, v):
        return super().set_cmd(self.cur_cmd)

    def _relax(self):
        e = self.env
        e.g['stop_tilt_deg'], e.g['stop_gyro'], e.g['stop_heading_deg'] = self.lim('tilt_deg'), self.lim('gyro'), self.lim('heading_deg')
        if hasattr(e, 'speed_cap'):
            e.speed_cap = 0.15                              # no simulated speed cap: the command is the condition

    def reset(self, *a, **k):
        if self.cmd_fixed22 is not None:
            self.cur_cmd = float(self.cmd_fixed22)
        else:
            vs, ps = zip(*self.train_cmds)
            self.cur_cmd = float(self._crng.choice(vs, p=ps))
        if self.cur is None:
            self.c_ep = 1.0
        else:
            self.c_ep = self.cur if self._crng.uniform() >= CUR['p_replay'] else float(self._crng.uniform(0.0, self.cur))
        self.pattern = self._episode_pattern()
        out = super().reset(*a, **k)
        e = self.env
        if self.h:
            self.h['h_target_m'] = RW['h_target_m']
        yaw0 = float(e.yaw())
        fb = [int(e.model.geom_bodyid[e.foot_geoms[leg][0]]) for leg in (0, 1)]
        self.m = {'xy0': e.data.qpos[0:2].copy(), 'yaw0': yaw0, 'fwd': np.array([math.cos(yaw0), math.sin(yaw0)]),
                  'lat': np.array([-math.sin(yaw0), math.cos(yaw0)]), 'fb': fb, 'toe0': self.toe_points()[:, 2].copy(),
                  'ank0': np.array([e.data.xpos[b][2] for b in fb]), 'foot_xy_prev': [e.data.xpos[b][:2].copy() for b in fb],
                  't': 0.0, 'prog_prev': 0.0, 'lag': np.zeros(8), 'prev_tgt': None, 'stop': None, 'stop_t': None, 'stop_src': None,
                  'swing': [False, False], 'cur_apex': [0.0, 0.0], 'apex': [[], []], 'ank_sum': [0.0, 0.0], 'ank_n': [0, 0],
                  'steps': [[], []], 'td_pending': [], 'td_quality': [], 'pitch_lp': 0.0, 'roll_lp': 0.0,
                  'first3': {'pitch_max': -99.0, 'roll_abs_max': 0.0, 'rate_fwd_max': -999.0, 'tilt_max': 0.0, 'dist_m': None, 'lat_abs_max_m': 0.0, 'head_abs_max_deg': 0.0},
                  'sust': {'tilt_max': 0.0, 'lat_abs_max_m': 0.0, 'head_abs_max_deg': 0.0, 'pitch_max': -99.0, 'roll_abs_max': 0.0},
                  't_first_step': None, 'alt0': int(e.tracker.alt_steps), 'prog_ramp': None, 'ramp_end': self.cur_cmd / 0.01,
                  'jumps': 0, 'jump_max_rad': 0.0, 'jump_first_t': None, 'impacts_over_3bw': 0, 'impact_max_bw': 0.0, 'impact_first_t': None,
                  'clip_limit_ticks': 0, 'ankle_clamp_ticks': [0, 0], 'n': 0}
        return out

    # ------------------------------------------------------------------ step
    def step(self, action):
        obs, r, term, trunc, info = super().step(action)
        e, M = self.env, self.m
        M['n'] += 1
        t = M['n'] * 0.02
        M['t'] = t
        last = t >= C.SECONDS - 1e-6
        d = e.data.qpos[0:2] - M['xy0']
        prog, lat = float(d @ M['fwd']), float(d @ M['lat'])
        head = math.degrees((float(e.yaw()) - M['yaw0'] + math.pi) % (2 * math.pi) - math.pi)
        g = e.gravity_robot()
        pitch = math.degrees(math.atan2(g[0], -g[2]))
        roll = math.degrees(math.atan2(-g[1], -g[2]))
        tilt = math.degrees(math.acos(float(np.clip(-g[2] / max(np.linalg.norm(g), 1e-9), -1, 1))))
        rate = math.degrees(float(e.gyro_robot()[1]))
        seg = M['first3'] if t <= 3.0 + 1e-9 else M['sust']
        seg['tilt_max'] = max(seg['tilt_max'], tilt)
        seg['pitch_max'] = max(seg['pitch_max'], pitch)
        seg['roll_abs_max'] = max(seg['roll_abs_max'], abs(roll))
        seg['lat_abs_max_m'] = max(seg['lat_abs_max_m'], abs(lat))
        seg['head_abs_max_deg'] = max(seg['head_abs_max_deg'], abs(head))
        if t <= 3.0 + 1e-9:
            M['first3']['rate_fwd_max'] = max(M['first3']['rate_fwd_max'], rate)
            if abs(t - 3.0) < 1e-6:
                M['first3']['dist_m'] = prog
        if M['prog_ramp'] is None and t >= M['ramp_end'] - 1e-9:
            M['prog_ramp'] = (prog, t)
        if M['t_first_step'] is None and int(e.tracker.alt_steps) > M['alt0']:
            M['t_first_step'] = t
        # impacts (simulator foot force, filtered), logged separately
        ib = float(e.v2.impact_bw)
        M['impact_max_bw'] = max(M['impact_max_bw'], ib)
        if ib > 3.0:
            M['impacts_over_3bw'] += 1
            M['impact_first_t'] = M['impact_first_t'] or t
        # Pi checks not built into the env: joint lag and per-tick target step (all 8 joints); clipping
        stop_now = None
        tgt = np.asarray(e.episode.target_buf[-1], float) if e.episode.target_buf else None
        if tgt is not None and not last:
            qm = e.data.qpos[e.qpos_idx] - e.servo.joint_offset
            M['lag'] = np.where(np.abs(tgt - qm) > math.radians(self.lim('lag_deg')), M['lag'] + 0.02, 0.0)
            if M['prev_tgt'] is not None:
                st = float(np.abs(tgt - M['prev_tgt']).max())
                M['jump_max_rad'] = max(M['jump_max_rad'], st)
                M['step_deg_now'] = math.degrees(st)
                if st > C.PI['jump_rad']:                                     # counted at the Pi value; a STOP at this episode's level
                    M['jumps_pi'] = M.get('jumps_pi', 0) + 1
                if st > self.lim('jump_rad'):
                    M['jumps'] += 1
                    M['jump_first_t'] = M['jump_first_t'] or t
                    stop_now = stop_now or 'target jump > 0.12 rad'
            if np.any(M['lag'] >= C.PI['lag_s'] - 1e-9):
                stop_now = stop_now or f"joint lag > {self.lim('lag_deg'):.0f} deg for {C.PI['lag_s']} s"
            M['prev_tgt'] = tgt.copy()
            raw = np.asarray(e.v2.q_ref, float) + float(e.cfg2.residual.residual_scale) * np.asarray(e.v2.res_f, float)
            M['clip_limit_ticks'] += int(np.any(np.abs(np.clip(raw, e.joint_lo, e.joint_hi) - tgt) > 1e-9) or np.any(raw < e.joint_lo - 1e-9) or np.any(raw > e.joint_hi + 1e-9))
            if self.ankle_iv:
                for k, i in enumerate((3, 7)):
                    lo, hi = self.ankle_iv[i]
                    M['ankle_clamp_ticks'][k] += int(raw[i] < lo - 1e-9 or raw[i] > hi + 1e-9)
            if getattr(self, '_ankle_clamp', None) is not None:
                self._ankle_clamp.record(e)
        # feet: scheduled swings, apex, ankle lift, touchdowns, slip, step quality
        ph = float(e.phase()) % 1.0
        toe = self.toe_points()[:, 2]
        loads = e.foot_forces() / max(float(e.weight), 1e-6)
        extra = 0.0
        for leg in (0, 1):
            fb = M['fb'][leg]
            sw = e.reference.swing_u(ph, leg) is not None
            fxy = e.data.xpos[fb][:2].copy()
            if sw:
                M['cur_apex'][leg] = max(M['cur_apex'][leg], float(toe[leg] - M['toe0'][leg]))
                M['ank_sum'][leg] += float(e.data.xpos[fb][2] - M['ank0'][leg])
                M['ank_n'][leg] += 1
            elif loads[leg] > 0.3:
                v = float(np.linalg.norm(fxy - M['foot_xy_prev'][leg])) / 0.02
                extra -= self.rw['w_slip'] * c2(v, self.rw['slip_free'], self.rw['slip_full'])
            if M['swing'][leg] and not sw:                                  # scheduled touchdown
                f = [e.data.xpos[b][:2] for b in M['fb']]
                L = float((f[leg] - f[1 - leg]) @ M['fwd'])
                M['apex'][leg].append(M['cur_apex'][leg])
                M['steps'][leg].append(L)
                if self.mode == 'train' and M['cur_apex'][leg] < self.low_floor_m:      # below the retention floor: a small, bounded cost
                    extra -= self.rw['w_low'] * (self.low_floor_m - max(M['cur_apex'][leg], 0.0)) / self.low_floor_m
                M['td_pending'].append({'leg': leg, 't': t, 'clear': M['cur_apex'][leg] >= self.rw['td_clear_m'], 'ahead': L >= self.rw['td_ahead_m']})
                M['cur_apex'][leg] = 0.0
            M['swing'][leg] = sw
            M['foot_xy_prev'][leg] = fxy
        keep = []
        for pd in M['td_pending']:                                           # weight acceptance within 0.2 s of touchdown
            if loads[pd['leg']] >= self.rw['td_load_frac'] or t - pd['t'] >= 0.2 - 1e-9:
                q = (float(pd['clear']) + float(pd['ahead']) + float(loads[pd['leg']] >= self.rw['td_load_frac'])) / 3.0
                M['td_quality'].append(q)
                extra += self.rw['w_td'] * q
            else:
                keep.append(pd)
        M['td_pending'] = keep
        if self.mode == 'train':
            ds = prog - M['prog_prev']
            vdt = max(self.cur_cmd * 0.02, 1e-4)
            extra += self.rw['w_prog'] * float(np.clip(ds / vdt, -1.0, 1.5))
            extra -= self.rw['w_lat'] * c2(abs(lat), self.rw['lat_free'], self.rw['lat_full'])
            extra -= self.rw['w_head'] * c2(abs(head), self.rw['head_free'], self.rw['head_full'])
            extra -= self.rw['w_imp'] * c2(ib, self.rw['imp_free'], self.rw['imp_full'])
            extra -= self.rw['w_jump'] * c2(M.pop('step_deg_now', 0.0), self.rw['jump_free_deg'], self.rw['jump_full_deg'])
            M['pitch_lp'] = 0.9 * M['pitch_lp'] + 0.1 * abs(pitch)
            M['roll_lp'] = 0.9 * M['roll_lp'] + 0.1 * abs(roll)
            extra -= self.rw['w_tilt'] * (c2(M['pitch_lp'], self.rw['tilt_free'], self.rw['tilt_full']) + c2(M['roll_lp'], self.rw['tilt_free'], self.rw['tilt_full']))
            r = float(r) + extra
        M['prog_prev'] = prog
        if term and M['stop'] is None and not last:
            v9 = (info or {}).get('v9') or {}
            M['stop'] = v9.get('stop') or 'fell'
            M['stop_src'] = 'pi' if M['stop'] in ('tilt', 'gyro', 'heading') else 'sim'
            M['stop_t'] = t
        if stop_now and M['stop'] is None and not term:
            M['stop'], M['stop_t'], M['stop_src'] = stop_now, t, 'pi'
            term = True
            if self.mode == 'train':
                r = float(r) + self._base_stop_charge(stop_now)
        if term and not last and self.mode == 'train':
            r = float(r) - self.shaping_max * max(0, int(round(C.SECONDS / 0.02)) - M['n'])
        M['last_r'] = float(r)
        if term or trunc:
            info = dict(info)
            info['v22'] = self.summary(prog, lat, head)
        return obs, r, term, trunc, info

    def _base_stop_charge(self, why):
        """exactly what the inherited stack charges for its own walking stops (V9Env.step + V11Env.step): stop_penalty, finish(), stop_charge()."""
        m = self._m
        m['stop'], m['stop_t'] = why, float(self.env.episode.t)
        ch = float(self.c9['terminal']['stop_penalty'])
        self._a['stop_pen'] += ch
        self.r9.finish()
        sc = float(self.r9.stop_charge())
        self._a['stop_pen'] += sc
        return ch + sc

    # ------------------------------------------------------------------ episode summary
    def summary(self, prog, lat, head):
        M = self.m
        T = M['t']
        med = lambda a: float(np.median(a)) if a else None          # noqa: E731
        spd = None
        if M['prog_ramp'] is not None and T > M['prog_ramp'][1] + 2.0:
            spd = (prog - M['prog_ramp'][0]) / (T - M['prog_ramp'][1])
        out = {'c': self.c_ep, 'pattern': self.pattern['name'], 'cmd_mps': self.cur_cmd, 'seconds': T, 'completed': M['stop'] is None, 'stop': M['stop'], 'stop_t': M['stop_t'],
               'stop_src': M['stop_src'], 'stop_phase': None if M['stop_t'] is None else ('launch 0-3 s' if M['stop_t'] <= 3.0 else 'sustained > 3 s'),
               'dist_m': prog, 'lat_end_m': lat, 'head_end_deg': head, 'speed_after_ramp_mps': spd,
               'lat_cm_per_m': (100 * abs(lat) / prog) if prog >= 0.2 else None,
               'first3': M['first3'], 'sustained': M['sust'], 't_first_step': M['t_first_step'],
               'toe_apex_mm': {LEG_NAME[l]: (1000 * med(M['apex'][l]) if M['apex'][l] else None) for l in (0, 1)},
               'ankle_lift_mm': {LEG_NAME[l]: (1000 * M['ank_sum'][l] / M['ank_n'][l] if M['ank_n'][l] else None) for l in (0, 1)},
               'step_mm': {LEG_NAME[l]: (1000 * med(M['steps'][l]) if M['steps'][l] else None) for l in (0, 1)},
               'n_steps': len(M['steps'][0]) + len(M['steps'][1]), 'td_quality_mean': med(M['td_quality']) if M['td_quality'] else None,
               'jumps_over_0p12': M['jumps'], 'jump_max_deg': math.degrees(M['jump_max_rad']), 'jump_first_t': M['jump_first_t'],
               'impacts_over_3bw_ticks': M['impacts_over_3bw'], 'impact_max_bw': M['impact_max_bw'], 'impact_first_t': M['impact_first_t'],
               'limit_clip_ticks': M['clip_limit_ticks'], 'ankle_window_clamp_ticks': {LEG_NAME[k]: M['ankle_clamp_ticks'][k] for k in (0, 1)}}
        if getattr(self, '_ankle_clamp', None) is not None:
            s = self._ankle_clamp.summary()
            out['ankle'] = {('phys_left' if k == 'left' else 'phys_right'): v for k, v in s.items()}
        return out


def make_env(cfg_d, rank, seed, pattern):
    def _init():
        import copy
        from stable_baselines3.common.monitor import Monitor
        inner = V22Env(copy.deepcopy(cfg_d), pattern=pattern, mode='train')
        inner.rank = rank
        env = Monitor(inner)
        env.reset(seed=seed + rank)
        return env
    return _init
