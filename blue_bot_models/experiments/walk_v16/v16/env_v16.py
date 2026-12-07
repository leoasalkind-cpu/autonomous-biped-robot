"""V16 environment (SIMULATION ONLY) = V14Env (V13 walker stack, swing lift 0, V14 balance scorer + pitch kicks) with the V16 ANKLE-LIFT tracker and terms.

ANKLE LIFT (config16 lift.metric): the ankle joint centre (MuJoCo joint anchor of left_ankle / right_ankle) is tracked every 20 ms tick. A swing is the contact
tracker's airborne interval (lift-off < 0.02 BW, touchdown > 0.10 BW). Liftoff reference = the ankle's height above the local floor at the last loaded tick;
lift(t) = (ankle z - floor z under the ankle) - reference. Swing mean = mean of lift(t) over its airborne ticks; peak = max. Toe clearance (secondary) = lowest
toe-geometry point above the local floor, peak per swing. Each swing is classified (completed / why not) and RESOLVED once the walk continues (the other
foot's next swing lands) or the walk ends. The terms (config16 lift.reward) are charged / paid only when the env has a scorer lane (training); evaluation
measures everything and pays nothing. Policy inputs are unchanged (the parent's own observation and scaling)."""
import math

import numpy as np

import common16 as C16
from env_v14 import V14Env


class V16Env(V14Env):
    def __init__(self, cfg_d, overrides=None):
        super().__init__(cfg_d, overrides)
        self.v16 = self.c10['v16']
        self.Lc = self.v16['lift']
        self.Rw = self.Lc['reward']
        self.lane16 = self.v16.get('lane')
        self.H16 = self.v16.get('target_m')
        if self.v16.get('clear_H_m'):
            self.set_clear_target(self.v16['clear_H_m'])               # the clearance parent's own 30 mm toe credit (its V14 training target)
        import mujoco
        m = self.env.model
        # foot index f = the contact tracker's leg f (foot 0 = PHYSICAL left = the MJCF body the env lists first); its ankle = the ankle hinge on that foot body
        ank = [mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, n) for n in ('left_ankle', 'right_ankle')]
        self._aj = [next(j for j in ank if int(m.jnt_bodyid[j]) == int(self.env.foot_bodies[f])) for f in (0, 1)]
        self._planes = [int(g) for g in range(m.ngeom) if m.geom_bodyid[g] == 0 and m.geom_type[g] == mujoco.mjtGeom.mjGEOM_PLANE]
        assert self._planes, 'no floor plane'
        self.capture16 = False
        self.s16 = None

    # ------------------------------------------------------------------ geometry
    def floor_z(self, xy):
        """height of the world floor geometry under a horizontal point (max over the world's floor planes)."""
        d = self.env.data
        best = -1e9
        for g in self._planes:
            p = d.geom_xpos[g]
            n = d.geom_xmat[g].reshape(3, 3)[:, 2]
            if abs(n[2]) < 1e-6:
                continue
            best = max(best, float(p[2] - (n[0] * (xy[0] - p[0]) + n[1] * (xy[1] - p[1])) / n[2]))
        return best

    def ankles(self):
        return np.array([self.env.data.xanchor[j] for j in self._aj], float)

    def set_capture16(self, on):
        self.capture16 = bool(on)
        return True

    # ------------------------------------------------------------------ episode state
    def _init16(self):
        e = self.env
        A = self.ankles()
        yaw = float(e.yaw())
        self.s16 = {'ax': np.array([math.cos(yaw), math.sin(yaw)]), 'prev_air': np.array(e.tracker.airborne, bool).copy(),
                    'prev_h': [float(A[f][2] - self.floor_z(A[f][:2])) for f in (0, 1)], 'prev_xy': [A[f][:2].copy() for f in (0, 1)],
                    'open': [None, None], 'closed': [], 'await_load': [], 'await_cont': [], 'last_closed_foot': None, 'resolved': [], 'flickers': 0,
                    'hist': [[], []], 'last_done': None, 'pairs': [], 'pay': {'target': 0.0, 'weak': 0.0, 'pair': 0.0, 'recover': 0.0},
                    'pen': {'incomplete': 0.0, 'scrape': 0.0, 'impact': 0.0, 'dur': 0.0, 'slip': 0.0, 'still': 0.0}, 'kick_i': 0, 'rec_wait': [], 'recovered': 0,
                    'kicks_fwd': 0, 'xh': [], 'trace': [] if self.capture16 else None, 'ended': False}

    def reset(self, *a, **k):
        out = super().reset(*a, **k)
        self._init16()
        return out

    def _kT(self):
        return float(self.r9.kT)

    # ------------------------------------------------------------------ resolution (the walk continued or ended)
    def _resolve(self, rec, cont):
        S, W = self.s16, self.Rw
        rec['continued'] = bool(cont)
        why = []
        if not rec.get('landed'):
            why.append('no landing')
        else:
            if not rec.get('weight'):
                why.append('no weight acceptance')
            if not rec.get('forward'):
                why.append('not forward')
            if not rec.get('alternating'):
                why.append('repeated foot')
        if not cont:
            why.append('walk did not continue')
        rec['completed'] = not why
        rec['why'] = '; '.join(why)
        S['resolved'].append(rec)
        r = 0.0
        pay = self.lane16 is not None
        kT = self._kT()
        H = self.H16
        f = rec['foot']
        if rec['completed']:
            q = min(1.0, rec['mean'] / H) if H else 0.0
            hist = S['hist']
            lower = None
            if len(hist[0]) >= 2 and len(hist[1]) >= 2:
                n = W['weak_window']
                mL, mR = float(np.mean(hist[0][-n:])), float(np.mean(hist[1][-n:]))
                lower = 0 if mL < mR else 1
            hist[f].append(rec['mean'])
            if pay:
                x = W['w_target'] * kT * q
                S['pay']['target'] += x
                r += x
                if lower == f:
                    x = W['w_weak'] * kT * q
                    S['pay']['weak'] += x
                    r += x
            prev = S['last_done']
            if prev is not None and prev['foot'] != f and prev.get('pair_used') is not True:
                lo = min(prev['mean'], rec['mean'])
                S['pairs'].append({'t': rec['t_td'], 'L': prev['mean'] if prev['foot'] == 0 else rec['mean'], 'R': rec['mean'] if f == 1 else prev['mean'],
                                   'gap': abs(prev['mean'] - rec['mean']), 'lower': lo})
                prev['pair_used'] = True
                rec['pair_used'] = True
                if pay and H:
                    x = W['w_pair'] * kT * min(1.0, lo / H)
                    S['pay']['pair'] += x
                    r += x
            S['last_done'] = rec
        else:
            S['last_done'] = None
            if pay:
                x = W['w_incomplete'] * kT
                S['pen']['incomplete'] -= x
                r -= x
        return r

    def _close(self, f, t, A, loads):
        """touchdown of foot f (the tracker cleared its airborne flag on this tick)."""
        S, Lc, W = self.s16, self.Lc, self.Rw
        o = S['open'][f]
        S['open'][f] = None
        r = 0.0
        dur = t - o['t_lo']
        if dur < Lc['min_air_s'] - 1e-9 or not o['lift']:
            S['flickers'] += 1
            return 0.0
        lift = np.asarray(o['lift'], float)
        xy = A[f][:2]
        ax = S['ax']
        fwd = float((xy - o['xy0']) @ ax) >= Lc['forward_min_m'] and float((xy - A[1 - f][:2]) @ ax) > 0.0
        rec = {'foot': f, 't_lo': o['t_lo'], 't_td': t, 'dur': dur, 'mean': float(lift.mean()), 'peak': float(lift.max()), 'toe_peak': float(max(o['toe'])),
               'h0': o['h0'], 'scrape_ticks': o['scrape'], 'landed': True, 'forward': fwd, 'alternating': S['last_closed_foot'] != f, 'weight': None,
               'max_load_bw': float(loads[f]), 'impact_bw': float(loads[f]), 'step_m': float((xy - o['xy0']) @ ax), 't_acc_end': t + Lc['accept_window_s'],
               't_imp_end': t + Lc['impact_window_s']}
        if self.capture16:
            rec['samples'] = list(zip(o['ts'], o['lift']))
        S['last_closed_foot'] = f
        S['closed'].append(rec)
        S['await_load'].append(rec)
        pay = self.lane16 is not None
        kT = self._kT()
        if pay and o['scrape'] > 0:
            x = W['w_scrape'] * kT
            S['pen']['scrape'] -= x
            r -= x
        if pay:
            d0 = self.v16['swing_dur_med_s']
            x = W['w_dur'] * kT * C16.c2(dur, W['dur_free_x'] * d0, W['dur_full_x'] * d0)
            S['pen']['dur'] -= x
            r -= x
        # the previous swing of the OTHER foot waiting for continuation: this landing continues the walk
        for prev in [p for p in S['await_cont'] if p['foot'] != f]:
            S['await_cont'].remove(prev)
            r += self._resolve(prev, True)
        return r

    def _tick16(self, t):
        e = self.env
        S, Lc, W = self.s16, self.Lc, self.Rw
        r = 0.0
        pay = self.lane16 is not None
        kT = self._kT()
        A = self.ankles()
        air = np.array(e.tracker.airborne, bool)
        loads = np.asarray(e.tracker.loads, float) / e.weight
        h = [float(A[f][2] - self.floor_z(A[f][:2])) for f in (0, 1)]
        if self._toe_sel is None:
            self._select_toes()
        toe = self.toe_points()
        toe_h = [float(toe[f][2] - self.floor_z(toe[f][:2])) for f in (0, 1)]
        lifts = [None, None]
        for f in (0, 1):
            if air[f] and not S['prev_air'][f]:
                S['open'][f] = {'t_lo': t, 'h0': S['prev_h'][f], 'xy0': S['prev_xy'][f].copy(), 'lift': [], 'toe': [], 'ts': [], 'scrape': 0}
            if air[f] and S['open'][f] is not None:
                o = S['open'][f]
                lf = h[f] - o['h0']
                o['lift'].append(lf)
                o['toe'].append(toe_h[f])
                o['ts'].append(t)
                lifts[f] = lf
                if loads[f] > 1e-6 and lf > Lc['scrape_min_lift_m']:
                    o['scrape'] += 1
            if (not air[f]) and S['prev_air'][f] and S['open'][f] is not None:
                r += self._close(f, t, A, loads)
        # weight acceptance + landing impact windows
        for rec in list(S['await_load']):
            f = rec['foot']
            rec['max_load_bw'] = max(rec['max_load_bw'], float(loads[f]))
            if t <= rec['t_imp_end'] + 1e-9:
                rec['impact_bw'] = max(rec['impact_bw'], float(loads[f]))
            if t >= rec['t_acc_end'] - 1e-9:
                S['await_load'].remove(rec)
                rec['weight'] = rec['max_load_bw'] >= Lc['accept_bw']
                if pay and rec['weight']:
                    x = W['w_impact'] * kT * min(1.0, max(0.0, (rec['impact_bw'] - W['impact_free_bw']) / (W['impact_full_bw'] - W['impact_free_bw'])))
                    S['pen']['impact'] -= x
                    r -= x
                S['await_cont'].append(rec)
        # stance-foot slip while the other foot is airborne
        for f in (0, 1):
            if air[1 - f] and not air[f]:
                s = 1000.0 * float(e.tracker.slip_speed[f])
                if pay:
                    x = W['w_slip'] * C16.c2(s, W['slip_free_mmps'], W['slip_full_mmps'])
                    S['pen']['slip'] -= x
                    r -= x
        # keep moving (clearance parent)
        if pay and self.v16['objective'] == 'clearance':
            S['xh'].append(float(self.r9.x))
            Ws = int(self.r9.Ws)
            if len(S['xh']) > Ws + 1:
                S['xh'].pop(0)
            if len(S['xh']) > Ws and t > 1.0:
                v = (S['xh'][-1] - S['xh'][0]) / (Ws * e.dt)
                ep = self.c10['episode']
                ramp = min(1.0, t * ep['accel'] / ep['v'])
                exp = W['still_frac'] * self.v16['v_ss'] * ramp
                q = 1.0 if exp <= 1e-6 else min(1.0, max(0.0, v) / exp)
                x = W['w_still'] * (1.0 - q)
                S['pen']['still'] -= x
                r -= x
        # recovery after TRAINING forward kicks
        while S['kick_i'] < len(self.kicks):
            k = self.kicks[S['kick_i']]
            S['kick_i'] += 1
            if k['mag'] > 0:
                S['kicks_fwd'] += 1
                S['rec_wait'].append(k['t'] + W['recover_s'])
        if S['rec_wait']:
            g = e.gravity_robot()
            p = math.degrees(math.atan2(g[0], -g[2]))
            for tw in list(S['rec_wait']):
                if t >= tw - 1e-9:
                    S['rec_wait'].remove(tw)
                    if p <= self.v16['pitch_free_deg'] + W['recover_margin_deg']:
                        S['recovered'] += 1
                        if pay and self.eval_cfg is None:
                            x = W['w_recover'] * kT
                            S['pay']['recover'] += x
                            r += x
        S['prev_air'] = air
        S['prev_h'] = [h[f] if not air[f] else S['prev_h'][f] for f in (0, 1)]
        S['prev_xy'] = [A[f][:2].copy() if not air[f] else S['prev_xy'][f] for f in (0, 1)]
        if S['trace'] is not None:
            S['trace'].append((round(t, 3), None if lifts[0] is None else round(lifts[0], 5), None if lifts[1] is None else round(lifts[1], 5),
                               [round(float(x), 5) for x in A[0]], [round(float(x), 5) for x in A[1]]))
        return r

    def _end16(self, completed):
        """the walk ended (completed 15 s, or a stop): resolve what is still open."""
        S = self.s16
        S['ended'] = True
        r = 0.0
        for f in (0, 1):
            o = S['open'][f]
            if o is not None:
                S['open'][f] = None
                if completed:
                    S.setdefault('cut_by_end', 0)
                    S['cut_by_end'] = S.get('cut_by_end', 0) + 1           # a swing still in the air when the 15 s walk ends: not counted
                elif o['lift'] and o['ts'][-1] - o['t_lo'] >= self.Lc['min_air_s']:
                    lift = np.asarray(o['lift'], float)
                    rec = {'foot': f, 't_lo': o['t_lo'], 't_td': None, 'dur': o['ts'][-1] - o['t_lo'], 'mean': float(lift.mean()), 'peak': float(lift.max()),
                           'toe_peak': float(max(o['toe'])), 'h0': o['h0'], 'scrape_ticks': o['scrape'], 'landed': False, 'forward': False, 'alternating': False,
                           'weight': False, 'max_load_bw': 0.0, 'impact_bw': 0.0, 'step_m': 0.0}
                    S['closed'].append(rec)
                    r += self._resolve(rec, False)
        for rec in list(S['await_load']):
            S['await_load'].remove(rec)
            rec['weight'] = rec['max_load_bw'] >= self.Lc['accept_bw']
            S['await_cont'].append(rec)
        for rec in list(S['await_cont']):
            S['await_cont'].remove(rec)
            r += self._resolve(rec, completed)
        return r

    def summary16(self):
        S = self.s16
        sw = []
        for x in S['resolved']:
            y = {k: (round(v, 5) if isinstance(v, float) else v) for k, v in x.items() if k not in ('samples', 't_acc_end', 't_imp_end')}
            if 'samples' in x:
                y['samples'] = [(round(a, 3), round(b, 5)) for a, b in x['samples']]
            sw.append(y)
        return {'swings': sw, 'pairs': S['pairs'], 'flickers': S['flickers'], 'cut_by_end': S.get('cut_by_end', 0), 'pay': dict(S['pay']), 'pen': dict(S['pen']),
                'kicks_fwd': S['kicks_fwd'], 'recovered': S['recovered'], 'target_m': self.H16, 'lane': self.lane16, 'trace': S['trace']}

    # ------------------------------------------------------------------ gym API
    def step(self, action):
        walking_before = self._m.get('ret') is None and not (self.s16 or {}).get('ended')
        obs, r, term, trunc, info = super().step(action)
        if walking_before and self.s16 is not None:
            e = self.env
            t = float(e.episode.t)
            r16 = 0.0
            if self._m.get('ret') is None:
                r16 += self._tick16(t)
            if term or trunc or self._m.get('ret') is not None:
                stopped = bool(self._m.get('stop')) or (term and self._m.get('ret') is None)
                r16 += self._end16(completed=not stopped)
            r += r16
        if (term or trunc) and 'v9' in info and self.s16 is not None:
            if not self.s16['ended']:
                self._end16(completed=not bool(self._m.get('stop')))
            info['v9']['v16'] = self.summary16()
        return obs, r, term, trunc, info


def make_env(cfg_d, rank, seed):
    def _init():
        from stable_baselines3.common.monitor import Monitor
        inner = V16Env(cfg_d)
        inner.rank = rank
        env = Monitor(inner)
        env.reset(seed=seed + rank)
        return env
    return _init
