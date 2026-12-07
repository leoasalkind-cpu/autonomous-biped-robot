"""Goal SU: stable first steps, fine-tuned from Goal V2. SIMULATION ONLY.

Base = Goal V3.1's environment at introduction level 0 = Goal V2's task and reward exactly (as Goal V4), Goal V2's
reference UNCHANGED (stride 1.0, original cadence, its own 1 s amplitude ramp - the same ramp the robot's controller
plays, so no untrained startup trajectory is introduced). Same observation / action interface, hardware model (single-bus
delays, ~17 Hz feedback, servo strength / speed, CoM / joint-zero / friction randomization, fitted backward-fall case),
stop rules, joint limits and -19.8 deg ankle floor.

Startup stages (time since the episode start, i.e. since PPO took over from the calibrated crouch):
  1 stance       t < stance_s (0.25 s; reference amplitude < 25 %): steady torso, both feet loaded, little sway
  2 first step   until `first_steps` (2) alternating touchdowns after stage 1, at most first_step_max_s (1.6 s):
                 weight transfer onto the stance foot, swing foot forward, stance foot planted, stable touchdown
  3 transition   fade_s (1.0 s): every startup term fades linearly to 0 -> afterwards Goal V2's reward ONLY
The startup weight w(t) is 1 in stages 1-2, linear 1 -> 0 in stage 3, 0 after.

Terms (true simulated state), all bounded P = cap * tanh(raw / cap), x lam (introduction level) x w(t):
  penalties (sum clipped to pen_budget 0.2 -> reward scale >= exp(-0.2) = 0.82; dead zones keep the sway the gait
  needs, tighter in stage 1):
    su_roll, su_roll_rate, su_lat_v (CoM lateral speed), su_lat_com (CoM lateral excursion from the start pose),
    su_pitch (pitch change from the start crouch), su_pitch_rate, su_hip_roll_rate (abrupt hip roll),
    su_swing_lat (swing-foot lateral excursion), su_slip (stance-foot slip), su_jerk (residual action change, stages 2-3),
    su_no_step (0.15 while no foot has really lifted after no_step_s 1.2 s: stops "stand still to avoid the startup terms")
  positives (sum clipped to pos_budget 0.5; first steps only):
    su_transfer (CoM shifted over the stance foot while the other foot is in the air, stage 2),
    su_touchdown (first `touchdowns_paid` touchdowns landing AHEAD of the stance foot, paid once the foot carries load),
    su_stable_td (the same touchdowns: no roll / roll-rate / slip excess during the next td_window_s 0.2 s),
    su_swing_fwd (swing foot moving forward relative to the stance foot)
Curriculum: `rehearsal` (20 %) of episodes = Goal V2 exactly (no new term); `short_frac` (40 %) are startup episodes
truncated at short_s (4 s; truncation is bootstrapped by PPO) and excluded from Goal V2's distance curriculum; the rest
are full Goal V2 episodes with the startup terms at their start.
"""
import math

import numpy as np

from blue_bot_rl.v2.env_goal31 import BlueBotGoal31Env, bounded, make_goal31

SU = dict(level=0.0, rehearsal=0.2, short_frac=0.4, short_s=4.0, pen_budget=0.2, pos_budget=0.5,
          stance_s=0.25, first_steps=2, first_step_max_s=1.6, fade_s=1.0, no_step_s=1.2,
          # (dead stage 1, dead stage 2/3, scale, cap)
          roll=(1.5, 3.0, 2.0, 0.04), roll_rate=(25.0, 45.0, 40.0, 0.04), lat_v=(50.0, 130.0, 100.0, 0.04),
          lat_com=(10.0, 18.0, 10.0, 0.03), pitch=(1.5, 2.5, 3.0, 0.03), pitch_rate=(25.0, 45.0, 40.0, 0.02),
          hip_roll_rate=(40.0, 70.0, 60.0, 0.03), swing_lat=(8.0, 8.0, 8.0, 0.03), slip=(15.0, 20.0, 30.0, 0.02),
          jerk=(0.0, 0.25, 0.25, 0.02), no_step_cap=0.15,
          transfer_w=0.08, transfer_frac=0.5, touchdown_w=1.5, touchdown_target_mm=20.0, touchdown_load_bw=0.3,
          touchdown_confirm_s=0.08, touchdowns_paid=4, stable_w=1.5, td_window_s=0.2, td_roll_deg=3.5,
          td_roll_rate_dps=60.0, td_slip_mm_s=30.0, swing_fwd_w=0.1, swing_fwd_scale_mm_s=150.0)
PEN = ('su_roll', 'su_roll_rate', 'su_lat_v', 'su_lat_com', 'su_pitch', 'su_pitch_rate', 'su_hip_roll_rate',
       'su_swing_lat', 'su_slip', 'su_jerk', 'su_no_step')
POS = ('su_transfer', 'su_touchdown', 'su_stable_td', 'su_swing_fwd')


def make_startup(cfg2, overrides=None):
    """Goal V3.1 at level 0 (= Goal V2 task / reward) + the startup settings; the reference stays Goal V2's."""
    make_goal31(cfg2, overrides={'level': 0.0})
    su = {**SU, **(overrides or {})}
    for k, v in su.items():                       # JSON round trip keeps tuples as lists
        if isinstance(v, tuple):
            su[k] = list(v)
    cfg2.robust['startup'] = su
    cfg2.reference.speed_gain = 1.0               # Goal V2 stride and cadence
    return cfg2


class BlueBotStartupEnv(BlueBotGoal31Env):
    def __init__(self, config=None):
        super().__init__(config)
        self.su = {**SU, **self.rb.get('startup', {})}
        self.lam_su = float(self.su['level'])
        self.rehearsing, self.short = False, False
        m = self.model
        self._sole = [next(g for g in gs if 'sole' in m.geom(g).name) for gs in self.foot_geoms]
        names = [m.joint(int(j)).name for j in self.joint_ids]
        self._hip_roll = [i for i, n in enumerate(names) if 'hip_roll' in n]
        self._max_steps_full = self._max_steps
        self.set_v31_level(0.0)
        self.s = {}

    def set_v31_level(self, lam):                # Goal V3.1's stop / velocity features stay OFF
        return super().set_v31_level(0.0)

    def set_su_level(self, lam):
        self.lam_su = float(np.clip(lam, 0.0, 1.0))
        return self.lam_su

    # ------------------------------------------------------------------ episode
    def _start_episode(self, options):
        train = self.eval_case is None and not getattr(self, 'force_terms', False)
        r = self.np_random.uniform() if train else 1.0        # evaluation: no extra draw (identical physics to Goal V2)
        self.rehearsing = train and r < self.su['rehearsal']
        self.short = train and not self.rehearsing and r < self.su['rehearsal'] + self.su['short_frac']
        self._max_steps = int(round(self.su['short_s'] / self.dt)) if self.short else self._max_steps_full
        out = super()._start_episode(options)
        self.s = {'prev_com': None, 'com0': None, 'pitch0': None, 'prev_a': None, 'swing_lat0': [None, None],
                  'alt_after_stance': 0, 'stage2_end': None, 'lifted': False, 'td_paid': 0, 'pending': [], 'td_watch': [],
                  'prev_rel': None, 'sum': {k: 0.0 for k in PEN + POS}, 'n': 0, 'raw': {}, 'st': None,
                  'start_metrics': {}}
        return out

    def stage_weight(self):
        """(stage, w): 1 stance, 2 first step, 3 transition (fading), 0 after the startup."""
        su, s, t = self.su, self.s, self.episode.t
        if t < su['stance_s']:
            return 1, 1.0
        if s['stage2_end'] is None:
            if s['alt_after_stance'] >= su['first_steps'] or t >= su['first_step_max_s']:
                s['stage2_end'] = t
            else:
                return 2, 1.0
        f = (t - s['stage2_end']) / su['fade_s']
        return (3, 1.0 - f) if f < 1.0 else (0, 0.0)

    def _state(self):
        d, s = self.data, self.s
        g = self.gravity_robot()
        h = self.yaw()
        fwd, lat = np.array([math.cos(h), math.sin(h)]), np.array([-math.sin(h), math.cos(h)])
        com = d.subtree_com[self.root].copy()
        gyro = self.gyro_robot()
        vcom = np.zeros(3) if s['prev_com'] is None else (com - s['prev_com']) / self.dt
        s['prev_com'] = com
        feet = np.array([d.geom_xpos[i][:2] for i in self._sole])
        pitch = math.degrees(math.atan2(g[0], -g[2]))
        if s['com0'] is None:
            s['com0'], s['pitch0'] = com.copy(), pitch
        qd = d.qvel[self.dof_idx]
        return {'pitch': pitch, 'roll': math.degrees(math.atan2(g[1], -g[2])), 'roll_rate': math.degrees(gyro[0]),
                'pitch_rate': math.degrees(gyro[1]), 'v_lat': 1000 * float(vcom[:2] @ lat),
                'lat_com': 1000 * float((com - s['com0'])[:2] @ lat), 'com_lat': float(com[:2] @ lat),
                'feet_fwd': feet @ fwd, 'feet_lat': feet @ lat,
                'hip_roll_rate': math.degrees(float(np.abs(qd[self._hip_roll]).max())) if self._hip_roll else 0.0}

    def _active(self):
        return not self.rehearsing and self.lam_su > 0.0

    # ------------------------------------------------------------------ positive terms (task side)
    def extra_task_terms(self, s_, w_):
        out = super().extra_task_terms(s_, w_)
        su, s, tr = self.su, self.s, self.tracker
        st = self._state()
        s['st'] = st
        t = self.episode.t
        if t >= su['stance_s']:
            for leg in (0, 1):
                if tr.new_step[leg] and tr.new_alt_step:
                    s['alt_after_stance'] += 1
                    if s['td_paid'] < su['touchdowns_paid']:
                        s['td_paid'] += 1
                        s['pending'].append((t, leg, 1000 * float(st['feet_fwd'][leg] - st['feet_fwd'][1 - leg])))
                        s['td_watch'].append({'t0': t, 'leg': leg, 'ok': True})
        stage, wt = self.stage_weight()
        loaded = tr.loads > tr.load
        if tr.steps > 0 or bool((tr.airborne & (tr.air_peak >= tr.min_clear)).any()):
            s['lifted'] = True                              # a REAL lift: foot in the air with >= 5 mm clearance
        td = 0.0
        keep = []
        for (t0, leg, ahead) in s['pending']:               # landing ahead of the stance foot, paid once loaded
            if tr.loads[leg] > su['touchdown_load_bw'] * self.weight:
                td += su['touchdown_w'] * float(np.clip(ahead / su['touchdown_target_mm'], 0.0, 1.2))
            elif t - t0 < su['touchdown_confirm_s']:
                keep.append((t0, leg, ahead))
        s['pending'] = keep
        stable = 0.0
        keepw = []
        for wv in s['td_watch']:                            # stable first touchdown: no excess during the next 0.2 s
            slip = 1000 * float(tr.slip_speed[wv['leg']]) if loaded[wv['leg']] else 0.0
            if abs(st['roll']) > su['td_roll_deg'] or abs(st['roll_rate']) > su['td_roll_rate_dps'] or slip > su['td_slip_mm_s']:
                wv['ok'] = False
            if t - wv['t0'] >= su['td_window_s']:
                if wv['ok'] and tr.loads[wv['leg']] > su['touchdown_load_bw'] * self.weight:
                    stable += su['stable_w']
            else:
                keepw.append(wv)
        s['td_watch'] = keepw
        transfer, sf = 0.0, 0.0
        if loaded.sum() == 1:
            stn = int(np.flatnonzero(loaded)[0])
            sw = 1 - stn
            if tr.loads[sw] < tr.unload:
                if stage == 2:                              # CoM over the stance foot while the other one swings
                    mid = 0.5 * float(st['feet_lat'][0] + st['feet_lat'][1])
                    half = 0.5 * abs(float(st['feet_lat'][stn] - st['feet_lat'][sw]))
                    frac = (st['com_lat'] - mid) / max(half, 1e-3) * np.sign(st['feet_lat'][stn] - mid)
                    transfer = su['transfer_w'] * float(np.clip(frac / su['transfer_frac'], 0.0, 1.0))
                rel = float(st['feet_fwd'][sw] - st['feet_fwd'][stn])
                if s['prev_rel'] is not None and s['prev_rel'][0] == sw:
                    sf = su['swing_fwd_w'] * float(np.clip(1000 * (rel - s['prev_rel'][1]) / self.dt / su['swing_fwd_scale_mm_s'], -1, 1))
                s['prev_rel'] = (sw, rel)
            else:
                s['prev_rel'] = None
        else:
            s['prev_rel'] = None
        first = s['td_paid'] <= su['touchdowns_paid'] and stage in (2, 3)
        pos = {'su_transfer': transfer, 'su_touchdown': td, 'su_stable_td': stable, 'su_swing_fwd': sf if first else 0.0}
        tot = sum(max(x, 0.0) for x in pos.values())
        scale = min(1.0, su['pos_budget'] / tot) if tot > su['pos_budget'] else 1.0
        k = (self.lam_su * wt) if self._active() else 0.0
        for name, x in pos.items():
            out[name] = k * scale * x
            s['sum'][name] += out[name]
        return out

    # ------------------------------------------------------------------ penalties
    def extra_penalty_terms(self, s_, w_):
        out = super().extra_penalty_terms(s_, w_)
        su, s, tr = self.su, self.s, self.tracker
        st = s['st'] or self._state()
        stage, wt = self.stage_weight()
        j = 0 if stage == 1 else 1

        def sq(name, x):
            dead, scale = su[name][j], su[name][2]
            return (max(abs(x) - dead, 0.0) / scale) ** 2
        loaded = tr.loads > tr.load
        slip = max([1000 * float(tr.slip_speed[i]) for i in (0, 1) if loaded[i]] or [0.0])
        swing_lat = 0.0
        for leg in (0, 1):
            if tr.loads[leg] < tr.unload:
                if s['swing_lat0'][leg] is None:
                    s['swing_lat0'][leg] = float(st['feet_lat'][leg])
                swing_lat = max(swing_lat, 1000 * abs(float(st['feet_lat'][leg]) - s['swing_lat0'][leg]))
            elif tr.loads[leg] > tr.load:
                s['swing_lat0'][leg] = None
        a = self.s.get('a')
        jerk = 0.0 if a is None or s['prev_a'] is None or stage == 1 else float(np.sqrt(np.mean((a - s['prev_a']) ** 2)))
        raw = {'su_roll': sq('roll', st['roll']), 'su_roll_rate': sq('roll_rate', st['roll_rate']),
               'su_lat_v': sq('lat_v', st['v_lat']), 'su_lat_com': sq('lat_com', st['lat_com']),
               'su_pitch': sq('pitch', st['pitch'] - s['pitch0']), 'su_pitch_rate': sq('pitch_rate', st['pitch_rate']),
               'su_hip_roll_rate': sq('hip_roll_rate', st['hip_roll_rate']), 'su_swing_lat': sq('swing_lat', swing_lat),
               'su_slip': sq('slip', slip), 'su_jerk': sq('jerk', jerk)}
        b = {k: bounded(raw[k], su[k[3:]][3]) for k in raw}
        no_step = self.episode.t >= su['no_step_s'] and not s['lifted'] and stage in (2, 3)
        b['su_no_step'] = su['no_step_cap'] if no_step else 0.0
        tot = sum(b.values())
        scale = min(1.0, su['pen_budget'] / tot) if tot > 0 else 1.0
        k = (self.lam_su * wt) if self._active() else 0.0
        for name in PEN:
            out[name] = k * scale * b[name]
            s['sum'][name] += out[name]
        s['raw'] = {**raw, 'stage': stage, 'w': wt, 'slip_mm_s': slip, 'swing_lat_mm': swing_lat}
        s['n'] += 1
        return out

    def step(self, action):
        self.s['a'] = np.asarray(action, float).copy()
        obs, r, term, trunc, info = super().step(action)
        self.s['prev_a'] = self.s['a']
        st, raw = self.s.get('st'), self.s.get('raw', {})
        if st:
            info.update({'su/stage': raw.get('stage', 0), 'su/w': raw.get('w', 0.0), 'su/level': self.lam_su,
                         'su/roll_deg': st['roll'], 'su/pitch_deg': st['pitch'], 'su/lat_v_mm_s': st['v_lat'],
                         'su/rehearsal': float(self.rehearsing), 'su/short': float(self.short)})
        if (term or trunc) and 'episode_metrics' in info:
            n = max(self.s['n'], 1)
            info['episode_metrics'].update({f'{k}_mean': v / n for k, v in self.s['sum'].items()})
            info['episode_metrics'].update({'su_rehearsal': float(self.rehearsing), 'su_short': float(self.short)})
        return obs, r, term, trunc, info

    def _curriculum_v2(self, m):
        if self.short:                                    # truncated startup episodes never count for the distance mix
            return
        return super()._curriculum_v2(m)

    def curriculum_state(self):
        st = super().curriculum_state()
        st['su_level'] = float(self.lam_su)
        return st

    def set_curriculum_state(self, state):
        super().set_curriculum_state(state)
        if 'su_level' in state:
            self.lam_su = float(state['su_level'])
        self.set_v31_level(0.0)
