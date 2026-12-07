"""Goal V4: a more upright, less rocking walk with longer FORWARD steps, fine-tuned from Goal V2. SIMULATION ONLY.

Base = Goal V3.1's environment at introduction level 0, which is exactly Goal V2's task and reward:
  - no gait gate and no velocity sequences;
  - Goal V2 progress;
  - physics level frozen at 1.0;
  - bounded ankle-floor barrier.
Goal V2's reference at its ORIGINAL cadence with the preferred stride multiplier 1.15. Same observation / action
interface, same hardware model (single-bus delays, ~17 Hz feedback, servo strength / speed, CoM / joint-zero / friction
randomization, fitted backward-fall case), same stop rules and -19.8 deg ankle floor.

Diagnosis (scripts/v4_diagnose.py, results/v4/diagnosis.md) -> terms. All body terms use the TRUE simulated state.
Robot frame x forward / y left; pitch < 0 = backward:
  * the "backward lean" is mostly the CoM sitting 19-22 mm BEHIND the sole centres (reference crouch + feet placed
    10 mm forward), not torso pitch (+2.5 deg nominal, -0.2 deg randomized, -2.4 deg mean / -3.8 peak only in the
    fitted backward-fall case) -> a pitch band (slightly forward) + a CoM-over-feet term;
  * sway: roll 2.8-3.7 deg RMS, roll rate 38-50 deg/s, CoM lateral velocity 146-179 mm/s RMS (3x the forward speed).
    The policy's own hip-roll residual (3.9 deg RMS, mean ~3.1 deg OUTWARD on both legs) widens the stance from the
    calibrated width to 140-144 mm -> roll / roll-rate / lateral-velocity terms with dead zones that keep the weight
    transfer the gait needs, and a stance-width term toward the CALIBRATED width;
  * swing foot: 12-21 mm lateral vs 25-35 mm forward excursion (ratio 1.4-1.9 randomized) -> swing-foot lateral
    excursion term + a touchdown reward for landing FORWARD of the stance foot (foot-relative, not body travel).

Penalties: P_i = cap_i * tanh(raw_i / cap_i). The total new penalty is clipped to `pen_budget` (0.25) and multiplied by
the introduction level, so the reward scale is always >= exp(-0.25) = 0.78 (a first draft with 0.35 failed the replay).
Positive terms: bounded, also scaled by the level.
Rehearsal: `rehearsal` (20 %) of the episodes are Goal V2 exactly (stride 1.0, no new terms).
"""
import math

import numpy as np

from blue_bot_rl.v2.env_goal31 import BlueBotGoal31Env, bounded, make_goal31

GOAL4 = dict(level=0.0, stride=1.15, ref=None, rehearsal=0.2, pen_budget=0.25, pos_budget=0.6,
             # posture
             pitch_target_deg=1.0, pitch_dead_deg=1.5, pitch_scale_deg=3.0, pitch_w=1.0, pitch_cap=0.04,
             back_dead_deg=1.0, back_scale_deg=2.0, back_w=1.0, back_cap=0.04,
             com_behind_free_mm=12.0, com_behind_scale_mm=10.0, com_behind_w=0.5, com_behind_cap=0.02,
             roll_dead_deg=2.5, roll_scale_deg=2.0, roll_w=1.0, roll_cap=0.04,
             roll_rate_dead_dps=40.0, roll_rate_scale_dps=40.0, roll_rate_w=1.0, roll_rate_cap=0.03,
             lat_v_dead_mm_s=120.0, lat_v_scale_mm_s=100.0, lat_v_w=1.0, lat_v_cap=0.03,
             ang_acc_dead_dps2=1500.0, ang_acc_scale_dps2=1500.0, ang_acc_w=0.5, ang_acc_cap=0.02,
             bounce_dead_mm_s=70.0, bounce_scale_mm_s=50.0, bounce_w=0.5, bounce_cap=0.02,
             # feet
             width_free_mm=6.0, width_scale_mm=10.0, width_w=1.0, width_cap=0.03,
             swing_lat_free_mm=8.0, swing_lat_scale_mm=8.0, swing_lat_w=1.0, swing_lat_cap=0.03,
             touchdown_w=2.0, touchdown_target_mm=25.0, touchdown_confirm_s=0.08, touchdown_load_bw=0.3,
             swing_fwd_w=0.2, swing_fwd_scale_mm_s=150.0,
             # post-goal phase (after the 1 s success hold, <= after_success_s = 3 s before truncation); ALL episodes
             post_goal_fix=True, post_leave_w=0.7, post_leave_scale_m=0.05, post_still_w=0.5, post_still_scale_mm_s=20.0,
             post_floor=0.05)
POST_GOAL_DOC = """Post-goal fix (results/v4/post_goal_replay.json). In Goal V2's reward, after success:
  progress = 3 * clip((d_prev - d) / (v_max dt), -1, 1.5) pays down to -3 / step while the robot walks AWAY from the
  target, and stay = -0.5 / step outside the 10 cm radius; meanwhile step_event / step_advance / clearance /
  contact_match keep paying for stepping. An overshooting robot could therefore prefer falling (-10) to the remaining
  <= 3 s upright (worst replay: continuation value -13.9 vs -10).
Goal V4, only once success_t is set (pre-success reward = Goal V2's exactly):
  progress -> -post_leave_w * clip((d - r_success) / post_leave_scale_m, 0, 1)      (bounded leaving penalty, <= 0.7,
                                                                                      full 5 cm outside the 10 cm region)
  stay     -> unchanged inside (+0.5); the -0.5 outside is replaced by the leaving penalty above
  still    =  post_still_w * exp(-(v_xy / 20 mm/s)^2) inside the region              (stable balance + stopping, <= 0.5)
  step_event, step_advance, clearance, contact_match -> 0                             (no reward for unnecessary steps)
  reward floor: while upright and not terminated, reward >= post_floor (0.05), so staying up always beats -10."""
PEN = ('v4_pitch', 'v4_back', 'v4_com_behind', 'v4_roll', 'v4_roll_rate', 'v4_lat_v', 'v4_ang_acc', 'v4_bounce', 'v4_width', 'v4_swing_lat')
POS = ('v4_touchdown', 'v4_swing_fwd')


def make_goal4(cfg2, overrides=None):
    """Goal V3.1 at level 0 (= Goal V2 task / reward) + stride 1.15 + the Goal V4 settings."""
    make_goal31(cfg2, overrides={'level': 0.0})
    g4 = {**GOAL4, **(overrides or {})}
    cfg2.robust['goal4'] = g4
    cfg2.reference.speed_gain = float(g4['stride'])             # original cadence; stride x1.15
    g4['ref_original'] = {k: float(getattr(cfg2.reference, k)) for k in (g4.get('ref') or {})}
    for k, v in (g4.get('ref') or {}).items():                  # explicit, recorded reference proposals (e.g. crouch_m 0.009);
        setattr(cfg2.reference, k, float(v))                    # the calibrated home pose / servo calibration are never changed
    return cfg2


class BlueBotGoal4Env(BlueBotGoal31Env):
    def __init__(self, config=None):
        super().__init__(config)
        self.g4 = {**GOAL4, **self.rb.get('goal4', {})}
        self.lam4 = float(self.g4['level'])
        self.rehearsing = False
        self._gain = self.reference.p.speed_gain
        m = self.model
        self._sole = [next(g for g in gs if 'sole' in m.geom(g).name) for gs in self.foot_geoms]
        self.set_v31_level(0.0)
        self.v4 = {}

    def set_v31_level(self, lam):                   # Goal V3.1's stop / velocity features stay OFF in Goal V4
        return super().set_v31_level(0.0)

    def set_v4_level(self, lam):
        self.lam4 = float(np.clip(lam, 0.0, 1.0))
        return self.lam4

    def _start_episode(self, options):
        self.rehearsing = self.eval_case is None and self.np_random.uniform() < self.g4['rehearsal']
        self.reference.p.speed_gain = self._gain / self.g4['stride'] if self.rehearsing else self._gain
        for k, v in (self.g4.get('ref') or {}).items():          # rehearsal = Goal V2's ORIGINAL reference exactly
            setattr(self.reference.p, k, float(self.g4['ref_original'][k] if self.rehearsing else v))
        out = super()._start_episode(options)
        self._post_active = False
        self.v4 = {'prev_com': None, 'prev_gyro': None, 'width0': None, 'swing_lat0': [None, None], 'pending': [],
                   'sum': {k: 0.0 for k in PEN + POS}, 'n': 0, 'raw': {}}
        return out

    # ------------------------------------------------------------------ measurements (true state)
    def _v4_state(self):
        d, v4 = self.data, self.v4
        g = self.gravity_robot()
        h = self.yaw()
        fwd, lat = np.array([math.cos(h), math.sin(h)]), np.array([-math.sin(h), math.cos(h)])
        com = d.subtree_com[self.root].copy()
        gyro = self.gyro_robot()
        vcom = np.zeros(3) if v4['prev_com'] is None else (com - v4['prev_com']) / self.dt
        acc = np.zeros(2) if v4['prev_gyro'] is None else (gyro[:2] - v4['prev_gyro']) / self.dt
        v4['prev_com'], v4['prev_gyro'] = com, gyro[:2].copy()
        feet = np.array([d.geom_xpos[i][:2] for i in self._sole])
        return {'pitch': math.degrees(math.atan2(g[0], -g[2])), 'roll': math.degrees(math.atan2(g[1], -g[2])),
                'roll_rate': math.degrees(gyro[0]), 'acc': math.degrees(float(np.hypot(*acc))),
                'v_lat': 1000 * float(vcom[:2] @ lat), 'v_z': 1000 * float(vcom[2]), 'com': com, 'fwd': fwd, 'lat': lat,
                'feet_fwd': feet @ fwd, 'feet_lat': feet @ lat, 'com_fwd': float(com[:2] @ fwd)}

    def extra_penalty_terms(self, s, w):
        out = super().extra_penalty_terms(s, w)
        g4, v4 = self.g4, self.v4
        st = v4.get('st') or self._v4_state()
        lam = 0.0 if self.rehearsing else self.lam4
        sq = lambda x, dead, scale: (max(abs(x) - dead, 0.0) / scale) ** 2
        tr = self.tracker
        loaded = tr.loads > tr.load
        if loaded.all():
            width = 1000 * abs(float(st['feet_lat'][0] - st['feet_lat'][1]))
            if v4['width0'] is None and self.episode.t < 0.3:
                v4['width0'] = width                       # the calibrated home stance (episode start, both feet down)
        else:
            width = None
        behind = 1000 * (float(np.mean(st['feet_fwd'][loaded])) - st['com_fwd']) if loaded.any() else 0.0   # + = CoM behind
        raw = {'v4_pitch': g4['pitch_w'] * sq(st['pitch'] - g4['pitch_target_deg'], g4['pitch_dead_deg'], g4['pitch_scale_deg']),
               'v4_back': g4['back_w'] * (max(-st['pitch'] - g4['back_dead_deg'], 0.0) / g4['back_scale_deg']) ** 2,
               'v4_com_behind': g4['com_behind_w'] * (max(behind - g4['com_behind_free_mm'], 0.0) / g4['com_behind_scale_mm']) ** 2,
               'v4_roll': g4['roll_w'] * sq(st['roll'], g4['roll_dead_deg'], g4['roll_scale_deg']),
               'v4_roll_rate': g4['roll_rate_w'] * sq(st['roll_rate'], g4['roll_rate_dead_dps'], g4['roll_rate_scale_dps']),
               'v4_lat_v': g4['lat_v_w'] * sq(st['v_lat'], g4['lat_v_dead_mm_s'], g4['lat_v_scale_mm_s']),
               'v4_ang_acc': g4['ang_acc_w'] * sq(st['acc'], g4['ang_acc_dead_dps2'], g4['ang_acc_scale_dps2']),
               'v4_bounce': g4['bounce_w'] * sq(st['v_z'], g4['bounce_dead_mm_s'], g4['bounce_scale_mm_s']),
               'v4_width': g4['width_w'] * (sq(width - v4['width0'], g4['width_free_mm'], g4['width_scale_mm'])
                                            if width is not None and v4['width0'] is not None else 0.0),
               'v4_swing_lat': 0.0}
        for leg in (0, 1):                                  # swing-foot lateral excursion from its OWN lift-off position
            if tr.loads[leg] < tr.unload:
                if v4['swing_lat0'][leg] is None:
                    v4['swing_lat0'][leg] = float(st['feet_lat'][leg])
                exc = 1000 * abs(float(st['feet_lat'][leg]) - v4['swing_lat0'][leg])
                raw['v4_swing_lat'] += g4['swing_lat_w'] * (max(exc - g4['swing_lat_free_mm'], 0.0) / g4['swing_lat_scale_mm']) ** 2
            elif tr.loads[leg] > tr.load:
                v4['swing_lat0'][leg] = None
        caps = {k: g4[k[3:] + '_cap'] for k in PEN}
        b = {k: bounded(raw[k], caps[k]) for k in PEN}
        tot = sum(b.values())
        scale = min(1.0, g4['pen_budget'] / tot) if tot > 0 else 1.0
        for k in PEN:
            out[k] = lam * scale * b[k]
            v4['sum'][k] += out[k]
        v4['raw'] = {**raw, 'width_mm': width, 'com_behind_mm': behind}
        v4['n'] += 1
        return out

    def _post_goal(self):
        """True from the step AFTER the success step (Goal V2's success step itself is unchanged)."""
        return bool(self.g4.get('post_goal_fix')) and getattr(self, '_post_active', False)

    def task_term_scale(self):
        sc = super().task_term_scale()
        if self._post_goal():
            sc.update({'step_event': 0.0, 'step_advance': 0.0, 'clearance': 0.0, 'contact_match': 0.0})
        return sc

    def extra_task_terms(self, s, w):
        out = super().extra_task_terms(s, w)
        g4, v4, tr = self.g4, self.v4, self.tracker
        out['post_still'] = 0.0
        if self._post_goal():
            d, r_s = self.target_distance(), self.g['success_radius']
            out['progress'] = -g4['post_leave_w'] * float(np.clip((d - r_s) / g4['post_leave_scale_m'], 0.0, 1.0))
            inside = d < r_s
            out['stay'] = self.g['stay'] if inside else 0.0
            sp = 1000 * math.hypot(float(self.v2.vx_avg), float(self.v2.vy_avg))
            out['post_still'] = g4['post_still_w'] * math.exp(-(sp / g4['post_still_scale_mm_s']) ** 2) if inside else 0.0
        lam = 0.0 if self.rehearsing else self.lam4
        st = self._v4_state()                               # computed ONCE per step (task terms run before penalties)
        v4['st'] = st
        t = self.episode.t
        td = 0.0
        for leg in (0, 1):                                  # touchdown landing AHEAD of the other (stance) foot
            if tr.new_step[leg] and tr.new_alt_step:
                ahead = 1000 * float(st['feet_fwd'][leg] - st['feet_fwd'][1 - leg])
                v4['pending'].append((t, leg, ahead))
        keep = []
        for (t0, leg, ahead) in v4['pending']:              # paid only once the foot really carries weight (stable landing)
            if tr.loads[leg] > g4['touchdown_load_bw'] * self.weight:
                td += g4['touchdown_w'] * float(np.clip(ahead / g4['touchdown_target_mm'], 0.0, 1.2))
            elif t - t0 < g4['touchdown_confirm_s']:
                keep.append((t0, leg, ahead))
        v4['pending'] = keep
        sf = 0.0
        loaded = tr.loads > tr.load
        if loaded.sum() == 1:                               # swing foot forward speed RELATIVE to the stance foot
            sw = int(np.flatnonzero(~loaded)[0]) if (~loaded).any() else None
            if sw is not None and tr.loads[sw] < tr.unload:
                prev = v4.get('prev_rel')
                rel = float(st['feet_fwd'][sw] - st['feet_fwd'][1 - sw])
                if prev is not None and prev[0] == sw:
                    sf = g4['swing_fwd_w'] * float(np.clip(1000 * (rel - prev[1]) / self.dt / g4['swing_fwd_scale_mm_s'], -1.0, 1.0))
                v4['prev_rel'] = (sw, rel)
        else:
            v4['prev_rel'] = None
        pos = {'v4_touchdown': td, 'v4_swing_fwd': sf}
        tot = sum(max(x, 0.0) for x in pos.values())
        scale = min(1.0, g4['pos_budget'] / tot) if tot > g4['pos_budget'] else 1.0
        for k, x in pos.items():
            out[k] = lam * scale * x
            v4['sum'][k] += out[k]
        return out

    def step(self, action):
        obs, r, term, trunc, info = super().step(action)
        info['rew/post_floor'] = 0.0
        if self._post_goal() and not term and r < self.g4['post_floor']:
            info['rew/post_floor'] = self.g4['post_floor'] - r
            r = self.g4['post_floor']
        self._post_active = self.goal.get('success_t') is not None      # post-goal terms apply from the next step
        raw = self.v4.get('raw', {})
        info.update({f'v4raw/{k}': v for k, v in raw.items() if v is not None})
        st = self.v4.get('st')
        if st:
            info.update({'v4/pitch_deg': st['pitch'], 'v4/roll_deg': st['roll'], 'v4/roll_rate_dps': st['roll_rate'],
                         'v4/lat_v_mm_s': st['v_lat'], 'v4/level': self.lam4, 'v4/rehearsal': float(self.rehearsing)})
        if (term or trunc) and 'episode_metrics' in info:
            n = max(self.v4['n'], 1)
            info['episode_metrics'].update({f'{k}_mean': v / n for k, v in self.v4['sum'].items()})
            info['episode_metrics']['v4_rehearsal'] = float(self.rehearsing)
        return obs, r, term, trunc, info

    def curriculum_state(self):
        st = super().curriculum_state()
        st['v4_level'] = float(self.lam4)
        return st

    def set_curriculum_state(self, state):
        super().set_curriculum_state(state)
        if 'v4_level' in state:
            self.lam4 = float(state['v4_level'])
        self.set_v31_level(0.0)
