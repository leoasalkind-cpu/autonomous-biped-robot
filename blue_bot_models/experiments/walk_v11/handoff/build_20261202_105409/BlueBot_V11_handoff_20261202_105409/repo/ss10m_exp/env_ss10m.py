"""Goal SS10M training environment (SIMULATION ONLY). New class; every existing environment is used unchanged.

  SS10MEnv -> startup_stability_exp.GoalSSEnv -> BlueBotJuanEnv -> BlueBotStartupEnv -> BlueBotGoal31Env -> ... Goal V2
  Juan reference (9 mm crouch), measured mass (1.66-1.76 kg, CAD-scaled / cover-shell placements), Goal V2 task, reward,
  stop rules (15 deg tilt), joint limits, -19.8 deg ankle floor, hardware model (30-70 ms bus dead time = 65-110 ms
  effective; real 70-100 ms -> NO extra delay), servo stiffness 0.55-1.15 x / strength 0.9-1.1, friction, IMU model.

Added on top (all bounded, all scaled by levels the curriculum raises gradually; level 0 = the Juan 500K task exactly
except for the wider physics randomization):
  A  CoM robustness: CoM fore-aft -35 .. +25 mm (was -35 .. +10), startup lean from ankle zero offsets -2 .. +2 deg
     (was -1 .. +1.5; the static lean equivalent keeps Goal V2's cap). Mass / inertia: the measured placements.
  B  startup (Goal SU terms, sagittal caps 0.08 / 0.06, first 2-3 s only, su level 0 -> 1) + ss_edge: a LOADED foot
     touching the floor only at its toe or heel quarter (rolling on an edge) during the startup window (cap 0.03).
     su_no_step keeps 'stand still' unprofitable.
  B2 controlled acceleration: Goal V3.1's velocity-command episodes (stand / walk / stop / resume, speed changes),
     goal v_max 0.03 .. 0.05, gait gate, bounded speed-tracking / stop-drift terms - through V3.1's own level, which the
     Juan / SU environments lock at 0 and this class unlocks (capped by the curriculum).
  C  pace: + pace_w x min(1, vx_avg / cmd) while the command is >= 0.02 m/s, the robot is upright (|pitch change| < 8,
     |roll| < 6 deg) AND it is really stepping (an alternating touchdown in the last 0.6 s): forward speed that comes
     from steps, not from leaning, sliding or stepping in place (Goal V2's slip / contact terms stay). Command cap
     0.05 m/s (the deployed range). Two bounded penalties with the same pace level: ss_slip (stance slip above 15 mm/s,
     cap 0.03) and ss_inplace (stepping while the cycle-averaged speed is < 30 % of a >= 0.02 m/s command, cap 0.03).
"""
import math
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
for p in (str(ROOT), str(ROOT / 'juan_imitation'), str(ROOT / 'startup_stability_exp')):
    if p not in sys.path:
        sys.path.insert(0, p)

from blue_bot_rl.v2.env_goal31 import BlueBotGoal31Env, bounded  # noqa: E402
from env_juan_startup import GoalSSEnv, make_juan_startup  # noqa: E402

SS10 = dict(edge_cap=0.03, edge_quarter=0.5, pace_w=0.25, pace_cmd_min=0.02, pace_pitch_deg=8.0, pace_roll_deg=6.0,
            pace_step_window_s=0.6, ankle_lo_deg=[-1.0, -2.0], ankle_hi_deg=[1.0, 2.0],
            slip_free_mm_s=15.0, slip_scale_mm_s=30.0, slip_cap=0.03, inplace_frac=0.3, inplace_cap=0.03)


def make_ss10m(cfg2, overrides=None):
    make_juan_startup(cfg2)                       # SU terms (sagittal caps) + Juan reference + measured mass + CoM -35..+25
    ss = {**SS10, **(overrides or {})}
    g = cfg2.robust['goal']
    g['ankle_lo_deg'], g['ankle_hi_deg'] = list(ss['ankle_lo_deg']), list(ss['ankle_hi_deg'])
    cfg2.robust['ss10'] = ss
    return cfg2


class SS10MEnv(GoalSSEnv):
    def __init__(self, config=None):
        self._v31_target = 0.0
        super().__init__(config)
        self.ss = {**SS10, **self.rb.get('ss10', {})}
        self.pace_level, self.ss_stage = 0.0, 1
        m = self.model
        f0 = self.root_rot()[:, 0]
        self._sole_axis, self._sole_half = [], []
        for g in self._sole:
            ax = int(np.argmax(np.abs(self.data.geom_xmat[g].reshape(3, 3).T @ f0)))
            self._sole_axis.append(ax)
            self._sole_half.append(float(m.geom_size[g][ax]))
        self.ss_sum = {'ss_edge': 0.0, 'ss_pace': 0.0, 'ss_slip': 0.0, 'ss_inplace': 0.0}

    # ---------------------------------------------------------------- curriculum interface (callback -> every worker)
    def set_ss_state(self, st):
        """st: {'stage', 'su', 'v31', 'pace'} levels in [0, 1]."""
        self.ss_stage = int(st.get('stage', self.ss_stage))
        self.set_su_level(float(st.get('su', self.lam_su)))
        self._v31_target = float(np.clip(st.get('v31', self._v31_target), 0.0, 1.0))
        BlueBotGoal31Env.set_v31_level(self, self._v31_target)
        self.pace_level = float(np.clip(st.get('pace', self.pace_level), 0.0, 1.0))
        return {'stage': self.ss_stage, 'su': self.lam_su, 'v31': self.lam, 'pace': self.pace_level}

    def set_v31_level(self, lam):                  # Juan / SU lock V3.1 at 0; here the curriculum decides (default 0)
        return BlueBotGoal31Env.set_v31_level(self, getattr(self, '_v31_target', 0.0))

    def curriculum_state(self):
        st = super().curriculum_state()
        st.update({'ss_stage': self.ss_stage, 'v31_level': float(self.lam), 'pace_level': self.pace_level})
        return st

    def set_curriculum_state(self, state):
        super().set_curriculum_state(state)
        if 'v31_level' in state:
            self._v31_target = float(state['v31_level'])
        if 'pace_level' in state:
            self.pace_level = float(state['pace_level'])
        if 'ss_stage' in state:
            self.ss_stage = int(state['ss_stage'])
        BlueBotGoal31Env.set_v31_level(self, self._v31_target)

    def _start_episode(self, options):
        out = super()._start_episode(options)
        self._alt_times = []
        self.ss_sum = {'ss_edge': 0.0, 'ss_pace': 0.0, 'ss_slip': 0.0, 'ss_inplace': 0.0}
        return out

    # ---------------------------------------------------------------- terms
    def _edge_feet(self):
        d, tr = self.data, self.tracker
        fwd = self.root_rot()[:, 0].copy(); fwd[2] = 0.0
        fwd /= max(np.linalg.norm(fwd), 1e-9)
        n = 0
        for leg in (0, 1):
            if tr.loads[leg] <= tr.load:
                continue
            c = d.geom_xpos[self._sole[leg]]
            pts = [float((d.contact[i].pos - c) @ fwd) for i in range(d.ncon)
                   if self.geom_foot[d.contact[i].geom1] == leg or self.geom_foot[d.contact[i].geom2] == leg]
            h = self.ss['edge_quarter'] * self._sole_half[leg]
            if pts and (min(pts) > h or max(pts) < -h):
                n += 1
        return n

    def extra_penalty_terms(self, s_, w_):
        out = super().extra_penalty_terms(s_, w_)
        stage, wt = self.stage_weight()
        k = (self.lam_su * wt) if self._active() else 0.0
        out['ss_edge'] = k * bounded(float(self._edge_feet()), self.ss['edge_cap']) if k > 0 else 0.0
        self.ss_sum['ss_edge'] += out['ss_edge']
        slip_p, inplace_p = 0.0, 0.0
        if self.pace_level > 0:
            tr, ss = self.tracker, self.ss
            loaded = tr.loads > tr.load
            slip = max([1000 * float(tr.slip_speed[i]) for i in (0, 1) if loaded[i]] or [0.0])
            slip_p = self.pace_level * bounded((max(slip - ss['slip_free_mm_s'], 0.0) / ss['slip_scale_mm_s']) ** 2, ss['slip_cap'])
            cmd = float(self.command.vec[0])
            alt = getattr(self, '_alt_times', [])
            stepping = bool(alt) and self.episode.t - alt[-1] <= ss['pace_step_window_s']
            if cmd >= ss['pace_cmd_min'] and stepping and float(self.v2.vx_avg) < ss['inplace_frac'] * cmd:
                inplace_p = self.pace_level * ss['inplace_cap']
        out['ss_slip'], out['ss_inplace'] = slip_p, inplace_p
        self.ss_sum['ss_slip'] += slip_p
        self.ss_sum['ss_inplace'] += inplace_p
        return out

    def extra_task_terms(self, s_, w_):
        out = super().extra_task_terms(s_, w_)
        tr, t = self.tracker, self.episode.t
        for leg in (0, 1):
            if tr.new_step[leg] and tr.new_alt_step:
                self._alt_times.append(t)
        pace = 0.0
        if self.pace_level > 0:
            cmd = float(self.command.vec[0])
            st = self.s.get('st') or self._state()
            upright = abs(st['pitch'] - (self.s.get('pitch0') or st['pitch'])) < self.ss['pace_pitch_deg'] and abs(st['roll']) < self.ss['pace_roll_deg']
            stepping = bool(self._alt_times) and t - self._alt_times[-1] <= self.ss['pace_step_window_s']
            if cmd >= self.ss['pace_cmd_min'] and upright and stepping:
                pace = self.pace_level * self.ss['pace_w'] * float(np.clip(float(self.v2.vx_avg) / cmd, 0.0, 1.0))
        out['ss_pace'] = pace
        self.ss_sum['ss_pace'] += pace
        return out

    def step(self, action):
        obs, r, term, trunc, info = super().step(action)
        if (term or trunc) and 'episode_metrics' in info:
            n = max(self.s.get('n', 1), 1)
            info['episode_metrics'].update({f'{k}_mean': v / n for k, v in self.ss_sum.items()})
            info['episode_metrics']['ss_stage'] = self.ss_stage
        return obs, r, term, trunc, info
