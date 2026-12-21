#!/usr/bin/env python3
"""V131 environment (SIMULATION ONLY, 12-19 21:00): three strategies for "does not make one wrong step and go flying" on the real rug.
= V130's env (speedsters/v130_20261219/imit130.py: V127 disturbances + adaptive level + recovery freedom + friction band + V130's
back-to-walk reward; actor observation unchanged, so the V124 Pi launcher runs every V131 walker) plus, ALL OFF by default (defaults =
exactly V130):

SHARED WORLD (all three V131 runs): a SOFT FLOOR / RUG band. 12-19 20:45 probe (scratchpad v131/probe48, probe32c): every current
walker fails on soft contact: v127_a_16000k full runs hard 39/48, rug_soft (solref 0.05 s, solimp width 4 mm) 13/48, thick rug
(0.06 s, 6 mm, 6 mm pile, mu 2.0) 0/48; the decomposition shows the SOFTNESS is the cause (pile 3 mm alone 27/32, mu 2.0 alone 27/32,
half softness 27/32 = hard), and the falls are tip-overs (Pi tilt stop), not toe catches (swing apex ~20 mm on the rug).
  rug_p        share of episodes on a soft floor; softness s ~ U(0, rug_lvl) per episode, and with s:
                 ground + sole solref timeconst = lerp(rug_solref, s), solimp width = lerp(rug_solimp, s), ground margin (pile) = lerp(rug_margin, s)
               (12-09 surface campaign representation, experiments/surface_20261209/surf.py; values are ESTIMATES in simulator units)
  rug_lvl      adapts per environment like the disturbance level: over rug_win soft-floor episodes WITHOUT disturbances,
               + rug_step if completion >= rug_up, - rug_step if < rug_down, kept in [rug_lvl_min, rug_lvl_max]
  rug_fixed    evaluation: {'solref_t', 'solimp_w', 'margin'} on every episode (no adaptation); 'hard' = nominal contact
  Hard-floor episodes restore the nominal contact (the model keeps these values across resets otherwise).

STRATEGY A "steps" (capture point; 20:47 probe: in single support the extrapolated centre of mass XCoM = CoM + v / w0, w0 =
sqrt(g / CoM height), sits 0.01-0.14 m ahead of the stance sole centre and >= 2.6 cm inside it in 98 % of normal-walking ticks; in the
0.6-1.2 s before a stop it is outside that band in 15-23 % of ticks, 29-34 % in the last 0.6 s, mostly BEHIND the stance foot):
  k_cap        per tick in single support: k_cap x min(cap_max, sum((excess / cap_sc)^2)), excess = how far the XCoM is outside the band
               [cap_fwd_lo, cap_fwd_hi] ahead of the stance sole centre, and less than cap_lat_in inside it laterally. Keeping the XCoM
               in the band at the NEXT single support needs the swing foot placed where it catches the body: a capture step.
STRATEGY B "calm" (stay away from the edge; probe: tilt error vs the teacher lean median 5.9 deg 0.6-1.2 s before stops, 11.7 deg in
the last 0.6 s; normal walking p95 9.5, p99 12):
  k_edge       per tick: k_edge x min(edge_max, ((tilt - edge_tilt_deg)+ / edge_tilt_sc)^2 + ((|roll| - edge_roll_deg)+ / edge_roll_sc)^2
               + ((|w_xy| - edge_w)+ / edge_w_sc)^2)
  k_warn       one-off cost for a NEAR MISS: tilt error > warn_tilt_deg or |roll| > warn_roll_deg (counted again only after 0.5 s back
               under the edge thresholds). A near miss costs like part of a fall even if the robot survives.
STRATEGY C "smooth" (motions the real servos can follow; 12-17 floor logs: real joint delay 105-130 ms, |cmd - meas| p95 45 deg;
12-12 hw analysis: lunges are policy-made, motion vs tracking error +0.51):
  k_rate       per tick: k_rate x min(smooth_max, mean_j((servo target change this tick)_j / rate_sc)^2)   (rad)
  k_acc        per tick: k_acc x min(smooth_max, (rms joint acceleration / acc_sc)^2)                       (rad/s^2)
  (the C run also lowers the impact cost's free level imp_free_bw, an imit125 setting)
Episode info adds: rug (s, lvl, solref, margin), cap (single-support ticks, ticks out of band, cost), edge cost, near misses, rate / acc
rms and costs. Settings in CFG (hot-reloadable)."""
import math
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
V130 = HERE.parent / 'v130_20261219'
sys.path.insert(0, str(V130))
import imit130 as J0  # noqa: E402

J7 = J0.J7
J5 = J0.J5
J = J0.J            # imit124
I = J0.I            # imit120
FAMILY = J0.FAMILY
KINDS = J0.KINDS
torsion_for_mu = J0.torsion_for_mu

CFG_EXTRA = dict(rug_p=0.0, rug_lvl0=0.3, rug_lvl_min=0.0, rug_lvl_max=1.0, rug_step=0.05, rug_win=16, rug_up=0.70, rug_down=0.50,
                 rug_solref=[0.02, 0.06], rug_solimp=[0.001, 0.006], rug_margin=[0.0, 0.006], rug_fixed=None,
                 k_cap=0.0, cap_fwd_lo=-0.01, cap_fwd_hi=0.14, cap_lat_in=0.02, cap_sc=0.03, cap_max=9.0,
                 k_edge=0.0, edge_tilt_deg=10.0, edge_tilt_sc=5.0, edge_roll_deg=13.0, edge_roll_sc=4.0, edge_w=3.2, edge_w_sc=1.0,
                 edge_max=9.0, k_warn=0.0, warn_tilt_deg=18.0, warn_roll_deg=20.0,
                 k_rate=0.0, rate_sc=0.03, k_acc=0.0, acc_sc=100.0, smooth_max=9.0)
CFG = dict(J0.CFG, **CFG_EXTRA)
W = I.W
BOX = np.array([[x, y, z] for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)], float)


def lerp(r, s):
    return float(r[0]) + float(s) * (float(r[1]) - float(r[0]))


def env_class():
    Base = J0.env_class()

    class RunRampEnv131(Base):
        def __init__(self, config=None, v_tgt=None, rsi=True, seed=0):
            super().__init__(config, v_tgt=v_tgt, rsi=rsi, seed=seed)
            self._init131(seed)

        def _init131(self, seed=0):
            for k, v in CFG_EXTRA.items():
                self.c.setdefault(k, v)
            if not hasattr(self, '_rrng'):
                self._rrng = np.random.default_rng(int(seed) + 131)
                self.rug_lvl = float(self.c['rug_lvl0'])
                self._rug_tally = []
                self._nom = None
                self.R1 = None

        def set_cfg(self, d):
            out = super().set_cfg(d)
            if hasattr(self, 'rug_lvl'):
                self.rug_lvl = float(np.clip(self.rug_lvl, float(self.c['rug_lvl_min']), float(self.c['rug_lvl_max'])))
            return out

        # ------------------------------------------------------------- soft floor
        def _apply_rug(self):
            m, c = self.model, self.c
            G = self._ground_soles()
            if self._nom is None:
                self._nom = {'solref': m.geom_solref[G].copy(), 'solimp': m.geom_solimp[G].copy(), 'margin': float(m.geom_margin[G[0]])}
            fx = c.get('rug_fixed')
            on, s = False, 0.0
            if fx is not None and fx != 'hard':
                on = True
                sr, sw, mg = float(fx['solref_t']), float(fx['solimp_w']), float(fx['margin'])
            elif fx is None and self._rrng.uniform() < float(c['rug_p']):
                on = True
                s = float(self._rrng.uniform(0.0, self.rug_lvl))
                sr, sw, mg = lerp(c['rug_solref'], s), lerp(c['rug_solimp'], s), lerp(c['rug_margin'], s)
            if on:
                for g in G:
                    m.geom_solref[g] = (sr, 1.0)
                    m.geom_solimp[g, 2] = sw
                m.geom_margin[G[0]] = mg
            else:
                m.geom_solref[G] = self._nom['solref']
                m.geom_solimp[G] = self._nom['solimp']
                m.geom_margin[G[0]] = self._nom['margin']
                sr, sw, mg = float(self._nom['solref'][0, 0]), float(self._nom['solimp'][0, 2]), self._nom['margin']
            return {'on': on, 's': s, 'solref': sr, 'solimp': sw, 'margin': mg, 'lvl': self.rug_lvl}

        def _rug_outcome(self, completed):
            c = self.c
            self._rug_tally.append(bool(completed))
            if len(self._rug_tally) >= int(c['rug_win']):
                rate = float(np.mean(self._rug_tally))
                if rate >= float(c['rug_up']):
                    self.rug_lvl += float(c['rug_step'])
                elif rate < float(c['rug_down']):
                    self.rug_lvl -= float(c['rug_step'])
                self.rug_lvl = float(np.clip(self.rug_lvl, float(c['rug_lvl_min']), float(c['rug_lvl_max'])))
                self._rug_tally = []

        # ------------------------------------------------------------- episode start
        def reset(self, *, seed=None, options=None):
            if not hasattr(self, 'c'):
                return super().reset(seed=seed, options=options)
            self._init131(0 if seed is None else seed)
            if seed is not None:
                self._rrng = np.random.default_rng(int(seed) + 131)
            rug = self._apply_rug()
            out = super().reset(seed=seed, options=options)
            self.R1 = {'rug': rug, 'ss': 0, 'cap_out': 0, 'cap_cost': 0.0, 'edge_cost': 0.0, 'warn_n': 0, 'warn_armed': True, 'calm_t': 0.0,
                       'rate_sq': 0.0, 'acc_sq': 0.0, 'n': 0, 'smooth_cost': 0.0, 'tgt_prev': None, 'qd_prev': None}
            return out

        # ------------------------------------------------------------- measurements
        def _com_state(self):
            import mujoco
            m, d = self.model, self.data
            M = m.body_mass[1:]
            com = (M[:, None] * d.xipos[1:]).sum(0) / M.sum()          # NOT subtree_com: body_subtreemass is stale after mass randomisation
            v6 = np.zeros(6)
            vc = np.zeros(3)
            for b in range(1, m.nbody):
                mujoco.mj_objectVelocity(m, d, mujoco.mjtObj.mjOBJ_BODY, b, v6, 0)
                vc += m.body_mass[b] * v6[3:]
            return com, vc / M.sum()

        def _sole_centre(self, leg):
            m, d = self.model, self.data
            P = []
            for g in self.foot_geoms[leg]:
                P.append((d.geom_xpos[g] + (BOX * m.geom_size[g]) @ d.geom_xmat[g].reshape(3, 3).T)[:, :2])
            return np.concatenate(P).mean(0)

        # ------------------------------------------------------------- step
        def step(self, action):
            obs, r, term, trunc, info = super().step(action)
            c, R1 = self.c, self.R1
            if R1 is None:
                return obs, r, term, trunc, info
            R1['n'] += 1
            # ---- A: capture-point band (single support)
            loads = self.foot_forces() / self.weight
            on = loads > 0.05
            if on.sum() == 1:
                R1['ss'] += 1
                leg = int(np.argmax(on))
                com, vc = self._com_state()
                gm = float(self._rug_margin_now())
                w0 = math.sqrt(9.81 / max(float(com[2]) - gm, 0.05))
                xc = com[:2] + vc[:2] / w0
                h = float(self.command.heading_target)
                fwd = np.array([math.cos(h), math.sin(h)])
                lat = np.array([-fwd[1], fwd[0]])
                fc, fo = self._sole_centre(leg), self._sole_centre(1 - leg)
                out_ = 1.0 if float((fc - fo) @ lat) >= 0 else -1.0
                xs = float((xc - fc) @ fwd)
                xl = float((xc - fc) @ lat) * out_                      # > 0: outside the stance foot (away from the other foot)
                ex = (max(0.0, float(c['cap_fwd_lo']) - xs) + max(0.0, xs - float(c['cap_fwd_hi']))) / float(c['cap_sc'])
                ey = max(0.0, xl + float(c['cap_lat_in'])) / float(c['cap_sc'])
                if ex > 0 or ey > 0:
                    R1['cap_out'] += 1
                if float(c['k_cap']) > 0:
                    cc = float(c['k_cap']) * min(float(c['cap_max']), ex * ex + ey * ey)
                    r -= cc
                    R1['cap_cost'] += cc
            # ---- B: near-fall barrier and near misses
            g = self.gravity_robot()
            pitch = math.atan2(g[0], -g[2])
            roll = math.degrees(abs(math.atan2(-g[1], -g[2])))
            tilt = math.degrees(abs(pitch - float(self.X['pitch_rad'])))
            w = self.gyro_robot()
            wxy = math.hypot(float(w[0]), float(w[1]))
            e2 = ((max(0.0, tilt - float(c['edge_tilt_deg'])) / float(c['edge_tilt_sc'])) ** 2
                  + (max(0.0, roll - float(c['edge_roll_deg'])) / float(c['edge_roll_sc'])) ** 2
                  + (max(0.0, wxy - float(c['edge_w'])) / float(c['edge_w_sc'])) ** 2)
            if float(c['k_edge']) > 0:
                ce = float(c['k_edge']) * min(float(c['edge_max']), e2)
                r -= ce
                R1['edge_cost'] += ce
            if tilt > float(c['warn_tilt_deg']) or roll > float(c['warn_roll_deg']):
                if R1['warn_armed']:
                    R1['warn_n'] += 1
                    R1['warn_armed'] = False
                    if float(c['k_warn']) > 0:
                        r -= float(c['k_warn'])
                R1['calm_t'] = 0.0
            elif tilt < float(c['edge_tilt_deg']) and roll < float(c['edge_roll_deg']):
                R1['calm_t'] += self.dt
                if R1['calm_t'] >= 0.5:
                    R1['warn_armed'] = True
            # ---- C: smooth commands
            tgt = np.asarray(self.episode.target, float).copy()
            qd = np.asarray(self.data.qvel[self.dof_idx], float).copy()
            if R1['tgt_prev'] is not None:
                rate = float(np.mean((tgt - R1['tgt_prev']) ** 2))
                acc = float(np.mean(((qd - R1['qd_prev']) / self.dt) ** 2))
                R1['rate_sq'] += rate
                R1['acc_sq'] += acc
                cs = 0.0
                if float(c['k_rate']) > 0:
                    cs += float(c['k_rate']) * min(float(c['smooth_max']), rate / float(c['rate_sc']) ** 2)
                if float(c['k_acc']) > 0:
                    cs += float(c['k_acc']) * min(float(c['smooth_max']), acc / float(c['acc_sc']) ** 2)
                r -= cs
                R1['smooth_cost'] += cs
            R1['tgt_prev'], R1['qd_prev'] = tgt, qd
            # ---- rug level
            if (term or trunc) and R1['rug']['on'] and c.get('rug_fixed') is None and not (self.P is not None and self.P.get('on')):
                self._rug_outcome(bool(trunc and not term))
            if 'imit' in info:
                n = max(R1['n'], 1)
                ru = R1['rug']
                info['imit'].update({'rug_on': ru['on'], 'rug_s': ru['s'], 'rug_lvl': self.rug_lvl, 'rug_solref': ru['solref'],
                                     'rug_margin_mm': 1000 * ru['margin'], 'cap_ss': R1['ss'],
                                     'cap_out_share': R1['cap_out'] / R1['ss'] if R1['ss'] else None, 'cap_cost': R1['cap_cost'] / n,
                                     'edge_cost': R1['edge_cost'] / n, 'warn_n': R1['warn_n'],
                                     'rate_rms': math.sqrt(R1['rate_sq'] / n), 'acc_rms': math.sqrt(R1['acc_sq'] / n),
                                     'smooth_cost': R1['smooth_cost'] / n})
            return obs, float(r), term, trunc, info

        def _rug_margin_now(self):
            G = self._ground_soles()
            return float(self.model.geom_margin[G[0]])

    return RunRampEnv131


def make_env(rank, seed, v_top=None):
    def _init():
        import speed as V
        import common132  # noqa: F401
        import common13  # noqa: F401
        import dual_env as DE
        from stable_baselines3.common.monitor import Monitor
        Env = env_class()
        e = Env(V.cfg_d('v113'), rsi=True, seed=seed)
        if v_top is not None:
            e.set_vtop(v_top)
        DE.install(e)
        DE.STATE['cfg'] = 'A'
        e.reset(seed=seed)
        return Monitor(e)
    return _init
