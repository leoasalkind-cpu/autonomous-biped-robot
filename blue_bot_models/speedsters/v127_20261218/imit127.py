#!/usr/bin/env python3
"""V127 environment (SIMULATION ONLY, 12-18 evening): recover from a wrong step. = V125/V126's env (speedsters/v125_20261217/imit125.py,
unchanged; actor observation unchanged, so the V124 Pi launcher runs it) plus, all OFF by default (defaults = exactly V126):

User 12-18 ~21:00: "think how we can make them learn what to do if they feel they are going to fall, so in reality if they make one
wrong step they don't go flying and can rebalance themselves ... focus on getting the physical robot to actually walk without falling
... give it nudges in random directions ... or other things".

  1) disturbances (pert_p = share of episodes that get them; first at pert_t0 s, then every pert_gap s), four kinds (pert_mix):
     push  - a shove: the torso's horizontal velocity jumps by up to push_v m/s in a random direction (any of 360 deg relative to the
             walking heading), plus a random roll / pitch rate kick of up to push_w rad/s;
     trip  - a toe catch / wrong step: a backward horizontal force of up to trip_bw body weights on the SWING foot for trip_s s;
     slip  - a slippery spot: floor + sole sliding friction x (1 - up to slip_drop) for slip_s s;
     sag   - one leg's servos go weak (bus / brown-out glitch): that leg's kp x (1 - up to sag_drop) for sag_s s.
     Strength = level x U(0.5, 1) of the maximum. The level adapts per environment (curriculum): a disturbance "survived" = no stop within
     pert_ok_s s; every lvl_win disturbances, level + lvl_step if >= lvl_up survived, - lvl_step if < lvl_down; kept in [lvl_min, lvl_max].
  2) recovery freedom: for rec_s s after a disturbance starts, the imitation terms pose, vel and contact (V120 weights 0.40 / 0.05 / 0.15)
     count only rec_imit of their weight, so a catch step is not punished for leaving the reference pose; balance costs, fall cost,
     impact cost and the Pi stops are unchanged.
  3) fric_mu_range [lo, hi]: per-episode sliding friction ~ U(lo, hi) with condim 4 and the friction study's torsion for that mu (V126
     used one fixed mu); overrides fric_mu.
  4) evaluation: pert_fixed = [[t_s, kind, strength 0-1, angle_deg or null], ...] replaces the random schedule (no level change).
Episode info adds: disturbances (n, survived, per kind), level, friction used."""
import math
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
V125 = HERE.parent / 'v125_20261217'
sys.path.insert(0, str(V125))
import imit125 as J5  # noqa: E402

J = J5.J            # imit124
I = J5.I            # imit120
FAMILY = J5.FAMILY
torsion_for_mu = J5.torsion_for_mu
KINDS = ('push', 'trip', 'slip', 'sag')

CFG_EXTRA = dict(fric_mu_range=None,
                 pert_p=0.0, pert_t0=[0.6, 2.5], pert_gap=[1.5, 3.0], pert_mix=[0.40, 0.25, 0.15, 0.20],
                 push_v=0.40, push_w=1.5, trip_bw=0.8, trip_s=[0.06, 0.12], slip_drop=0.85, slip_s=[0.10, 0.30],
                 sag_drop=0.75, sag_s=[0.10, 0.25],
                 lvl0=0.25, lvl_min=0.10, lvl_max=1.0, lvl_step=0.05, lvl_win=24, lvl_up=0.85, lvl_down=0.60, pert_ok_s=2.0,
                 rec_s=0.8, rec_imit=0.3, pert_fixed=None)
CFG = dict(J5.CFG, **CFG_EXTRA)
W = I.W


def env_class():
    Base = J5.env_class()

    class RunRampEnv127(Base):
        def __init__(self, config=None, v_tgt=None, rsi=True, seed=0):
            super().__init__(config, v_tgt=v_tgt, rsi=rsi, seed=seed)
            for k, v in CFG_EXTRA.items():
                self.c.setdefault(k, v)
            self._prng = np.random.default_rng(int(seed) + 127)
            self.lvl = float(self.c['lvl0'])
            self._tally = []
            if not hasattr(self, 'P'):
                self.P = None
            self._kp_ep = None
            self._mu_ep = getattr(self, '_mu_ep', None)

        # ------------------------------------------------------------- friction band
        def _apply_friction(self):
            rr = self.c.get('fric_mu_range')
            if rr is None:
                self._mu_ep = None if self.c.get('fric_mu') is None else float(self.c['fric_mu'])
                return super()._apply_friction()
            mu = float(self._prng.uniform(float(rr[0]), float(rr[1])))
            self._mu_ep = mu
            self.cfg.randomization.friction = (mu - 0.005, mu + 0.005)      # the base env draws column 0 from this at reset
            cd = self.c.get('fric_condim') or 4
            tors = torsion_for_mu(mu)
            for g in self._ground_soles():
                self.model.geom_condim[g] = int(cd)
                self.nominal['friction'][g, 1] = tors
                self.model.geom_friction[g, 1] = tors

        def set_cfg(self, d):
            out = super().set_cfg(d)
            self.lvl = float(np.clip(self.lvl, float(self.c['lvl_min']), float(self.c['lvl_max'])))
            return out

        # ------------------------------------------------------------- episode start
        def reset(self, *, seed=None, options=None):
            if not hasattr(self, 'lvl'):                                     # reset() called from the base constructor
                for k, v in CFG_EXTRA.items():
                    self.c.setdefault(k, v)
                self._prng, self.lvl, self._tally, self.P, self._kp_ep, self._mu_ep = np.random.default_rng(127), float(self.c['lvl0']), [], None, None, None
            if seed is not None:
                self._prng = np.random.default_rng(int(seed) + 127)
            if getattr(self, 'P', None) is not None:
                self._end_active()
            out = super().reset(seed=seed, options=options)
            self._kp_ep = np.array(self.servo.kp, dtype=float).copy()
            self._fr_ep = self.model.geom_friction[:, 0].copy()
            for b in self.foot_bodies:
                self.data.xfrc_applied[b, :] = 0.0
            c, r = self.c, self._prng
            P = {'on': False, 'next': None, 'queue': None, 'active': None, 'rec_until': -1.0, 'pending': [], 'n': 0, 'ok': 0,
                 'kind_n': {k: 0 for k in KINDS}, 'kind_ok': {k: 0 for k in KINDS}, 'first_t': None, 'rec_ticks': 0}
            if c.get('pert_fixed'):
                P['on'], P['queue'] = True, sorted([list(x) for x in c['pert_fixed']], key=lambda x: float(x[0]))
            elif r.uniform() < float(c['pert_p']):
                P['on'], P['next'] = True, float(r.uniform(*c['pert_t0']))
            self.P = P
            return out

        # ------------------------------------------------------------- disturbances
        def _end_active(self):
            A = self.P.get('active') if self.P else None
            if not A:
                return
            if A['kind'] == 'trip':
                self.data.xfrc_applied[A['body'], :] = 0.0
            elif A['kind'] == 'slip':
                for g in self._ground_soles():
                    self.model.geom_friction[g, 0] = A['fr0'][g]
            elif A['kind'] == 'sag':
                self.servo.kp[A['idx']] = A['kp0']
            self.P['active'] = None

        def _start(self, t, kind, s, angle_deg=None):
            c, r, d = self.c, self._prng, self.data
            P = self.P
            hd = float(self.command.heading_target)
            A = {'kind': kind, 't0': t, 'until': t, 's': s}
            if kind == 'push':
                ang = hd + (math.radians(float(angle_deg)) if angle_deg is not None else float(r.uniform(0.0, 2 * math.pi)))
                dv = s * float(c['push_v'])
                d.qvel[0] += dv * math.cos(ang)
                d.qvel[1] += dv * math.sin(ang)
                d.qvel[3:5] += s * float(c['push_w']) * r.uniform(-1.0, 1.0, 2)
                A['angle'] = math.degrees(ang - hd) % 360.0
            elif kind == 'trip':
                exp_on = I.nearest(self.X['stance'], self.phase()) > 0.5
                loads = np.abs(self.foot_forces())
                sw = [i for i in range(2) if not exp_on[i]]
                leg = sw[0] if len(sw) == 1 else int(np.argmin(loads))
                b = int(self.foot_bodies[leg])
                F = s * float(c['trip_bw']) * float(self.weight)
                d.xfrc_applied[b, 0:3] = [-F * math.cos(hd), -F * math.sin(hd), 0.0]
                d.xfrc_applied[b, 3:6] = 0.0
                A.update(body=b, until=t + float(np.mean(c['trip_s']) if P['queue'] is not None else r.uniform(*c['trip_s'])))
            elif kind == 'slip':
                gs = self._ground_soles()
                A['fr0'] = {g: float(self.model.geom_friction[g, 0]) for g in gs}
                f = max(0.05, 1.0 - s * float(c['slip_drop']))
                for g in gs:
                    self.model.geom_friction[g, 0] = A['fr0'][g] * f
                A['until'] = t + float(np.mean(c['slip_s']) if P['queue'] is not None else r.uniform(*c['slip_s']))
            elif kind == 'sag':
                leg = int(r.integers(2))
                idx = np.arange(4) + 4 * leg
                A['idx'], A['kp0'] = idx, np.array(self.servo.kp, dtype=float)[idx].copy()
                self.servo.kp[idx] = A['kp0'] * max(0.05, 1.0 - s * float(c['sag_drop']))
                A['until'] = t + float(np.mean(c['sag_s']) if P['queue'] is not None else r.uniform(*c['sag_s']))
            P['active'] = A if A['until'] > t else None
            P['pending'].append((t, kind))
            P['n'] += 1
            P['kind_n'][kind] += 1
            P['rec_until'] = t + float(c['rec_s'])
            if P['first_t'] is None:
                P['first_t'] = t

        def _outcome(self, ok):
            if self.c.get('pert_fixed'):
                return
            c = self.c
            self._tally.append(bool(ok))
            if len(self._tally) >= int(c['lvl_win']):
                rate = float(np.mean(self._tally))
                if rate >= float(c['lvl_up']):
                    self.lvl += float(c['lvl_step'])
                elif rate < float(c['lvl_down']):
                    self.lvl -= float(c['lvl_step'])
                self.lvl = float(np.clip(self.lvl, float(c['lvl_min']), float(c['lvl_max'])))
                self._tally = []

        # ------------------------------------------------------------- step
        def step(self, action):
            P, c = self.P, self.c
            t = self.t_now()
            if P['active'] is not None and t >= P['active']['until'] - 1e-9:
                self._end_active()
            if P['on'] and P['active'] is None:
                if P['queue'] is not None:
                    if P['queue'] and t >= float(P['queue'][0][0]) - 1e-9:
                        tq, kind, s, ang = P['queue'].pop(0)
                        self._start(t, str(kind), float(s), ang)
                elif P['next'] is not None and t >= P['next']:
                    kind = KINDS[int(self._prng.choice(4, p=np.asarray(c['pert_mix'], float) / float(np.sum(c['pert_mix']))))]
                    self._start(t, kind, self.lvl * float(self._prng.uniform(0.5, 1.0)))
                    P['next'] = t + float(self._prng.uniform(*c['pert_gap']))
            obs, r, term, trunc, info = super().step(action)
            t1 = self.t_now()
            if P['on'] and t1 <= P['rec_until'] and float(c['rec_imit']) < 1.0:
                d, X = self.data, self.X
                ph = self.phase()
                e_pose = float(np.sum((d.qpos[self.qpos_idx] - I.at(X['q'], ph)) ** 2))
                e_vel = float(np.sum((d.qvel[self.dof_idx] - I.at(X['qd'], ph)) ** 2))
                on = self.foot_forces() > 0.05 * self.weight
                exp_on = I.nearest(X['stance'], ph) > 0.5
                imit = W['pose'] * math.exp(-2.0 * e_pose) + W['vel'] * math.exp(-0.1 * e_vel) + W['contact'] * float(np.mean(on == exp_on))
                r += (float(c['rec_imit']) - 1.0) * imit
                P['rec_ticks'] += 1
            keep = []
            for (t0, kind) in P['pending']:
                if term:
                    self._outcome(False)
                elif t1 - t0 >= float(c['pert_ok_s']) or trunc:
                    P['ok'] += 1
                    P['kind_ok'][kind] += 1
                    self._outcome(True)
                else:
                    keep.append((t0, kind))
            P['pending'] = [] if (term or trunc) else keep
            if term or trunc:
                self._end_active()
            if 'imit' in info:
                info['imit'].update({'pert_on': bool(P['on']), 'pert_n': P['n'], 'pert_ok': P['ok'], 'pert_lvl': self.lvl,
                                     'pert_first_t': P['first_t'], 'mu_ep': self._mu_ep,
                                     **{f'pert_{k}_n': P['kind_n'][k] for k in KINDS}, **{f'pert_{k}_ok': P['kind_ok'][k] for k in KINDS}})
            return obs, float(r), term, trunc, info

    return RunRampEnv127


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
