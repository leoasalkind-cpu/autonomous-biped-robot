"""V65 turn / stop improvement loop, 12-13 night (SIMULATION ONLY, Mac). Shared environments.

Base = turn_90_v4 Pres4Env (one continuous MuJoCo state per episode, frozen PREFIX segments inside reset, the learner acts from its first
segment on; V17 stack, physical plan-anchored 20 deg heading watchdog, K3 finish, V15 stop latch with the hybrid handoff, every protective
stop of the Pi). Common changes for every V65 run:
  * 1.839 kg (converter on the V7 placement, as every current run)
  * prefix walker 'W' = V60.2 g1_2162k (the user's V64 hybrid: V60.2 walking + turn / stop networks); prefix stop = V17 S_hybrid_res
  * surfaces per episode: P_RUG simulated rug (randomised rug range, mu drawn per episode) / P_LEVEL friction 4-10 / rest V3's own grips;
    the surface is applied BEFORE the prefix walk
  * measured Pi servo bus (one controller, dual_env config A)
  * extra reward (learner segments only, ramp-free), x W (per run):
      forward pitch excess   robot-equivalent pitch (sim + 3.2 + CAL) above P_HI:  -k_hi x (p - P_HI)^2 per tick
      backward pitch         below P_LO:                                            -k_lo x (P_LO - p)^2 per tick
      foot dragging          a foot carrying < 5 % body weight with its lowest sole point within 4 mm of the floor / pile top, moving
                             > 5 cm/s horizontally:  -k_drag x mm dragged
TURN runs: TurnTrain = train4's TrainEnv (strict-success bonus) + direction fixed (+1 left / -1 right) + episode mix rest_turn / walk_turn
           (no learner walk-away: on the Pi the walker does that) + the changes above.
STOP runs: StopTrain = the learner is the STOP network (152 inputs = env obs without the 4 turn features, wrapped outside): every walking
           part is the frozen V60.2 walker, the learner acts from each Stop_and_Stand request (any gait phase) through braking, the hybrid
           handoff and the hold; episode = stop after 3-12 s, then (p_restart) a soft restart, walk 2.6-6 s and a second stop."""
import copy
import json
import math
import os
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
EXP = HERE.parent
T4 = EXP / 'turn_models/turn_90_v4/t4'
for p in (str(T4), str(EXP / 'turn_models/turn_90_v3/t3'), str(EXP / 'friction_v50_20261212'), str(EXP / 'dual_controller_20261211')):
    if p not in sys.path:
        sys.path.insert(0, p)
import common4 as C4  # noqa: E402
C4.PROFILES.setdefault('LATE_SLOW', {'kind': 'late', 'T1': 10.0, 'T2': 8.0, 'slow_deg': 25.0})   # 65 deg in 10 s, last 25 deg over 8 s (Pi turn.py 'late')
C4.PROFILES.setdefault('MJ18', {'kind': 'minjerk', 'T': 18.0})
C4.PROFILES.setdefault('LATE_SLOW2', {'kind': 'late', 'T1': 14.0, 'T2': 10.0, 'slow_deg': 25.0})
C4.PROFILES.setdefault('LATE_SLOW3', {'kind': 'late', 'T1': 12.0, 'T2': 12.0, 'slow_deg': 35.0})
C4.PROFILES.setdefault('MJ24', {'kind': 'minjerk', 'T': 24.0})
C4.PROFILES.setdefault('LATE_SLOW4', {'kind': 'late', 'T1': 18.0, 'T2': 12.0, 'slow_deg': 25.0})   # 30 s
C4.PROFILES.setdefault('LATE_SLOW5', {'kind': 'late', 'T1': 16.0, 'T2': 14.0, 'slow_deg': 35.0})   # 30 s
C4.PROFILES.setdefault('LATE_SLOW6', {'kind': 'late', 'T1': 22.0, 'T2': 14.0, 'slow_deg': 25.0})   # 36 s

RUNS = Path(os.environ.get('V65_RUNS', str(HERE / 'runs')))
V60_2 = str(EXP / 'pitch_v60_20261212/runs/v60_2_pitch_8_13/checkpoints/g1_2162k.zip')
V3_TURN = C4.V3_ZIP                                   # deployed turn network (session bundles, LATE)
S17 = C4.S_ZIP                                        # deployed stop network (V17 S_hybrid_res 3500k)
CAL = 2.6                                             # robot-equivalent pitch offset (V63: V60.2's sim walking pitch -> its physical ~10 deg)
LEVELS = (4, 6, 8, 10)
STOP_REWARD = {'w_slip': 0.8, 'slip_free_mmps': 1.0, 'slip_full_mmps': 15.0, 'w_speed': 1.0, 'speed_full': 0.015}
DEFAULT_EXTRA = {'P_HI': 12.0, 'k_hi': 0.2, 'P_LO': 4.0, 'k_lo': 0.2, 'k_drag': 0.5, 'drag_mm_floor': 4.0, 'drag_v': 0.05}


def cfg_d(stop_reward=None):
    cfg = C4.C17.load_config(C4.CFG17)
    d = C4.C17.cfg_d_turn(cfg)
    d['robust']['v10']['s15']['reward'].update(stop_reward or STOP_REWARD)
    return d


def pitch_est(e):
    g = e.gravity_robot()
    p = math.degrees(math.atan2(g[0], -g[2])) + 3.2 + CAL
    r = math.degrees(math.atan2(-g[1], -g[2]))
    return p, r


def _mixins(conf, rank, seed):
    import v50 as V5
    L = V5.L
    P_RUG, P_LEVEL = float(conf.get('p_rug', 0.5)), float(conf.get('p_level', 0.25))
    LV = tuple(int(v) for v in conf.get('levels', LEVELS))                 # friction-study levels drawn for the P_LEVEL share
    X = dict(DEFAULT_EXTRA, **(conf.get('extra') or {}))
    W = float(conf.get('w_extra', 1.0))

    def rug_spec(rng):
        r = L.ranges()['rug']
        u = lambda v: float(rng.uniform(v[0], v[1])) if isinstance(v, (list, tuple)) else float(v)  # noqa: E731
        return L.S.spec('rug', (r['mu'][0], r['mu'][1]), int(r['condim']), u(r['torsion']), u(r['solref_t']), u(r['solimp_w']), u(r['margin']))

    class Mix:
        """surface / extra-reward machinery shared by TurnTrain and StopTrain (mixed in before Pres4Env)"""

        def _surface(self):
            fk = getattr(self, 'force_kind', None)
            if fk == 'rug':
                return 'rug', rug_spec(self.srng)
            if fk == 'orig':
                return 'orig', None
            if fk is not None:
                return int(fk), V5.level(int(fk))
            u = self.srng.uniform()
            if u < P_RUG:
                return 'rug', rug_spec(self.srng)
            if u < P_RUG + P_LEVEL:
                lv = int(LV[int(self.srng.integers(len(LV)))])
                return lv, V5.level(lv)
            return 'orig', None

        def _restore(self):
            e = self.env
            if not hasattr(self, '_nom'):
                G = L.S.geoms(e)
                self._nom = {'G': G, 'condim': e.model.geom_condim[G].copy(), 'solref': e.model.geom_solref[G].copy(), 'solimp': e.model.geom_solimp[G].copy(),
                             'margin': float(e.model.geom_margin[G[0]]), 'tors': e.model.geom_friction[G, 1].copy(), 'nom_tors': e.nominal['friction'][G, 1].copy()}
            N = self._nom
            e.model.geom_condim[N['G']] = N['condim']
            e.model.geom_solref[N['G']] = N['solref']
            e.model.geom_solimp[N['G']] = N['solimp']
            e.model.geom_margin[N['G'][0]] = N['margin']
            e.model.geom_friction[N['G'], 1] = N['tors']
            e.nominal['friction'][N['G'], 1] = N['nom_tors']

        def _apply_mu(self):
            sp = self._sp
            if sp is None:
                return
            e = self.env
            mu = float(self.srng.uniform(sp['mu'][0], sp['mu'][1]))
            for g in L.S.geoms(e):
                e.model.geom_friction[g, 0] = mu
            self._mu = mu

        def _pre_reset(self):
            if not hasattr(self, 'srng'):
                self.srng = np.random.default_rng(seed + 7919 * (rank + 1))
            self.lvl, self._sp = self._surface()
            self._restore()
            if self._sp is not None:
                L.S.apply_surface(self.env, self._sp)
            self.Q65 = {'c_hi': 0.0, 'c_lo': 0.0, 'c_drag': 0.0, 'drag_mm': 0.0, 'p_max': -90.0, 'p_min': 90.0, 'n': 0, 'prev': None}

        def _extra(self):
            e = self.env
            p, _ = pitch_est(e)
            Q = self.Q65
            Q['n'] += 1
            Q['p_max'] = max(Q['p_max'], p)
            Q['p_min'] = min(Q['p_min'], p)
            c = 0.0
            if p > X['P_HI']:
                v = -X['k_hi'] * (p - X['P_HI']) ** 2
                Q['c_hi'] += v
                c += v
            if p < X['P_LO']:
                v = -X['k_lo'] * (X['P_LO'] - p) ** 2
                Q['c_lo'] += v
                c += v
            try:
                loads = e.foot_forces() / max(float(e.weight), 1e-6)
                pts, _ = e.soles()
                mg = float(e.model.geom_margin[L.S.geoms(e)[0]])
                xy = np.array([[float(pts[f][0]), float(pts[f][1])] for f in (0, 1)])
                if Q['prev'] is not None:
                    for f in (0, 1):
                        z = 1000.0 * (float(pts[f][2]) - mg)
                        sp_ = float(np.linalg.norm(xy[f] - Q['prev'][f])) / 0.02
                        if loads[f] < 0.05 and z < X['drag_mm_floor'] and sp_ > X['drag_v']:
                            mm = 1000.0 * sp_ * 0.02
                            Q['drag_mm'] += mm
                            v = -X['k_drag'] * mm
                            Q['c_drag'] += v
                            c += v
                Q['prev'] = xy
            except Exception:                                              # noqa: BLE001
                pass
            return W * c

        def _install_bus(self):
            import dual_env as DE
            DE.install(self.env)
            DE.STATE['cfg'] = 'A'
    return Mix


def make_turn_env(conf, rank, seed):
    def _init():
        import torch as th
        th.set_num_threads(1)
        import v50 as V5
        V5.L.C3.install_1839()
        C4.W_CLR_ZIP = conf.get('prefix_walker', V60_2)                   # prefix walker = V60.2
        from env4 import Pres4Env
        from stable_baselines3.common.monitor import Monitor
        Mix = _mixins(conf, rank, seed)
        sign = float(conf.get('direction') or 0.0)                       # +1 left only / -1 right only / 0 = both (the drawn sign)

        class TurnTrain(Mix, Pres4Env):
            def _judge17(self, stop):
                res = super()._judge17(stop)
                return dict(res, success=bool(res['success'] and res['strict_hold_success']))

            def _draw_train_seq(self):
                kind, seq = super()._draw_train_seq()
                for s in seq:
                    if s['kind'] == 'turn' and sign != 0.0:
                        s['angle'] = sign * abs(float(s['angle']))
                return kind, seq

            def reset(self, *a, **k):
                self._pre_reset()
                return super().reset(*a, **k)

            def _run_prefix(self, obs):
                self._apply_mu()
                return super()._run_prefix(obs)

            def step(self, action):
                obs, r, term, trunc, info = super().step(action)
                seg = self.seq[self.si] if self.si < len(self.seq) else {}
                if seg.get('learner', True):
                    r = float(r) + self._extra()
                if term or trunc:
                    info = dict(info)
                    info['v65'] = {k: v for k, v in self.Q65.items() if k != 'prev'} | {'surface': str(self.lvl), 'mu': getattr(self, '_mu', None), 'kind': self.ep_kind}
                return obs, r, term, trunc, info
        e = TurnTrain(cfg_d(conf.get('stop_reward')), C4.K3['fin'], C4.K1_STOP, profile=conf['profile'], v_turn=conf['v_turn'], plan_watchdog=True,
                      train_overrides=copy.deepcopy(conf['train_overrides']), rew4=dict(conf['rew4']), train_spec=copy.deepcopy(conf['train_spec']))
        e.rank = rank
        e._install_bus()
        C4.C17.push_state(e)
        env = Monitor(e)
        env.reset(seed=seed + rank)
        return env
    return _init


def make_stop_env(conf, rank, seed):
    def _init():
        import gymnasium as gym
        import torch as th
        th.set_num_threads(1)
        import v50 as V5
        V5.L.C3.install_1839()
        pw = conf.get('prefix_walkers')                                   # several walkers: one per env rank (cycle 6: V60.2 + V63.1)
        C4.W_CLR_ZIP = pw[rank % len(pw)] if pw else conf.get('prefix_walker', V60_2)
        import env4 as E4
        from env4 import Pres4Env
        from stable_baselines3.common.monitor import Monitor
        Mix = _mixins(conf, rank, seed)
        spec = conf.get('stop_spec') or {}

        class StopTrain(Mix, Pres4Env):
            def _draw_train_seq(self):
                if self._erng is None:
                    self._erng = np.random.default_rng([int(getattr(self, 'rank', 0)), 6565])
                r = self._erng
                self._ecount += 1
                t1 = spec.get('t_stop', [3.0, 12.0])
                seq = [{'kind': 'walkstop', 'v': C4.V_PRIMARY, 't_stop': float(r.uniform(*t1)), 'hold': float(r.uniform(2.0, 4.0)), 'walk_drv': 'W',
                        'stop_drv': 'L', 'learner': True}]
                if r.uniform() < float(spec.get('p_restart', 0.5)):
                    t2 = spec.get('t_stop2', [2.6, 6.0])
                    seq.append({'kind': 'walkstop', 'v': C4.V_PRIMARY, 't_stop': float(r.uniform(*t2)), 'hold': float(r.uniform(2.0, 4.0)), 'heading': 'keep',
                                'walk_drv': 'W', 'stop_drv': 'L', 'learner': True})
                return 'stop', seq

            def reset(self, *a, **k):
                self._pre_reset()
                return super().reset(*a, **k)

            def _frozen_walk(self, obs):
                """frozen V60.2 walker until the current segment's Stop_and_Stand request (or the episode ends)"""
                info = {}
                while self.req_t is None:
                    a = self._frozen_pol('W').predict(self.view(obs, 'walker')[None], deterministic=True)[0][0]
                    obs, r, term, trunc, info = Pres4Env.step(self, a)
                    if term or trunc:
                        return obs, True, info
                return obs, False, info

            def _run_prefix(self, obs):
                self._apply_mu()
                obs, done, _ = self._frozen_walk(obs)
                if done:
                    self.prefix_failed = {'stop': 'walk'}
                    return self.reset(seed=None)[0]                        # a walking fall before the learner acts: new episode
                return obs

            def step(self, action):
                obs, r, term, trunc, info = Pres4Env.step(self, action)
                r = float(r) + self._extra()
                if not (term or trunc) and self.req_t is None:            # restarted into the next walk: frozen walker until its request
                    obs, done, info2 = self._frozen_walk(obs)
                    if done:                                              # a fall while the frozen walker acted: not the learner's doing
                        info, trunc, term = info2, True, False
                if term or trunc:
                    info = dict(info)
                    info['v65'] = {k: v for k, v in self.Q65.items() if k != 'prev'} | {'surface': str(self.lvl), 'mu': getattr(self, '_mu', None), 'kind': 'stop'}
                return obs, r, term, trunc, info

        class StopView(gym.ObservationWrapper):
            def __init__(self, env):
                super().__init__(env)
                lo, hi = env.observation_space.low, env.observation_space.high
                self.observation_space = gym.spaces.Box(np.delete(lo, E4.TURN_FEATS), np.delete(hi, E4.TURN_FEATS), dtype=env.observation_space.dtype)

            def observation(self, obs):
                return np.delete(obs, E4.TURN_FEATS)
        e = StopTrain(cfg_d(conf.get('stop_reward')), C4.K3['fin'], C4.K1_STOP, profile=conf.get('profile', 'LATE'), v_turn=conf.get('v_turn', 0.015),
                      plan_watchdog=True, train_overrides=copy.deepcopy(conf.get('train_overrides') or {'reward': {}, 'train': {'p_90': 1.0, 'p_noturn': 0.0, 'angle_deg': [90.0, 90.0]}}),
                      rew4=dict(conf.get('rew4') or {}), train_spec={'p': {'stop': 1.0}})
        e.rank = rank
        e._install_bus()
        C4.C17.push_state(e)
        env = Monitor(StopView(e))
        env.reset(seed=seed + rank)
        return env
    return _init


def make_env(conf, rank, seed):
    return (make_stop_env if conf['kind'] == 'stop' else make_turn_env)(conf, rank, seed)
