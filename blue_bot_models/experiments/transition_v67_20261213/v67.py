"""V67 transition training environments, 12-13 afternoon (SIMULATION ONLY, Mac). Built on loco_v65_20261213/v65.py (Pres4Env: one continuous
MuJoCo state per episode, frozen PREFIX segments, the learner acts from its first segment on; V17 stack, plan-anchored 20 deg heading watchdog,
K3 finish, V15 stop latch + V17 hybrid handoff, every protective stop of the Pi; 1.839 kg; measured Pi servo bus config A).

Changes for V67 (user brief 12-13 ~14:50, after two physical V60.2 + L1490 rug attempts):
  * PITCH SHAPING per movement phase (pmap_v67: sim -> robot pitch map per phase, smooth phase targets, quadratic-quartic band penalty with a
    steep out-of-band term, predictive / boundary / rate / acceleration / settling terms) on every LEARNER tick. Replaces the V65 extra terms.
  * foot dragging (light-load foot sliding near the floor) and loaded-foot slip penalties kept from V65 (k_drag, k_slip).
  * hardware randomisation widened to the latest measurements: servo dead time 40-90 ms (measured 70-90 ms incl. feedback age ~32 ms on
    the Pi bus model), servo strength 0.85-1.10 (battery sag), the existing kp / kd / backlash / armature / friction-loss / mass / bus-jitter
    draws unchanged; rug contact drawn per episode (V65 rug_spec + mu); P_RUG / P_LEVEL per run.
  * the stop network's hold authority k_post (bundle controller.json handoff.k_post; deployed 0.15) per run.
STOP runs (V67.1): learner = the stop network from each Stop_and_Stand request (random gait phase, walk 3-15 s, optional torso pitch push in
  the last second of walking for varied initial pitch / pitch rate) through braking, handoff and holds of 0.5-6 s; then (p_restart) a frozen
  V60.2 restart and a second stop, or (p_turn) a frozen turn network (L1490) turn whose result does not reward the stop learner; readiness
  bonus at the end of every hold (posture at the next command: 6 deg and still).
TURN runs (V67.2): learner = the turn network from the turn command through its own brake and hold; direction balanced (alternating);
  prefix = frozen V60.2 walk + frozen stop (V17 or a V67.1 network) + hold 0.5-4 s with an optional torso pitch push during the hold
  (standing pitch spread ~3-13 deg robot-equivalent); optional second consecutive turn from the first turn's standing state.
COMBINED runs (V67.3): the same two learners with longer sequences (walk 8-15 s, stops, turns both ways, restarts) and the other network frozen
  at its V67.1 / V67.2 best; a sequence-completion bonus at the end of an episode without any protective stop."""
import copy
import math
import os
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
EXP = HERE.parent
sys.path.insert(0, str(EXP / 'loco_v65_20261213'))
import v65 as V65  # noqa: E402
import pmap_v67 as PM  # noqa: E402

C4 = V65.C4
RUNS = Path(os.environ.get('V67_RUNS', str(HERE / 'runs')))
V60_2 = V65.V60_2
S17 = V65.S17
L1490 = str(EXP / 'loco_v65_20261213/runs/c4_L_noshape_slow30/checkpoints/ckpt_1490k.zip')
CAL = V65.CAL
DEAD_MS = [40.0, 90.0]
SERVO_STRENGTH = [0.85, 1.10]


def cfg_d(stop_reward=None):
    d = V65.cfg_d(stop_reward)
    d['robust']['dead_ms'] = list(DEAD_MS)
    d['robust']['hardware_model']['content']['servo']['servo_strength'] = list(SERVO_STRENGTH)
    return d


def stop_cfg(conf):
    """the handoff block (C4.K1_STOP) with this run's k_post"""
    st = copy.deepcopy(C4.K1_STOP)
    st['k_post'] = float(conf.get('k_post', st['k_post']))
    return st


def _mix67(conf, rank, seed):
    Base = V65._mixins(dict(conf, w_extra=0.0), rank, seed)          # surfaces / bus from V65; V65 extra terms OFF
    SH = dict(conf.get('shaping') or {})
    WS = float(conf.get('w_shape', 1.0))
    K_DRAG, K_SLIP = float(conf.get('k_drag', 0.05)), float(conf.get('k_slip', 0.02))

    class Mix(Base):
        def _pre_reset(self):
            super()._pre_reset()
            self.sh = PM.Shaper(SH, WS)
            self.Q67 = {'p_prev': None, 'r_prev': None, 'rate': 0.0, 'rrate': 0.0, 'p_req': None, 'si_req': None, 'drag_mm': 0.0, 'slip': 0.0,
                        'fprev': None, 'p_max': -90.0, 'p_min': 90.0, 'ready': [], 'push': None, 'last': None}

        def _phase(self):
            seq, si = self.seq, self.si
            seg = seq[si] if si < len(seq) else seq[-1]
            ts = float(self.env.episode.t)
            if seg['kind'] == 'walkstop':
                if self.req_t is None:
                    return ('restart' if (si > 0 and ts < 3.0) else 'walk'), ts
                return ('stand' if self.standing else 'brake'), ts
            if self.req_t is None:
                return ('turn_init' if ts < 3.0 else 'turn'), ts
            return ('turn_stand' if self.standing else 'turn_brake'), ts

        def _pitch67(self):
            """(robot-equivalent pitch incl. the phase map, phase, segment time, filtered pitch rate, roll rate)"""
            p_raw, roll = V65.pitch_est(self.env)
            ph, ts = self._phase()
            p = p_raw + PM.offset(ph, ts, self.req_t)
            Q = self.Q67
            if Q['p_prev'] is not None:
                Q['rate'] = 0.5 * Q['rate'] + 0.5 * (p - Q['p_prev']) / 0.02
                Q['rrate'] = 0.5 * Q['rrate'] + 0.5 * (roll - Q['r_prev']) / 0.02
            Q['p_prev'], Q['r_prev'] = p, roll
            if self.req_t is not None and Q['si_req'] != self.si:
                Q['p_req'], Q['si_req'] = p, self.si
            Q['p_max'], Q['p_min'] = max(Q['p_max'], p), min(Q['p_min'], p)
            return p, ph, ts

        def _extra(self):
            p, ph, ts = self._pitch67()
            Q = self.Q67
            c = self.sh.tick(p, Q['rate'], Q['rrate'], ph, ts, self.req_t, Q['p_req'] if self.req_t is not None else None)
            Q['last'] = (p, Q['rate'], ph)
            e = self.env
            try:                                                           # dragging (light-load foot sliding near the floor) and loaded-foot slip
                loads = e.foot_forces() / max(float(e.weight), 1e-6)
                pts, _ = e.soles()
                mg = float(e.model.geom_margin[self._gid()])
                xy = np.array([[float(pts[f][0]), float(pts[f][1])] for f in (0, 1)])
                if Q['fprev'] is not None:
                    for f in (0, 1):
                        z = 1000.0 * (float(pts[f][2]) - mg)
                        sp_ = float(np.linalg.norm(xy[f] - Q['fprev'][f])) / 0.02
                        if loads[f] < 0.05 and z < 4.0 and sp_ > 0.05:
                            mm = 1000.0 * sp_ * 0.02
                            Q['drag_mm'] += mm
                            c -= K_DRAG * mm
                        elif loads[f] > 0.5 and sp_ > 0.01:
                            Q['slip'] += 1000.0 * sp_ * 0.02
                            c -= K_SLIP * 1000.0 * sp_ * 0.02
                Q['fprev'] = xy
            except Exception:                                              # noqa: BLE001
                pass
            return c

        def _gid(self):
            if not hasattr(self, '_gid0'):
                import surf
                self._gid0 = surf.geoms(self.env)[0]
            return self._gid0

        def _push(self, tau_nm, n_ticks):
            """torso pitch torque pulse (world y axis) for n_ticks policy ticks: varied initial pitch / pitch rate"""
            self.Q67['push'] = [float(tau_nm), int(n_ticks)]

        def _apply_push(self):
            P = self.Q67.get('push')
            e = self.env
            if P and P[1] > 0:
                yaw = float(e.yaw())
                e.data.xfrc_applied[1, 3:6] = [-math.sin(yaw) * P[0], math.cos(yaw) * P[0], 0.0]
                P[1] -= 1
            elif P is not None:
                e.data.xfrc_applied[1, 3:6] = 0.0
                self.Q67['push'] = None

        def _info67(self):
            A = self.sh.acc
            Q = self.Q67
            return {'p_max': Q['p_max'], 'p_min': Q['p_min'], 'in_band': A['in_band_ticks'] / max(1, A['ticks']), 'out': A['out_ticks'] / max(1, A['ticks']),
                    'stand_in': A['stand_in'] / max(1, A['stand_ticks']) if A['stand_ticks'] else None, 'ready': float(np.mean(Q['ready'])) if Q['ready'] else None,
                    'c_band': A['band'], 'c_out': A['out'], 'c_pred': A['pred'], 'c_rate': A['rate'], 'drag_mm': Q['drag_mm'], 'surface': str(self.lvl)}
    return Mix


def _draw_push(rng, conf):
    """(torque N m, ticks) or None: p_push share of episodes; sign random; magnitude in conf['push_nm']"""
    if rng.uniform() >= float(conf.get('p_push', 0.0)):
        return None
    lo, hi = conf.get('push_nm', [0.15, 0.6])
    return float(rng.choice([-1.0, 1.0]) * rng.uniform(lo, hi)), int(rng.integers(5, 16))


def make_stop_env(conf, rank, seed):
    def _init():
        import gymnasium as gym
        import torch as th
        th.set_num_threads(1)
        import v50 as V5
        V5.L.C3.install_1839()
        C4.W_CLR_ZIP = conf.get('prefix_walker', V60_2)
        C4.S_ZIP = conf.get('parent_zip', S17)                            # (frozen 'S17' driver = unused in stop runs)
        T_FROZEN = conf.get('frozen_turn', L1490)
        import env4 as E4
        from env4 import Pres4Env
        from stable_baselines3.common.monitor import Monitor
        Mix = _mix67(conf, rank, seed)
        spec = conf.get('stop_spec') or {}
        R_READY, R_SEQ = float(conf.get('r_ready', 20.0)), float(conf.get('r_seq', 0.0))

        class StopTrain(Mix, Pres4Env):
            def _draw_train_seq(self):
                if self._erng is None:
                    self._erng = np.random.default_rng([int(getattr(self, 'rank', 0)), 6767, int(seed)])
                r = self._erng
                self._ecount += 1
                hold = spec.get('hold', [0.5, 6.0])
                t1 = spec.get('t_stop', [3.0, 15.0])
                seq = [{'kind': 'walkstop', 'v': C4.V_PRIMARY, 't_stop': float(r.uniform(*t1)), 'hold': float(r.uniform(*hold)), 'learner': True}]
                for _ in range(int(spec.get('max_extra', 1))):
                    u = r.uniform()
                    if u < float(spec.get('p_turn', 0.25)):
                        sg = 1.0 if r.uniform() < 0.5 else -1.0
                        seq.append({'kind': 'turn', 'angle': sg * 90.0, 't_cmd': 0.0, 'hold': float(r.uniform(*hold)), 'frozen_turn': True})
                        if r.uniform() < float(spec.get('p_stop_after_turn', 0.5)):
                            seq.append({'kind': 'walkstop', 'v': C4.V_PRIMARY, 't_stop': float(r.uniform(*spec.get('t_stop2', [3.0, 8.0]))),
                                        'hold': float(r.uniform(*hold)), 'heading': 'final', 'learner': True})
                    elif u < float(spec.get('p_turn', 0.25)) + float(spec.get('p_restart', 0.5)):
                        seq.append({'kind': 'walkstop', 'v': C4.V_PRIMARY, 't_stop': float(r.uniform(*spec.get('t_stop2', [3.0, 8.0]))),
                                    'hold': float(r.uniform(*hold)), 'heading': 'keep', 'learner': True})
                self._push_plan = [(_draw_push(r, conf), float(r.uniform(0.2, 1.0))) for _ in seq]
                return 'stop', seq

            def reset(self, *a, **k):
                self._pre_reset()
                return super().reset(*a, **k)

            def _frozen_drv(self):
                seg = self.seq[self.si]
                if seg['kind'] == 'turn':
                    return 'T'
                return 'W' if self.req_t is None else None              # None = the learner (Stop_and_Stand from the request on)

            def _frozen_pol(self, name):
                if name == 'T' and 'T' not in self._frozen:
                    from stable_baselines3 import PPO
                    self._frozen['T'] = PPO.load(T_FROZEN, device='cpu')
                return super()._frozen_pol(name)

            def _frozen_run(self, obs):
                """frozen V60.2 walker until the current segment's stop request; frozen turn network through a whole turn segment"""
                info = {}
                while True:
                    d = self._frozen_drv()
                    if d is None:
                        return obs, False, info
                    seg = self.seq[self.si]
                    pp = self._push_plan[self.si] if self.si < len(self._push_plan) else (None, 0.0)
                    if d == 'W' and pp[0] is not None and seg['kind'] == 'walkstop' and self.Q67.get('push') is None and not getattr(self, '_pushed', {}).get(self.si):
                        if float(self.env.episode.t) >= float(seg['t_stop']) - pp[1]:
                            self._push(*pp[0])
                            self._pushed[self.si] = True
                    self._apply_push()
                    kind = 'walker' if d == 'W' else 'turn'
                    a = self._frozen_pol(d).predict(self.view(obs, kind)[None], deterministic=True)[0][0]
                    si0 = self.si
                    obs, r, term, trunc, info = Pres4Env.step(self, a)
                    if term or trunc:
                        return obs, True, info
                    self._pitch67()
                    del si0
                    self.sh.prev_rate = None

            def _run_prefix(self, obs):
                self._apply_mu()
                self._pushed = {}
                obs, done, _ = self._frozen_run(obs)
                if done:
                    self.prefix_failed = {'stop': 'walk'}
                    return self.reset(seed=None)[0]
                return obs

            def step(self, action):
                self._apply_push()
                si0 = self.si
                obs, r, term, trunc, info = Pres4Env.step(self, action)
                r = float(r) + self._extra()
                if self.si != si0 or term or trunc:                      # a learner hold ended: readiness of the posture at the next command
                    if self.Q67['last'] is not None and self.Q67['last'][2] == 'stand':
                        rd = PM.readiness(self.Q67['last'][0], self.Q67['last'][1])
                        self.Q67['ready'].append(rd)
                        if not term:
                            r += R_READY * rd
                if not (term or trunc) and self._frozen_drv() is not None:
                    obs, done, info2 = self._frozen_run(obs)
                    if done:
                        info, trunc, term = info2, True, False            # the frozen part fell / ended: not the learner's doing
                if term or trunc:
                    info = dict(info)
                    S4 = info.get('seq4') or {}
                    if R_SEQ and not term and S4 and S4.get('completed_segs') == S4.get('n_segs'):
                        r += R_SEQ
                    info['v67'] = self._info67() | {'kind': 'stop'}
                return obs, r, term, trunc, info

        class StopView(gym.ObservationWrapper):
            def __init__(self, env):
                super().__init__(env)
                lo, hi = env.observation_space.low, env.observation_space.high
                self.observation_space = gym.spaces.Box(np.delete(lo, E4.TURN_FEATS), np.delete(hi, E4.TURN_FEATS), dtype=env.observation_space.dtype)

            def observation(self, obs):
                return np.delete(obs, E4.TURN_FEATS)
        e = StopTrain(cfg_d(conf.get('stop_reward')), C4.K3['fin'], stop_cfg(conf), profile=conf.get('profile', 'LATE_SLOW4'), v_turn=conf.get('v_turn', 0.025),
                      plan_watchdog=True, train_overrides=copy.deepcopy(conf.get('train_overrides') or {'reward': {}, 'train': {'p_90': 1.0, 'p_noturn': 0.0, 'angle_deg': [90.0, 90.0]}}),
                      rew4=(dict(conf['rew4']) if conf.get('rew4') else None), train_spec={'p': {'stop': 1.0}})
        e.rank = rank
        e._install_bus()
        C4.C17.push_state(e)
        env = Monitor(StopView(e))
        env.reset(seed=seed + rank)
        return env
    return _init


def make_turn_env(conf, rank, seed):
    def _init():
        import torch as th
        th.set_num_threads(1)
        import v50 as V5
        V5.L.C3.install_1839()
        C4.W_CLR_ZIP = conf.get('prefix_walker', V60_2)
        C4.S_ZIP = conf.get('prefix_stop', S17)                           # frozen prefix stop network ('S17' driver)
        from env4 import Pres4Env
        from stable_baselines3.common.monitor import Monitor
        Mix = _mix67(conf, rank, seed)
        spec = conf.get('turn_spec') or {}
        R_SEQ = float(conf.get('r_seq', 0.0))

        class TurnTrain(Mix, Pres4Env):
            def _judge17(self, stop):
                res = super()._judge17(stop)
                return dict(res, success=bool(res['success'] and res['strict_hold_success']))

            def _draw_train_seq(self):
                if self._erng is None:
                    self._erng = np.random.default_rng([int(getattr(self, 'rank', 0)), 6768, int(seed)])
                r = self._erng
                self._ecount += 1
                sg = 1.0 if (self._ecount + int(getattr(self, 'rank', 0))) % 2 == 0 else -1.0
                hold = spec.get('hold', [0.5, 4.0])
                prefix = {'kind': 'walkstop', 'v': C4.V_PRIMARY, 't_stop': float(r.uniform(*spec.get('t_walk', [3.0, 10.0]))), 'hold': float(r.uniform(*hold)),
                          'walk_drv': 'W', 'stop_drv': 'S17', 'learner': False}
                seq = [prefix, {'kind': 'turn', 'angle': sg * 90.0, 't_cmd': 0.0, 'hold': float(r.uniform(*spec.get('hold_after', [1.5, 4.0]))), 'learner': True}]
                if r.uniform() < float(spec.get('p_second_turn', 0.0)):
                    sg2 = -sg if r.uniform() < 0.7 else sg
                    seq.append({'kind': 'turn', 'angle': sg2 * 90.0, 't_cmd': 0.0, 'hold': float(r.uniform(*spec.get('hold_after', [1.5, 4.0]))), 'learner': True})
                self._push_hold = _draw_push(r, conf)
                self._push_at = float(r.uniform(0.0, 0.6))
                return 'rest_turn', seq

            def reset(self, *a, **k):
                self._pre_reset()
                return super().reset(*a, **k)

            def _run_prefix(self, obs):
                self._apply_mu()
                pushed = False
                while not self.seq[self.si].get('learner', True):
                    drv = self.driver()
                    kind = 'walker' if drv == 'W' else 'stop'
                    if (not pushed and self._push_hold is not None and self.standing and self.req_t is not None
                            and float(self.env.episode.t) >= float(self.req_t) + 0.0 and self._seg_hold_left() <= self._push_at + 0.4):
                        self._push(*self._push_hold)
                        pushed = True
                    self._apply_push()
                    a = self._frozen_pol(drv).predict(self.view(obs, kind)[None], deterministic=True)[0][0]
                    obs, r, term, trunc, info = self.step(a, prefix=True)
                    if term:
                        self.prefix_failed = self.segs[-1] if self.segs else {'stop': 'prefix'}
                        return self.reset(seed=None)[0]
                    if trunc:
                        return obs
                return obs

            def _seg_hold_left(self):
                """seconds left in the current segment's standing hold (V15 episode end = standing time + hold); large if unknown"""
                st = getattr(self, 'm15', {}).get('standing_t') if isinstance(getattr(self, 'm15', None), dict) else None
                if st is None:
                    return 99.0
                return float(st) + float(self.seq[self.si]['hold']) - float(self.env.episode.t)

            def step(self, action, prefix=False):
                if not prefix:
                    self._apply_push()
                obs, r, term, trunc, info = super().step(action)
                seg = self.seq[self.si] if self.si < len(self.seq) else {}
                if prefix:
                    self._pitch67()
                elif seg.get('learner', True):
                    r = float(r) + self._extra()
                if term or trunc:
                    info = dict(info)
                    S4 = info.get('seq4') or {}
                    if R_SEQ and not term and S4 and S4.get('completed_segs') == S4.get('n_segs'):
                        r += R_SEQ
                    info['v67'] = self._info67() | {'kind': self.ep_kind}
                return obs, r, term, trunc, info
        e = TurnTrain(cfg_d(conf.get('stop_reward')), C4.K3['fin'], stop_cfg(conf), profile=conf['profile'], v_turn=conf['v_turn'], plan_watchdog=True,
                      train_overrides=copy.deepcopy(conf['train_overrides']), rew4=dict(conf['rew4']), train_spec={'p': {'rest_turn': 1.0}})
        e.rank = rank
        e._install_bus()
        C4.C17.push_state(e)
        env = Monitor(e)
        env.reset(seed=seed + rank)
        return env
    return _init


def make_env(conf, rank, seed):
    return (make_stop_env if conf['kind'] == 'stop' else make_turn_env)(conf, rank, seed)
