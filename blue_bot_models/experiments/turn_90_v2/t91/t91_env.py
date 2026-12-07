"""C91 training environment + reward (SIMULATION ONLY).

Env91 = turn_90_v1's C90 training environment (Env90: the arc base environment, the 60 / 25 / 15 % angle deck, the 5 s post-hold
measured like the success check) with three changes:
  * seeds from T91_TRAIN (or an explicit episode queue, for the reward audit on T91_AUDIT);
  * the controller from t91_sim.build (the revised C90 controller chosen by the braking probe; walker frozen + hash-checked as before);
  * the reward computed by reward() from per-tick COMPONENTS that every step records in info['comp'] (and the terminal record in
    info['term']), so recorded episodes can be rescored with any weights exactly (the policy and the dynamics do not depend on it).
OLD weights (W_OLD) reproduce turn_90_v1's C90 reward exactly (checked in reward_check: Env90 vs Env91 on the same episode).
"""
import math
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import t91_common as C  # noqa: E402
import t91_sim as M  # noqa: E402
import t90_settings as S90  # noqa: E402

W_OLD = dict(shaping=1.0, prog=2.0, path=0.5, slip=0.3, tilt=0.3, act=0.05, time=0.02,
             hold_bonus=20.0, hold_err_deg=2.0, hold_drift=10.0, slide_w=10.0, success=10.0, miss=0.0, unsafe=-100.0, timeout=-20.0,
             hold_q=0.0)


def tick_reward(W, c):
    return W['shaping'] * (W['prog'] * c['prog'] - W['path'] * c['path'] - W['slip'] * c['slip'] - W['tilt'] * c['tilt']
                           - W['act'] * c['act'] - W['time'])


def terminal_reward(W, t):
    k = t['kind']
    if k == 'stop':
        return W['unsafe']
    if k == 'timeout':
        return W['timeout']
    if k == 'stop_in_hold':
        return W['unsafe']
    r = W['hold_bonus'] * math.exp(-(t['err_deg'] / W['hold_err_deg']) ** 2) * math.exp(-t['end_ratio'])
    r -= W['hold_drift'] * t['drift_term'] + W['slide_w'] * t['slide_term']
    r += W['success'] * float(t['success']) - W['miss'] * float(abs(t['err_deg']) > C.HEAD_TOL_DEG)
    r += W.get('hold_q', 0.0) * (1.0 - t['slide_term'] / 4.0) * (1.0 - t['drift_term'] / 4.0)     # positive stillness bonus (0 in W_OLD)
    return r


def episode_rewards(W, comps, term):
    """per-tick rewards of a recorded episode. comps: list of per-tick component dicts (None for the stop tick: the base environment
    gives ONLY the unsafe penalty on the tick a protective stop happens)."""
    r = [0.0 if c is None else tick_reward(W, c) for c in comps]
    r[-1] += terminal_reward(W, term)
    return np.array(r)


def make_env_cls(spec, W, block='T91_TRAIN'):
    import t90_train as TR
    import arc_train as AT
    import arc_policy as AP
    import arc_criteria as AC
    import cmp_sim as CS
    import gymnasium as gym
    B = TR.Branch('C90')
    Env90 = B.env_cls()

    class Env91(Env90):
        def __init__(self, worker=0, queue=None):
            super().__init__(worker)
            self.rng = np.random.default_rng([C.SEEDS[block], 91, worker])
            self.queue = list(queue) if queue is not None else None
            self.W = dict(W)
            self.ep_seed = None

        def _new_controller(self):
            ctl = M.build({**spec, 'policy': None}, hook=self.hook)
            AT.freeze_walker(ctl.walker)
            h = AT.walker_hash(ctl.walker)
            if self.wh is not None and h != self.wh:
                raise RuntimeError('walker parameters / normalisation changed')
            self.wh = h
            return ctl

        def set_weights(self, W2):
            self.W = dict(W2)
            return True

        def reset(self, *, seed=None, options=None):
            gym.Env.reset(self, seed=seed)
            r = self.rng
            while True:
                self.n_ep += 1
                if self.queue is not None:
                    if not self.queue:
                        raise StopIteration('episode queue empty')
                    cell, sd, A, sg = self.queue.pop(0)
                else:
                    cell = CS.CELL_NAMES[int(r.integers(len(CS.CELL_NAMES)))]
                    sd = C.SEEDS[block] + 1_000_000 * self.worker + self.n_ep
                    assert self.worker < 40 and self.n_ep < 1_000_000 and sd < C.SEEDS['T91_TRAIN'] + C.TRAIN_SPAN
                    A = sg = None
                C.assert_not_final(sd)
                self.plant = CS.TurnPlant(cell, sd)
                if self.plant.standable:
                    break
            self.ep_seed = sd
            self.ctl = self._new_controller()
            self.ctl.begin(self.plant.obs, self.plant.yaw())
            if A is None:
                A, sg = self._angle()
            else:
                self.mix_count[f'{A:.0f}{"L" if sg > 0 else "R"}'] = self.mix_count.get(f'{A:.0f}{"L" if sg > 0 else "R"}', 0) + 1
            self.target = math.radians(A) * sg
            self.cell, self.A = cell, A
            self.poly = CS.arc_polyline(self.R, self.target)
            self.end = CS.arc_point(self.R, self.target)
            self.end_tol = AC.limits(A, self.R)['P2'] / 1000.0
            for _ in range(int(round(AT.PLAN['pre_hold_s'] / self.plant.dt))):
                self._full_tick()
                if self.plant.done:
                    return self.reset()
            St = self.plant.sim_state()
            self.yaw0, self.xy0 = St['yaw_u'], St['xy'].copy()
            self.p_ref, self.r_ref = St['pitch'], St['roll']
            self.rem_prev = abs(self.target)
            self.max_d = 0.0
            e = (self.ctl.turn_left if self.target > 0 else self.ctl.turn_right)(abs(math.degrees(self.target)), command_id='T')
            assert e['accepted'], e
            self.t_cmd = self.plant.env.episode.t
            self.t_max = AT.PLAN['timeout_pad_s'] + 30.0 + 0.8 * A
            self.braking, self.k, self.brake_i = False, 0, None
            self._prepare()
            return self._obs(), {}

        def step(self, action):
            W, R = self.W, AT.REWARD
            self.a = np.asarray(action, float)
            out = self.ctl.tick_finish(self.pending, AP.scale(self.a) if self.pending.get('feats') is not None else None)
            self.plant.step(out)
            t = self.plant.env.episode.t - self.t_cmd
            info = {'A': self.A, 'cell': self.cell, 'seed': self.ep_seed, 'sign': 1.0 if self.target > 0 else -1.0}
            self.k += 1
            self.braking = self.braking or self.ctl.sas.mode == self.ctl.sas.STOPPING
            if self.braking and self.brake_i is None:
                self.brake_i = self.k - 1
            if self.plant.done:
                term = {'kind': 'stop', 't': t, 'braking_started': self.braking, 'brake_tick': self.brake_i, 'reason': self.plant.reason}
                return self._zero_obs(), float(terminal_reward(W, term)), True, False, {**info, 'unsafe': self.plant.reason, 'comp': None, 'term': term}
            S = self.plant.sim_state()
            rem = abs(self.target - (S['yaw_u'] - self.yaw0))
            dev = CS.dist_to_polyline(self._pos(S), self.poly)
            tilt = math.hypot(S['pitch'] - self.p_ref, S['roll'] - self.r_ref)
            slip = float(np.mean(self.plant.env.tracker.slip_speed))
            comp = {'prog': math.degrees(self.rem_prev - rem) / R['progress_scale_deg'],
                    'path': min(max(dev - R['path_free'], 0.0) / R['path_scale'], 4.0),
                    'slip': min((slip / R['slip_scale']) ** 2, 4.0), 'tilt': min((tilt / R['tilt_scale']) ** 2, 4.0),
                    'act': float(np.sum(np.square(self.a)))}
            r = tick_reward(W, comp)
            self.rem_prev = rem
            info['comp'] = comp
            if self.ctl.status() == self.ctl.HOLD_HOME:
                err = math.degrees(abs(self.target - (S['yaw_u'] - self.yaw0)))
                signed = math.degrees(info['sign'] * (S['yaw_u'] - self.yaw0)) - self.A
                end_err = float(np.linalg.norm(self._pos(S) - self.end))
                drift = self._post_hold()
                if drift is None:
                    term = {'kind': 'stop_in_hold', 't': t, 'braking_started': True, 'brake_tick': self.brake_i, 'reason': self.plant.reason}
                    return self._zero_obs(), float(r + terminal_reward(W, term)), True, False, {**info, 'unsafe': self.plant.reason, 'term': term}
                hs = self._hs
                ok = err <= C.HEAD_TOL_DEG and all(C.hold_checks(hs).values())
                term = {'kind': 'hold', 't': t, 'brake_tick': self.brake_i, 'err_deg': err, 'signed_err_deg': signed, 'end_ratio': end_err / self.end_tol,
                        'drift_term': min(drift / R['hold_drift_scale'], 4.0), 'slide_term': min(hs['hold_foot_slide_mm'] / 3.0, 4.0),
                        'success': bool(ok), 'hold_failed': [k for k, v in C.hold_checks(hs).items() if not v]}
                info.update(err_deg=err, end_mm=1000 * end_err, hold=True, success=bool(ok), hold_slide_mm=hs['hold_foot_slide_mm'], term=term)
                return self._zero_obs(), float(r + terminal_reward(W, term)), True, False, info
            if t > self.t_max:
                term = {'kind': 'timeout', 't': t, 'brake_tick': self.brake_i}
                return self._zero_obs(), float(r + terminal_reward(W, term)), False, True, {**info, 'timeout': True, 'term': term}
            self._prepare()
            return self._obs(), float(r), False, False, info

    return Env91
