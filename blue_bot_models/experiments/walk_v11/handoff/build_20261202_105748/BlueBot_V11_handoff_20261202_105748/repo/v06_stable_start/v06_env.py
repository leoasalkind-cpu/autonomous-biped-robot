"""V06-A Stable Startup: training environment for the startup correction (SIMULATION ONLY; nothing existing is edited).

  V06StartupEnv (gymnasium Wrapper) -> V05Env (V05-A 450K's saved config: Goal V2 gait, V04 touchdown objective,
  correlated stiff/slow actuators, CoM / ankle-lean / IMU-offset / pitch-kick randomization, bus latency, every stop rule)

The PPO learner is ONLY the startup correction delta; V05-A 450K is frozen inside the env (its own frozen VecNormalize):
    a_applied = clip(a_V05A + K w(t) delta, -1, 1)    (v06_startup: K 0.6, w = 1 to 1.5 s, cosine to 0 at 2.5 s)
Each learner episode = the startup window; at 2.5 s V05-A continues ALONE for CONT_S = 3.5 s inside the last step and the
discounted reward of that continuation (incl. any fall: -10 and no further reward) is added to the last step, which ends
the learner's episode. So the learner is paid for the hand-over state it leaves to V05-A, and no PPO samples are wasted
on steps where it has no authority.

START STATES (the diagnosis: results/diag_startup.md, results/diag_standability.json):
  'robot'  (p_robot = 0.8)  the servos hold the home pose for U(0.5, 1.5) s first (as the real robot does after homing);
           a start in which the robot cannot even stand still (falls / tilts > 8 deg while merely holding home - 22 % of
           V05-A's training starts, median onset 0.31 s) is RESAMPLED: the real robot demonstrably stands before every
           floor trial, so that state cannot precede a real start. Gait phase 0 (the Pi controller's default) with p 0.5,
           otherwise random. Then an initial torso perturbation with p 0.5: pitch rate U(+-12) and roll rate U(+-8) deg/s.
  'legacy' (p 0.2)           V05-A's own start, unchanged (incl. the unstandable starts): the start every earlier review
           measured, kept so the correction cannot become worse there.
  Everything else - CoM -35..+25 mm, ankle lean, +-2.5 deg IMU pitch offset + 1.5 deg tilt bias, correlated stiff / slow
  servos, 30-70 ms bus dead time (55-70 ms in the 30 % stiff-and-slow corner), friction, mass - is V05Env's own sampling.

STARTUP OBJECTIVE = V05-A's full reward (unchanged) + bounded startup costs while t <= 2.5 s, scaled by the level lam
(ramped 0 -> 1 by the schedule). All costs use simulator truth (privileged, reward only):
  surge     0.5 x min(1, ((x_com - x_cmd - 10 mm) / 20 mm)^2)   forward CoM run-away ahead of the commanded distance
            0.3 x min(1, ((x_cmd - x_com - 15 mm) / 20 mm)^2)   backward drift (no trading the lunge for a fall back)
  attitude  0.4 x min(1, ((|dpitch| - 2) / 4)^2 + ((|pitch rate| - 25) / 40)^2 + 0.5 [((|droll| - 2) / 4)^2 + ((|roll rate| - 40) / 60)^2])
  stall     0.5 per step after 1.6 s while no foot has lifted yet (the reference alone lifts by ~1.5 s), and 5.0 once at 2.5 s
            if fewer than 2 alternating steps were taken        -> no standing still, no indefinitely delayed first step
  effort    0.05 x w(t) x mean(delta^2) + 0.05 x mean((delta - delta_prev)^2)   -> smallest, smoothest correction
  V05-A's own terms keep paying for touchdown quality (V04 hard / transfer / descent), stance slip, foot-edge rolling,
  progress, pace, clearance - so dragging feet or shuffling is not free.
"""
import math
import sys
from pathlib import Path

import gymnasium as gym
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
for p in (str(ROOT), str(ROOT / 'juan_imitation'), str(ROOT / 'startup_stability_exp'), str(ROOT / 'ss10m_exp'),
          str(ROOT / 'v03_balance_juan'), str(ROOT / 'v04_impact_robust'), str(ROOT / 'v05_safe_acceleration'), str(HERE)):
    if p not in sys.path:
        sys.path.insert(0, p)

import v06_common as C  # noqa: E402
import v06_startup as S  # noqa: E402

V06 = dict(p_robot=0.8, settle_s=(0.5, 1.5), p_phase0=0.5, kick_p=0.5, kick_pitch_dps=12.0, kick_roll_dps=8.0, max_resample=6,
           cont_s=3.5, gamma=0.99,
           w_surge_f=0.5, surge_free_m=0.010, surge_scale_m=0.020, w_surge_b=0.3, back_free_m=0.015,
           w_att=0.4, pitch_free=2.0, pitch_scale=4.0, rate_free=25.0, rate_scale=40.0, roll_free=2.0, roll_scale=4.0,
           rrate_free=40.0, rrate_scale=60.0,
           w_stall=0.5, lift_deadline_s=1.6, lift_bw=0.05, w_stall_end=5.0, min_alt_steps=2,
           w_effort=0.05, w_smooth=0.05, cruise_cap=0.065)


def _b(x):
    return min(1.0, x)


class V06StartupEnv(gym.Wrapper):
    def __init__(self, cfg_d, base_zip=None, base_pkl=None, overrides=None):
        from v05_env import V05Env
        inner = V05Env(cfg_d)
        super().__init__(inner)
        self.v = {**V06, **(cfg_d.get('robust', {}).get('v06', {}) or {}), **(overrides or {})}
        self.base = S.FrozenBase(base_zip or str(C.V05A) + '.zip', base_pkl or str(C.V05A) + '_vecnormalize.pkl')
        self.observation_space = gym.spaces.Box(-np.inf, np.inf, shape=(S.OBS_DIM,), dtype=np.float32)
        self.action_space = gym.spaces.Box(-1.0, 1.0, shape=(8,), dtype=np.float32)
        self.lam = 1.0
        self.n_cont = int(round(self.v['cont_s'] / inner.dt))
        self.stats = {'episodes': 0, 'robot': 0, 'legacy': 0, 'rejected': 0}
        self._ep = None

    # ------------------------------------------------------------------ curriculum interface (env_method targets)
    def set_v06_level(self, lam):
        self.lam = float(np.clip(lam, 0.0, 1.0))
        return self.lam

    def set_speed_cap(self, cap):
        return self.env.set_speed_cap(cap)

    def set_ss_state(self, st):
        return self.env.set_ss_state(st)

    def set_v04_level(self, lam):
        return self.env.set_v04_level(lam)

    def set_curriculum_state(self, st):
        return self.env.set_curriculum_state(st)

    def curriculum_state(self):
        st = self.env.curriculum_state()
        st['v06_level'] = self.lam
        return st

    def v06_stats(self):
        return dict(self.stats)

    # ------------------------------------------------------------------ helpers
    def _x_com(self):
        e = self.env
        return float((e.data.subtree_com[e.root][:2] - self._ep['com0']) @ self._ep['fwd0'])

    def _learner_obs(self, raw):
        e = self.env
        bn = self.base.norm(raw)
        self._bn = bn
        self._a_base = self.base.act(bn)[0]
        return S.learner_obs(bn, e.episode.t, self._a_base)[0]

    def _start_state(self, rng):
        """-> (raw obs, kind) after the start-state procedure above."""
        e, v = self.env, self.v
        for attempt in range(v['max_resample'] + 1):
            obs, _ = e.reset() if attempt else (self._first_obs, None)
            if rng.uniform() >= v['p_robot']:
                return obs, 'legacy'
            ok = C.settle_checked(e, float(rng.uniform(*v['settle_s'])))
            if not ok:
                self.stats['rejected'] += 1
                continue
            C.rebase_start(e)
            if rng.uniform() < v['p_phase0']:
                e.command.phase = 0.0
            if rng.uniform() < v['kick_p']:
                import mujoco
                from blue_bot_rl import robot as R
                wr = math.radians(float(rng.uniform(-v['kick_roll_dps'], v['kick_roll_dps'])))
                wp = math.radians(float(rng.uniform(-v['kick_pitch_dps'], v['kick_pitch_dps'])))
                e.data.qvel[3:6] += R.BODY_FROM_ROBOT @ np.array([wr, wp, 0.0])
                mujoco.mj_forward(e.model, e.data)
            return e.observe(), 'robot'
        return obs, 'legacy'

    # ------------------------------------------------------------------ gym API
    def reset(self, *, seed=None, options=None):
        e = self.env
        self._first_obs, info = e.reset(seed=seed, options=options)
        rng = e.np_random
        raw, kind = self._start_state(rng)
        self.stats['episodes'] += 1
        self.stats[kind] += 1
        p0, r0 = C.pitch_roll(e)
        h0 = e.yaw()
        self._ep = {'kind': kind, 'com0': e.data.subtree_com[e.root][:2].copy(), 'fwd0': np.array([math.cos(h0), math.sin(h0)]),
                    'p0': p0, 'r0': r0, 'lift': False, 'alt0': int(e.tracker.alt_steps), 'd_prev': np.zeros(8), 'done_window': False,
                    'c': {'surge': 0.0, 'att': 0.0, 'stall': 0.0, 'effort': 0.0}, 'surge_max_mm': 0.0, 'pitch_max': 0.0, 'pitch_min': 0.0}
        return self._learner_obs(raw), {'v06_start': kind}

    def _costs(self, delta, w):
        e, v, ep = self.env, self.v, self._ep
        x, xc = self._x_com(), float(getattr(e.ctrl, 'est', 0.0))
        surge = (v['w_surge_f'] * _b((max(0.0, x - xc - v['surge_free_m']) / v['surge_scale_m']) ** 2)
                 + v['w_surge_b'] * _b((max(0.0, xc - x - v['back_free_m']) / v['surge_scale_m']) ** 2))
        p, r = C.pitch_roll(e)
        dp, dr = p - ep['p0'], r - ep['r0']
        gy = np.degrees(e.gyro_robot())
        att = v['w_att'] * _b((max(0.0, abs(dp) - v['pitch_free']) / v['pitch_scale']) ** 2
                              + (max(0.0, abs(gy[1]) - v['rate_free']) / v['rate_scale']) ** 2
                              + 0.5 * ((max(0.0, abs(dr) - v['roll_free']) / v['roll_scale']) ** 2
                                       + (max(0.0, abs(gy[0]) - v['rrate_free']) / v['rrate_scale']) ** 2))
        loads = np.asarray(e.tracker.loads, float) / e.weight
        if min(loads) < v['lift_bw']:
            ep['lift'] = True
        stall = v['w_stall'] if (e.episode.t > v['lift_deadline_s'] and not ep['lift']) else 0.0
        effort = v['w_effort'] * w * float(np.mean(delta ** 2)) + v['w_smooth'] * float(np.mean((delta - ep['d_prev']) ** 2))
        ep['surge_max_mm'] = max(ep['surge_max_mm'], 1000 * (x - xc))
        ep['pitch_max'], ep['pitch_min'] = max(ep['pitch_max'], dp), min(ep['pitch_min'], dp)
        for k, c in (('surge', surge), ('att', att), ('stall', stall), ('effort', effort)):
            ep['c'][k] += c
        return surge + att + stall + effort

    def step(self, action):
        e, v, ep = self.env, self.v, self._ep
        t0 = e.episode.t
        w = S.window(t0)
        delta = np.clip(np.asarray(action, np.float64), -1.0, 1.0)
        a = S.compose(self._a_base, delta, t0)
        raw, r, term, trunc, info = e.step(a)
        cost = self._costs(delta, w)
        ep['d_prev'] = delta
        t = e.episode.t
        end_window = (not (term or trunc)) and t >= S.W_END_S - 1e-9
        if end_window and int(e.tracker.alt_steps) - ep['alt0'] < v['min_alt_steps']:
            cost += v['w_stall_end']
            ep['c']['stall'] += v['w_stall_end']
        r = float(r) - self.lam * cost
        cont = {'cont_fell': 0.0, 'cont_reward': 0.0}
        if end_window:
            g, total = v['gamma'], 0.0
            for k in range(self.n_cont):
                bn = self.base.norm(raw)
                raw, rk, tk, trk, info = e.step(self.base.act(bn)[0])
                total += (g ** (k + 1)) * float(rk)
                if tk or trk:
                    cont['cont_fell'] = float(bool(tk))
                    break
            r += total
            cont['cont_reward'] = total
            term = True
        obs = self._learner_obs(raw)
        if term or trunc:
            info = dict(info)
            info['v06'] = {'kind': ep['kind'], 'fell_window': float(bool(term) and not end_window), **cont,
                           'surge_max_mm': ep['surge_max_mm'], 'pitch_max': ep['pitch_max'], 'pitch_min': ep['pitch_min'],
                           'alt_steps': int(e.tracker.alt_steps) - ep['alt0'], 'lift': float(ep['lift']),
                           **{f'cost_{k}': c for k, c in ep['c'].items()}}
        return obs, r, bool(term), bool(trunc), info
