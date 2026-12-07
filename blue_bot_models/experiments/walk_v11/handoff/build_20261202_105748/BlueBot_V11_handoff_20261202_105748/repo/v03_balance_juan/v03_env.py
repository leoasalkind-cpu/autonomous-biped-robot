"""V03 Balance-Aware Juan: training / evaluation environments (SIMULATION ONLY). New classes; nothing existing is edited.

Diagnosis this answers (v03_balance_juan/README.md, results/diag_*.json, evaluation only):
  * Juan-family failures are mostly 'broke' = filtered foot impact > 3 body weights (Juan 500K: 23 / 57 failures, stiff /
    slow 7 / 9; Goal V2: 0). Juan's touchdowns are ~17 % harder (median 1.76 vs 1.50 BW) and its double support is 41 ms
    vs 53 ms per transition, inside the 65-110 ms servo delay. Deeper crouch / longer double support zero-shot: no gain.
  * Servo stiffness is sampled independently per servo -> the episode-average stiffness never exceeded 1.00 x (p95 0.95)
    in 400 training episodes and 'stiff AND slow' never occurred: the stiff / slow test is outside the training data.
  * Startup feedback: both policies change their action by only 0.09 deg per 1 deg of torso pitch (vs ~0.9 deg per
    20 deg/s pitch rate). With a 60 ms observation history and a random +-2.5 deg IMU mounting offset, absolute pitch
    cannot be told from a real lean, so the policy (rationally) ignores it -> a fixed, pre-emptive lunge.

Changes:
  ATTITUDE REFERENCE (V03Obs, optional = the architecture arm): three new ACTOR inputs, inserted after the original 106
    (actor 109, total 140): pitch and roll change since the episode start [deg / 5] - the IMU offset cancels - and a
    startup timer min(t, 2 s) / 2. On the robot the start attitude is the mean IMU gravity during the pre-PPO hold.
    Mirror signs: +, -, +. v03_surgery.py adds the inputs with ZERO weights (identical actions at initialisation).
  ACTUATOR ROBUSTNESS (training episodes): an episode-wide (correlated) stiffness factor 0.85-1.30 on top of the
    per-servo spread; 30 % of episodes in the stiff-and-slow corner (factor 1.05-1.30, bus dead time 55-70 ms). The dead
    time never exceeds the measured-consistent 70 ms (65-110 ms effective); evaluation at 80 ms stays a stress test.
  BALANCE-AWARE STARTUP: CoM -35..+25 mm, ankle lean -2..+2 deg (from SS10M), plus an initial torso pitch-rate kick
    +-12 deg/s in 50 % of episodes (lowering onto the floor is never perfectly still); Goal SU startup terms with the
    sagittal caps and the foot-edge term (SS10MEnv, su level from the schedule; V3.1 and pace levels stay 0).
Unchanged: Juan reference, Goal V2 reward and stop rules (15 deg tilt, 3 BW impact = 'broke'), joint limits, -19.8 deg
ankle floor, hardware / IMU model, action interface.
"""
import math
import sys
from pathlib import Path

import numpy as np
from gymnasium import spaces

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
for p in (str(ROOT), str(ROOT / 'juan_imitation'), str(ROOT / 'startup_stability_exp'), str(ROOT / 'ss10m_exp')):
    if p not in sys.path:
        sys.path.insert(0, p)

from env_ss10m import SS10MEnv, make_ss10m  # noqa: E402

V03 = dict(attitude_obs=False, kp_global=(0.85, 1.30), corner_p=0.30, corner_kp=(1.05, 1.30), corner_dead_ms=(55.0, 70.0),
           kick_p=0.5, kick_dps=12.0, att_scale_deg=5.0, timer_s=2.0)
N_ATT = 3


def make_v03(cfg2, attitude_obs, overrides=None):
    make_ss10m(cfg2)
    cfg2.robust['v03'] = {**V03, **(overrides or {}), 'attitude_obs': bool(attitude_obs)}
    return cfg2


class AttitudeObsMixin:
    """+3 actor inputs after the original actor block: d_pitch, d_roll since the start [deg / scale], startup timer."""

    def _att_init(self, scale_deg=5.0, timer_s=2.0):
        self._att_scale, self._att_timer, self._g0 = scale_deg, timer_s, None
        self.base_actor_obs_dim = self.actor_obs_dim
        self.actor_obs_dim += N_ATT
        self.observation_space = spaces.Box(-np.inf, np.inf, dtype=np.float64, shape=(self.actor_obs_dim + self.privileged_obs_dim,))

    def actor_observation(self):
        base = super().actor_observation()
        per = 3 + 3 + 3 * self.nu
        H = self.cfg.history
        g = np.asarray(base[(H - 1) * per:(H - 1) * per + 3], float)          # newest sensor gravity frame
        if self._g0 is None:
            self._g0 = g.copy()
        p = lambda v: math.degrees(math.atan2(v[0], -v[2]))
        r = lambda v: math.degrees(math.atan2(v[1], -v[2]))
        t = self.episode.t if self.episode else 0.0
        feats = [(p(g) - p(self._g0)) / self._att_scale, (r(g) - r(self._g0)) / self._att_scale, min(t, self._att_timer) / self._att_timer]
        return np.concatenate([base, feats])

    def _start_episode(self, options):
        self._g0 = None
        return super()._start_episode(options)


class V03Env(SS10MEnv):
    """Training env. With cfg robust.v03.attitude_obs the class actually instantiated is V03ObsEnv (see make_env_class)."""

    def __init__(self, config=None):
        super().__init__(config)
        self.v03 = {**V03, **self.rb.get('v03', {})}
        self.v03_phys = {}

    def _start_episode(self, options):
        out = super()._start_episode(options)
        rng, v = self.np_random, self.v03
        self.v03_phys = {'kp_global': 1.0, 'corner': False, 'kick_dps': 0.0}
        train = self.eval_case is None and self.cfg.randomization.enabled
        if train and getattr(self, 'phys', {}).get('case') != 'backfall':
            corner = bool(rng.uniform() < v['corner_p'])
            g = float(rng.uniform(*(v['corner_kp'] if corner else v['kp_global'])))
            self.servo.kp = np.asarray(self.servo.kp, float) * g
            if corner:
                self.bus['dead'] = float(rng.uniform(*v['corner_dead_ms'])) / 1000.0
            self.v03_phys.update({'kp_global': g, 'corner': corner})
        if train and rng.uniform() < v['kick_p']:
            import mujoco
            from blue_bot_rl import robot as R
            w = math.radians(float(rng.uniform(-v['kick_dps'], v['kick_dps'])))
            self.data.qvel[3:6] = R.BODY_FROM_ROBOT @ np.array([0.0, w, 0.0])
            mujoco.mj_forward(self.model, self.data)
            self.v03_phys['kick_dps'] = math.degrees(w)
        return out

    def step(self, action):
        obs, r, term, trunc, info = super().step(action)
        if (term or trunc) and 'episode_metrics' in info:
            info['episode_metrics'].update({f'v03_{k}': float(x) for k, x in self.v03_phys.items()})
        return obs, r, term, trunc, info


class V03ObsEnv(AttitudeObsMixin, V03Env):
    def __init__(self, config=None):
        super().__init__(config)
        self._att_init(self.v03['att_scale_deg'], self.v03['timer_s'])


def make_env_class(cfg_d):
    return V03ObsEnv if cfg_d.get('robust', {}).get('v03', {}).get('attitude_obs') else V03Env


def eval_env_class(attitude_obs):
    """Evaluation: Goal V2's evaluation env (as ss_eval / ji_eval), + the attitude inputs for V03-obs policies."""
    from blue_bot_rl.v2.env_goal3 import BlueBotGoal3Env
    if not attitude_obs:
        return BlueBotGoal3Env

    class V03EvalEnv(AttitudeObsMixin, BlueBotGoal3Env):
        def __init__(self, config=None):
            super().__init__(config)
            v = (config or {}).get('robust', {}).get('v03', V03) if isinstance(config, dict) else V03
            self._att_init(v.get('att_scale_deg', 5.0), v.get('timer_s', 2.0))
    return V03EvalEnv


def mirror_maps_v03(env):
    """Goal V2's mirror maps for the original actor block + the 3 attitude inputs (signs +, -, +), privileged shifted."""
    from blue_bot_rl.v2.env_v2 import mirror_maps_v2 as base_maps
    n_att = env.actor_obs_dim - env.base_actor_obs_dim
    a0 = env.base_actor_obs_dim
    env.actor_obs_dim = a0
    shape = env.observation_space.shape
    env.observation_space = spaces.Box(-np.inf, np.inf, dtype=np.float64, shape=(a0 + env.privileged_obs_dim,))
    try:
        perm, sign, jp, js = base_maps(env)
    finally:
        env.actor_obs_dim = a0 + n_att
        env.observation_space = spaces.Box(-np.inf, np.inf, dtype=np.float64, shape=shape)
    att_sign = [1.0, -1.0, 1.0][:n_att]
    perm2 = perm[:a0] + list(range(a0, a0 + n_att)) + [i + n_att for i in perm[a0:]]
    sign2 = sign[:a0] + att_sign + sign[a0:]
    return perm2, sign2, jp, js
