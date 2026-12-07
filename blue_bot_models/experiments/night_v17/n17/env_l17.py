"""V17 exploratory high-step walker environment (SIMULATION ONLY).

LiftEnv = V16Env (V14 Lane B clearance stack, V16 mean-ankle-lift terms) with an optional WIDER RESIDUAL: the learner's DEVIATION from the
frozen parent's output, d = e - e_parent (both clipped to +-1; e_parent from a frozen copy of the parent evaluated on the same observation),
additionally adds extra_rad x lowpass(d) radians to the servo targets AFTER the +-1 action clip (same low-pass as the residual). Step 0 is the
parent exactly; the learner's authority grows from +-0.125 rad to +-(0.125 + extra_rad) rad around the reference.
The base walker, its inputs and the action history are untouched; the measured joint ranges still clip every target; the servo / bus model is
unchanged. extra_rad 0 = exactly V16. (Implemented as a per-tick shift of the servo set point inside the actuation call, restored before
the observation is read.)"""
import numpy as np

from env_v16 import V16Env


class LiftEnv(V16Env):
    def __init__(self, cfg_d, overrides=None):
        super().__init__(cfg_d, overrides)
        self.l17 = cfg_d['robust']['v10']['l17']
        self.extra_rad = float(self.l17.get('extra_rad', 0.0))
        self._ew = np.zeros(8)
        self._xf = np.zeros(8)
        self._wrapped = False
        self._par = None
        self._par_path = self.l17.get('parent_zip')
        self._obs = None

    def _wrap(self):
        e = self.env
        orig = e._actuate
        a_f = float(e.cfg2.residual.residual_filter)

        def act(action):
            if self.extra_rad <= 0.0:
                return orig(action)
            self._xf = a_f * self._ew + (1.0 - a_f) * self._xf
            sv, ep = e.servo, e.episode
            prev = np.asarray(ep.target_buf[-1], float) if len(ep.target_buf) else np.asarray(e.home_joint, float)
            extra = np.clip(prev + self.extra_rad * self._xf, e.joint_lo, e.joint_hi) - prev     # measured joint ranges still bound the target
            off = sv.joint_offset.copy()
            sv.joint_offset = off + extra                    # applied in the servo law only (err = target + offset - q) during this tick
            try:
                return orig(action)
            finally:
                sv.joint_offset = off
        e._actuate = act
        self._wrapped = True

    def reset(self, *a, **k):
        obs, info = super().reset(*a, **k)
        if not self._wrapped:
            self._wrap()
        self._ew = np.zeros(8)
        self._xf = np.zeros(8)
        self._obs = obs
        return obs, info

    def _parent_action(self, obs):
        if self._par is None:
            import torch as th
            th.set_num_threads(1)
            from stable_baselines3 import PPO
            self._par = PPO.load(self._par_path, device='cpu')
        return np.clip(self._par.predict(np.asarray(obs)[None], deterministic=True)[0][0], -1.0, 1.0)

    def step(self, action):
        if self.extra_rad > 0.0 and self._obs is not None:
            self._ew = np.clip(np.asarray(action, np.float64), -1.0, 1.0) - self._parent_action(self._obs)
        out = super().step(action)
        self._obs = out[0]
        return out


def make_env(cfg_d, rank, seed):
    def _init():
        from stable_baselines3.common.monitor import Monitor
        inner = LiftEnv(cfg_d)
        inner.rank = rank
        env = Monitor(inner)
        env.reset(seed=seed + rank)
        return env
    return _init
