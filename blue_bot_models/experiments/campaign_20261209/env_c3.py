"""Training envs for the 2026-12-09 campaign (SIMULATION ONLY): the overnight branch envs (V132Env / V192Env, unchanged objectives, policy
inputs unchanged) + c3.C3Mixin (1.839 kg with jittered converter, stress randomization, direction-neutral shaping). See c3.py."""
import c3  # noqa: F401  (paths)
from c3 import C3Mixin, BRANCHES


def _heavy_1839(cd):
    # the V7 placement targets 1.76 kg (the simulator's assembled robot); the converter block adds the measured 79 g -> 1.839 kg
    cd['robust']['juan'] = {**cd['robust']['juan'], 'heavy_kg': [1.76, 1.76], 'p_heavy': 1.0}
    return cd


def cfg_for(branch):
    fam = BRANCHES[branch]['family']
    if fam == 'v13':
        import env_v132
        cd, cfg = env_v132.cfg_d()
    else:
        import env_v192
        cd, cfg = env_v192.cfg_d()
    return _heavy_1839(cd), cfg


def _classes():
    import env_v132
    import env_v192

    class V133Env(C3Mixin, env_v132.V132Env):
        def __init__(self, cfg_d, shape):
            env_v132.V132Env.__init__(self, cfg_d)
            self._c3_init(shape)

        def reset(self, *a, **k):
            obs, info = env_v132.V132Env.reset(self, *a, **k)
            self._c3_reset()
            return obs, info

        def step(self, action):
            obs, r, term, trunc, info = env_v132.V132Env.step(self, action)
            r = float(r) + self._c3_step()
            if term or trunc:
                info = dict(info)
                info['c3'] = self._c3_info()
            return obs, r, term, trunc, info

    class V194Env(C3Mixin, env_v192.V192Env):
        def __init__(self, cfg_d, shape):
            env_v192.V192Env.__init__(self, cfg_d, w_sym=0.0)          # stance-share cost off (no consistent evidence)
            self._c3_init(shape)

        def reset(self, *a, **k):
            obs, info = env_v192.V192Env.reset(self, *a, **k)
            self._c3_reset()
            return obs, info

        def step(self, action):
            obs, r, term, trunc, info = env_v192.V192Env.step(self, action)
            r = float(r) + self._c3_step()
            if term or trunc:
                info = dict(info)
                info['c3'] = self._c3_info()
            return obs, r, term, trunc, info
    return V133Env, V194Env


def make_env(branch, cd, rank, seed):
    def _init():
        from stable_baselines3.common.monitor import Monitor
        import c3 as C
        V133Env, V194Env = _classes()
        C.install_1839()
        B = BRANCHES[branch]
        if B['family'] == 'v13':
            import common13 as CC
            inner = V133Env(cd, B['shape'])
        else:
            import common16 as CC
            inner = V194Env(cd, B['shape'])
        inner.rank = rank
        CC.push_state(inner)
        if B['family'] == 'v19':
            inner.set_cmd(0.025)
        env = Monitor(inner)
        env.reset(seed=seed + rank)
        return env
    return _init
