"""V15 learner construction: the parent's AsymmetricActorCritic with 5 stop inputs inserted at 116..120 (zero first-layer columns, actor mask
and mirror map extended), so step 0 = the parent exactly."""
import numpy as np

import common15 as C15

N, K = 116, 5


def child_kwargs(parent):
    kw = dict(parent.policy_kwargs)
    op, os_, ap, as_ = [np.asarray(x) for x in kw['mirror']]
    op2 = np.concatenate([op[:N], np.arange(N, N + K), np.where(op[N:] >= N, op[N:] + K, op[N:])])
    os2 = np.concatenate([os_[:N], np.ones(K), os_[N:]])
    kw['actor_obs_dim'] = N + K
    kw['mirror'] = (op2, os2, ap, as_)
    return kw


def child_from_parent(parent, env_or_venv, **ppo_kwargs):
    from stable_baselines3 import PPO
    from stable_baselines3.common.vec_env import DummyVecEnv, VecEnv
    venv = env_or_venv if isinstance(env_or_venv, VecEnv) else DummyVecEnv([lambda: env_or_venv])
    kw = {'n_steps': 64, 'batch_size': 64, **ppo_kwargs}
    new = PPO(type(parent.policy), venv, policy_kwargs=child_kwargs(parent), device='cpu', **kw)
    return C15.expand_policy(parent, new)
