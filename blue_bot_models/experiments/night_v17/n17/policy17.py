"""V17 learner construction: the parent's AsymmetricActorCritic with K command inputs inserted at 116.. (ZERO first-layer columns; actor mask and
mirror map extended with each input's mirror sign), so step 0 = the parent exactly (as V15's policy15, generalised to K inputs and signs)."""
import numpy as np

N = 116


def child_kwargs(parent, signs):
    K = len(signs)
    kw = dict(parent.policy_kwargs)
    op, os_, ap, as_ = [np.asarray(x) for x in kw['mirror']]
    op2 = np.concatenate([op[:N], np.arange(N, N + K), np.where(op[N:] >= N, op[N:] + K, op[N:])])
    os2 = np.concatenate([os_[:N], np.asarray(signs, float), os_[N:]])
    kw['actor_obs_dim'] = N + K
    kw['mirror'] = (op2, os2, ap, as_)
    return kw


def expand_policy(model_parent, model_new, signs):
    import torch as th
    K = len(signs)
    sg = th.tensor(np.asarray(signs, float))
    a, b = model_parent.policy.state_dict(), model_new.policy.state_dict()
    out = {}
    for k, v in b.items():
        p = a[k]
        if k.endswith('obs_perm'):
            q = th.where(p >= N, p + K, p)
            out[k] = th.cat([q[:N], th.arange(N, N + K, dtype=q.dtype), q[N:]])
        elif k.endswith('obs_sign'):
            out[k] = th.cat([p[:N], sg.to(p.dtype), p[N:]])
        elif k.endswith('.mask'):
            out[k] = th.cat([p[:N], th.ones(K, dtype=p.dtype), p[N:]])
        elif k in ('mlp_extractor.policy_net.0.weight', 'mlp_extractor.value_net.0.weight'):
            out[k] = th.cat([p[:, :N], th.zeros(p.shape[0], K, dtype=p.dtype), p[:, N:]], dim=1)
        else:
            out[k] = p.clone()
        assert out[k].shape == v.shape, (k, out[k].shape, v.shape)
    model_new.policy.load_state_dict(out)
    return model_new


def child_from_parent(parent, venv, signs, **ppo_kwargs):
    from stable_baselines3 import PPO
    kw = {'n_steps': 64, 'batch_size': 64, **ppo_kwargs}
    new = PPO(type(parent.policy), venv, policy_kwargs=child_kwargs(parent, signs), device='cpu', **kw)
    return expand_policy(parent, new, signs)


# turn: V15's 5 stop inputs (mirror-invariant) + [turn active, A / 90 (flips), sin(heading err) (flips), progress]
TURN_SIGNS = [1, 1, 1, 1, 1, 1, -1, -1, 1]
