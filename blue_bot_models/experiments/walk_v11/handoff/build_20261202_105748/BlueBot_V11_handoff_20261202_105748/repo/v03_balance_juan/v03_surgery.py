"""V03 policy surgery (no training): extend a Goal V2 / Juan policy from 137 to 140 inputs (3 attitude inputs inserted
after the 106 actor inputs) with ZERO weights on the new inputs, so the extended policy produces IDENTICAL actions and
values at initialisation; and the matching VecNormalize statistics (new inputs: mean 0, var 1, i.e. passed through).

    model, obs_rms = extend(src_zip, src_pkl, env, venv=None, ppo_kwargs=None)
"""
import numpy as np
import torch as th

N_OLD_ACTOR = 106


def _insert_cols(w_old, a0, n_new):
    """weight [out, in_old] -> [out, in_old + n_new] with zero columns at a0..a0 + n_new."""
    out = th.zeros((w_old.shape[0], w_old.shape[1] + n_new), dtype=w_old.dtype)
    out[:, :a0] = w_old[:, :a0]
    out[:, a0 + n_new:] = w_old[:, a0:]
    return out


def extend_obs_rms(old, perm, sign, a0, n_new):
    from blue_bot_rl.symmetry import SymmetricRunningMeanStd
    new = SymmetricRunningMeanStd(perm, sign, shape=(old.mean.shape[0] + n_new,))
    new.mean = np.concatenate([old.mean[:a0], np.zeros(n_new), old.mean[a0:]])
    new.var = np.concatenate([old.var[:a0], np.ones(n_new), old.var[a0:]])
    new.count = old.count
    return new


def extend(src_zip, src_pkl, env, venv, ppo_kwargs=None, device='cpu', tensorboard_log=None):
    """env: a V03ObsEnv instance (for dims + mirror maps); venv: the (unnormalized) training VecEnv of V03ObsEnv.
    Returns (model on a VecNormalize(venv) with extended statistics, the VecNormalize)."""
    import pickle
    from stable_baselines3 import PPO
    from stable_baselines3.common.vec_env import VecNormalize
    from v03_env import mirror_maps_v03
    src = PPO.load(str(src_zip), device=device)
    with open(src_pkl, 'rb') as f:
        vn_old = pickle.load(f)
    a0, n_new = env.base_actor_obs_dim, env.actor_obs_dim - env.base_actor_obs_dim
    assert a0 == N_OLD_ACTOR and src.observation_space.shape[0] + n_new == env.observation_space.shape[0], \
        (a0, src.observation_space.shape, env.observation_space.shape)
    perm, sign, jp, js = mirror_maps_v03(env)
    vn = VecNormalize(venv, norm_obs=vn_old.norm_obs, norm_reward=vn_old.norm_reward, clip_obs=vn_old.clip_obs,
                      clip_reward=vn_old.clip_reward, gamma=vn_old.gamma, epsilon=vn_old.epsilon)
    vn.obs_rms = extend_obs_rms(vn_old.obs_rms, perm, sign, a0, n_new)
    vn.ret_rms = vn_old.ret_rms
    pk = dict(src.policy_kwargs)
    pk['actor_obs_dim'] = env.actor_obs_dim
    pk['mirror'] = (perm, sign, jp, js)
    hp = dict(learning_rate=src.learning_rate, n_steps=src.n_steps, batch_size=src.batch_size, n_epochs=src.n_epochs,
              gamma=src.gamma, gae_lambda=src.gae_lambda, clip_range=src.clip_range, ent_coef=src.ent_coef, vf_coef=src.vf_coef,
              max_grad_norm=src.max_grad_norm, target_kl=src.target_kl)
    hp.update(ppo_kwargs or {})
    model = PPO(type(src.policy), vn, policy_kwargs=pk, device=device, tensorboard_log=tensorboard_log, verbose=1, **hp)
    sd_old, sd_new = src.policy.state_dict(), model.policy.state_dict()
    for k, v in sd_old.items():
        if k in ('obs_perm', 'obs_sign', 'features_extractor.mask', 'pi_features_extractor.mask', 'vf_features_extractor.mask'):
            continue                                            # rebuilt for 140 inputs by the new policy
        if k in ('mlp_extractor.policy_net.0.weight', 'mlp_extractor.value_net.0.weight'):
            sd_new[k] = _insert_cols(v, a0, n_new)
        elif k in sd_new and sd_new[k].shape == v.shape:
            sd_new[k] = v.clone()
        else:
            raise ValueError(f'unexpected parameter {k}: {tuple(v.shape)} vs {tuple(sd_new[k].shape) if k in sd_new else None}')
    model.policy.load_state_dict(sd_new)
    model.num_timesteps = int(src.num_timesteps)
    return model, vn, src, vn_old


def identity_check(src, vn_old, model, vn_new, env_old, env_new, steps=60, seed=0):
    """Same episode in the old (137) and new (140) env: max |action difference| and |value difference| at each step,
    actions taken from the OLD policy so both envs stay in the same state."""
    o_old, _ = env_old.reset(seed=seed)
    o_new, _ = env_new.reset(seed=seed)
    da, dv, dobs = 0.0, 0.0, 0.0
    for _ in range(steps):
        n_old = vn_old.normalize_obs(o_old[None]).astype(np.float32)
        n_new = vn_new.normalize_obs(o_new[None]).astype(np.float32)
        dobs = max(dobs, float(np.max(np.abs(np.delete(n_new[0], range(N_OLD_ACTOR, N_OLD_ACTOR + 3)) - n_old[0]))))
        a_old = src.predict(n_old, deterministic=True)[0][0]
        a_new = model.predict(n_new, deterministic=True)[0][0]
        with th.no_grad():
            v_old = float(src.policy.predict_values(th.as_tensor(n_old))[0])
            v_new = float(model.policy.predict_values(th.as_tensor(n_new))[0])
        da, dv = max(da, float(np.max(np.abs(a_old - a_new)))), max(dv, abs(v_old - v_new))
        o_old, _, t1, tr1, _ = env_old.step(a_old)
        o_new, _, t2, tr2, _ = env_new.step(a_old)
        if t1 or tr1 or t2 or tr2:
            break
    return {'max_action_diff': da, 'max_value_diff': dv, 'max_shared_obs_diff': dobs}
