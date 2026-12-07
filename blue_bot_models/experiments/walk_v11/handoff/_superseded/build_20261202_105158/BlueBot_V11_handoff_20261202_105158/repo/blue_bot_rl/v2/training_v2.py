"""PPO setup for v2: v1's asymmetric, mirror-symmetric actor-critic (Juan's architecture) on the residual task.
Weights are always RANDOMLY initialised (never Juan's)."""
import torch
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import VecNormalize

from blue_bot_rl.policy import AsymmetricActorCritic
from blue_bot_rl.symmetry import SymmetricRunningMeanStd, check_robot_mirror
from blue_bot_rl.v2.env_v2 import BlueBotV2Env, mirror_maps_v2

PPO_V2 = dict(n_epochs=5, learning_rate=3e-4, gamma=0.99, gae_lambda=0.95, clip_range=0.2, ent_coef=0.0,
              max_grad_norm=1.0, target_kl=0.02)
# Residual policy: the action is an OFFSET on the validated reference, so exploration can be larger than v1's
# std 0.10 on absolute targets: std 0.2 x residual_scale 0.25 rad = 0.05 rad (2.9 deg) per joint, low-passed.
POLICY_V2 = dict(net_arch={'pi': [256, 128, 64], 'vf': [512, 256, 128]}, log_std_init=-1.6,
                 activation_fn=torch.nn.ELU)


def new_model_v2(cfg2, venv, n_steps, batch_size, tensorboard_log=None, seed=0, lr=None, verbose=1):
    venv = VecNormalize(venv, norm_obs=True, norm_reward=True, clip_obs=10.0, gamma=PPO_V2['gamma'])
    probe = BlueBotV2Env(cfg2.to_dict())
    mismatch, _ = check_robot_mirror(probe)
    if mismatch > 0.005:
        raise SystemExit(f'mirror check failed: {1000 * mismatch:.1f} mm')
    mirror = mirror_maps_v2(probe)
    venv.obs_rms = SymmetricRunningMeanStd(mirror[0], mirror[1], shape=venv.observation_space.shape)
    ppo = {**PPO_V2, 'n_steps': n_steps, 'batch_size': batch_size}
    if lr:
        ppo['learning_rate'] = lr
    model = PPO(AsymmetricActorCritic, venv, **ppo,
                policy_kwargs={'actor_obs_dim': probe.actor_obs_dim, 'mirror': mirror, **POLICY_V2},
                tensorboard_log=tensorboard_log, device='cpu', seed=seed, verbose=verbose)
    return model, venv
