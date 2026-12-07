"""PPO setup and training stages for Blue Bot.

Adapted from "Juan learns to walk" (biped_rl/training/ppo.py and stages.py), Copyright 2026 Isaac
Velez Aguirre, Apache-2.0. Same PPO hyperparameters and networks (actor 256-128-64, critic
512-256-128, ELU, mirror-symmetric actor, symmetric observation normalization). Blue Bot stages:
walk (0.05 m/s straight, nominal) -> speed -> commands -> physics -> pushes, each a separate run that
resumes the previous one.
"""
import json

import numpy as np
import torch
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import VecNormalize

from blue_bot_rl.config import CommandConfig
from blue_bot_rl.env import BlueBotEnv
from blue_bot_rl.policy import AsymmetricActorCritic
from blue_bot_rl.symmetry import SymmetricRunningMeanStd, check_robot_mirror, mirror_maps

ROLLOUT_STEPS = 36864          # samples per PPO update (Juan: 2048 x 18 workers)
PPO_CFG = dict(n_steps=2048, batch_size=4096, n_epochs=5, learning_rate=3e-4, gamma=0.99, gae_lambda=0.95,
               clip_range=0.2, ent_coef=0.0, max_grad_norm=1.0, target_kl=0.02)
# log_std_init: Juan used -1.0 (std 0.37). On Blue Bot's model that exploration noise slams the box feet
# past the 3 x body-weight "broke" limit within ~0.1 s (smoke test: 372/373 episodes, mean 5.4 steps),
# so nothing can be learned. std 0.10 gives ~3 s episodes under a random policy (validated on the Pi).
POLICY_CFG = dict(net_arch={'pi': [256, 128, 64], 'vf': [512, 256, 128]}, log_std_init=-2.3,
                  activation_fn=torch.nn.ELU)
MIRROR_TOLERANCE_M = 0.005
STAGES = ('walk', 'speed', 'commands', 'physics', 'pushes')


def n_steps_for(n_envs, rollout=ROLLOUT_STEPS):
    return max(1, rollout // n_envs)


def new_model(cfg, venv, tensorboard_log=None, seed=0, ppo_overrides=None, verbose=1):
    """A fresh PPO model with RANDOM weights (never Juan's) and symmetric normalization."""
    venv = VecNormalize(venv, norm_obs=True, norm_reward=True, clip_obs=10.0, gamma=PPO_CFG['gamma'])
    probe = BlueBotEnv(cfg.to_dict())
    mismatch, _ = check_robot_mirror(probe)
    if mismatch > MIRROR_TOLERANCE_M:
        raise SystemExit(f'mirror check failed: {1000 * mismatch:.1f} mm (a sign in MIRROR_PAIRS is wrong)')
    mirror = mirror_maps(probe)
    venv.obs_rms = SymmetricRunningMeanStd(mirror[0], mirror[1], shape=venv.observation_space.shape)
    ppo = {**PPO_CFG, 'n_steps': n_steps_for(venv.num_envs), **(ppo_overrides or {})}
    model = PPO(AsymmetricActorCritic, venv, **ppo,
                policy_kwargs={'actor_obs_dim': probe.actor_obs_dim, 'mirror': mirror, **POLICY_CFG},
                tensorboard_log=tensorboard_log, device='cpu', seed=seed, verbose=verbose)
    return model, venv


def apply_stage(cfg, stage):
    """Settings each stage changes; everything else keeps its value."""
    if stage not in STAGES:
        raise ValueError(stage)
    rnd, cmd = cfg.randomization, cfg.command
    cmd0 = CommandConfig()
    cfg.stage = stage
    straight_only = stage in ('walk', 'speed')
    randomized = stage in ('physics', 'pushes')
    # commands
    cmd.speed_range = (0.05, 0.05)
    cmd.speed_curriculum = stage != 'walk'
    cmd.straight_prob = 1.0 if straight_only else 0.3
    cmd.turn_in_place_prob = 0.0 if straight_only else 0.2
    cmd.backward_prob = 0.0 if straight_only else 0.1
    cmd.sideways_prob = 0.0 if straight_only else 0.1
    cmd.stand_prob = 0.0 if straight_only else 0.1
    cmd.backward_speed = 0.0 if straight_only else cmd0.backward_speed
    cmd.resample_interval = (1e9, 1e9) if straight_only else cmd0.resample_interval
    # physics
    rnd.enabled = randomized
    rnd.physics_curriculum = stage == 'physics'
    rnd.push_velocity = 0.4 if stage == 'pushes' else 0.0
    rnd.push_curriculum = stage == 'pushes'
    rnd.reset_joint_scale = (0.7, 1.3) if randomized else (1.0, 1.0)
    rnd.reset_lin_vel = 0.2 if randomized else 0.0
    rnd.reset_ang_vel = 0.5 if randomized else 0.0


def aggregate_curriculum(states):
    """Combine the per-worker curriculum states into ONE state that is restored into every worker on resume.

    Type-aware (Goal V2 adds nested per-distance dicts; plain np.mean over dicts crashed):
      * float                 -> mean over workers (levels / amplitudes / EMA estimates; as before)
      * list / array          -> element-wise mean (e.g. push_level; as before)
      * int (level index)     -> median, rounded (an index, not a quantity to average)
      * bool                  -> majority
      * dict                  -> recursively, key by key (e.g. success_ema {'0.25': ..., '1.0': ...}); keys missing in
                                 some workers are aggregated over the workers that have them
      * None / str / other    -> first worker's value
    Goal V1 and older states (floats, lists, int goal_level) give the same numbers as before, except that the int
    goal_level stays an int."""
    states = [st for st in states if st is not None]
    if not states:
        return {}
    keys = []
    for st in states:
        keys += [k for k in st if k not in keys]
    out = {}
    for k in keys:
        vals = [st[k] for st in states if k in st]
        out[k] = _aggregate_values(vals)
    return out


def _aggregate_values(vals):
    v0 = vals[0]
    if isinstance(v0, dict):
        return aggregate_curriculum(vals)
    if isinstance(v0, (bool, np.bool_)):
        return bool(sum(bool(v) for v in vals) * 2 >= len(vals))
    if isinstance(v0, (int, np.integer)) and all(isinstance(v, (int, np.integer)) and not isinstance(v, bool) for v in vals):
        return int(round(float(np.median(vals))))
    if isinstance(v0, (float, np.floating, int, np.integer)):
        return float(np.mean([float(v) for v in vals]))
    if isinstance(v0, (list, tuple, np.ndarray)):
        try:
            return np.mean(np.asarray(vals, dtype=float), axis=0).tolist()
        except (TypeError, ValueError):
            return list(v0)
    return v0


def save_curriculum(venv, run_dir):
    """curriculum.json = the aggregated state (restored into every worker by load_curriculum);
    curriculum_workers.json = every worker's raw state (for inspection)."""
    states = venv.env_method('curriculum_state')
    (run_dir / 'curriculum.json').write_text(json.dumps(aggregate_curriculum(states), indent=2))
    (run_dir / 'curriculum_workers.json').write_text(json.dumps(states, indent=1, default=float))


def load_curriculum(venv, run_dir):
    path = run_dir / 'curriculum.json'
    if path.exists():
        venv.env_method('set_curriculum_state', json.loads(path.read_text()))
