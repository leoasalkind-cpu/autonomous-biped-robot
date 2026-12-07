"""Held-out evaluation shared by evaluate_checkpoints.py and the in-training walking evaluation.

Episodes use fixed seeds HELDOUT_SEED0.. (never used to seed training), the run's own command and physics,
and the deterministic policy. walking_score() ranks policies by actual walking, not reward.
"""
import numpy as np

HELDOUT_SEED0 = 900_000
_CACHE = {}


def run_episodes(task):
    """Worker: (model_path, vecnormalize_path, cfg_dict, seconds, seeds) -> list of episode metric dicts."""
    model_path, vn_path, cfg_dict, seconds, seeds = task
    from stable_baselines3 import PPO
    from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize

    from blue_bot_rl.config import EnvConfig
    from blue_bot_rl.env import BlueBotEnv
    cfg = EnvConfig.from_dict(cfg_dict)
    cfg.episode_seconds = seconds
    key = (model_path, vn_path, seconds)
    if key not in _CACHE:
        _CACHE.clear()
        vn = VecNormalize.load(vn_path, DummyVecEnv([lambda: BlueBotEnv(cfg.to_dict())]))
        vn.training = False
        _CACHE[key] = (PPO.load(model_path, device='cpu'), vn, BlueBotEnv(cfg.to_dict()))
    model, vn, env = _CACHE[key]
    speed = cfg.command.speed_range[1]
    out = []
    for s in seeds:
        obs, _ = env.reset(seed=s, options={'speed': speed})
        while True:
            act, _ = model.predict(vn.normalize_obs(obs[None]), deterministic=True)
            obs, _, term, trunc, info = env.step(act[0])
            if term or trunc:
                out.append({'seed': s, **{k: float(v) for k, v in info['episode_metrics'].items()}})
                break
    return out


def walking_score(summary, command_mps):
    """In [0, 1]: survival x speed reached (capped at the command) x alternating share x share of episodes
    without leg contact x slip factor 1 / (1 + stance slip per metre walked). Standing, sliding, shuffling,
    falling or colliding all score low regardless of reward."""
    if not summary.get('episodes'):
        return 0.0
    speed = float(np.clip(summary['mean_forward_speed_mps'] / max(command_mps, 1e-6), 0.0, 1.0))
    no_contact = 1.0 - summary['episodes_with_leg_contact'] / summary['episodes']
    slip = 1.0 / (1.0 + max(summary['stance_slip_per_forward_m'], 0.0)) if summary['mean_forward_m'] > 0 else 0.0
    return float(summary['survival_rate'] * speed * summary['mean_alternating_share'] * no_contact * slip)
