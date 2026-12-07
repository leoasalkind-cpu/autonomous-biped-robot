#!/usr/bin/env python3
"""PPO smoke test on the Pi (small rollout/batch): the full pipeline runs, everything stays finite,
and a reproducible config + checkpoint are saved. SIMULATION ONLY. NOT a training run.

    .venv/bin/python scripts/smoke_test.py            # 2 envs x 256 steps x 4 updates = 2048 steps
"""
import argparse
import hashlib
import json
import platform
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import mujoco  # noqa: E402
import stable_baselines3  # noqa: E402
import torch  # noqa: E402
from stable_baselines3 import PPO  # noqa: E402
from stable_baselines3.common.monitor import Monitor  # noqa: E402
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize  # noqa: E402

from blue_bot_rl import robot as R  # noqa: E402
from blue_bot_rl.callbacks import EpisodeStats  # noqa: E402
from blue_bot_rl.config import EnvConfig  # noqa: E402
from blue_bot_rl.env import BlueBotEnv  # noqa: E402
from blue_bot_rl.training import POLICY_CFG, PPO_CFG, apply_stage, new_model, save_curriculum  # noqa: E402


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def env_determinism(cfg, seed=7, steps=50):
    """Two environments, same seed and actions -> identical observations and rewards."""
    rng = np.random.default_rng(seed)
    actions = rng.uniform(-0.3, 0.3, (steps, 8))
    traces = []
    for _ in range(2):
        env = BlueBotEnv(cfg.to_dict())
        obs, _ = env.reset(seed=seed)
        tr = [obs]
        for a in actions:
            obs, r, term, trunc, _ = env.step(a)
            tr.append(np.append(obs, r))
            if term or trunc:
                obs, _ = env.reset(seed=seed + 1)
        traces.append(np.concatenate([np.ravel(x) for x in tr]))
    return bool(np.array_equal(traces[0], traces[1]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--n-envs', type=int, default=2)
    ap.add_argument('--n-steps', type=int, default=256)
    ap.add_argument('--batch-size', type=int, default=128)
    ap.add_argument('--n-epochs', type=int, default=2)
    ap.add_argument('--updates', type=int, default=4)
    ap.add_argument('--seed', type=int, default=0)
    a = ap.parse_args()

    cfg = EnvConfig()
    apply_stage(cfg, 'walk')
    stamp = datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S')
    run_dir = ROOT / 'runs' / f'smoke_walk_{stamp}'
    run_dir.mkdir(parents=True)
    ppo_overrides = {'n_steps': a.n_steps, 'batch_size': a.batch_size, 'n_epochs': a.n_epochs}
    total = a.n_envs * a.n_steps * a.updates
    try:
        commit = subprocess.run(['git', '-C', str(ROOT), 'rev-parse', 'HEAD'], capture_output=True, text=True).stdout.strip()
    except OSError:
        commit = ''
    reproduce = {
        'command': f'.venv/bin/python scripts/smoke_test.py --n-envs {a.n_envs} --n-steps {a.n_steps} '
                   f'--batch-size {a.batch_size} --n-epochs {a.n_epochs} --updates {a.updates} --seed {a.seed}',
        'seed': a.seed, 'stage': 'walk', 'total_timesteps': total, 'ppo': {**PPO_CFG, **ppo_overrides},
        'policy': {k: str(v) if k == 'activation_fn' else v for k, v in POLICY_CFG.items()},
        'weights': 'random initialization (no pretrained weights)',
        'versions': {'python': platform.python_version(), 'torch': torch.__version__, 'sb3': stable_baselines3.__version__,
                     'mujoco': mujoco.__version__, 'numpy': np.__version__, 'machine': platform.machine()},
        'inputs': {'training_model': str(R.TRAINING_MODEL), 'training_model_sha256': sha(R.TRAINING_MODEL),
                   'calibration_sha256': sha(R.CALIBRATION_COPY)},
        'git_commit_of_repo': commit}
    (run_dir / 'config.json').write_text(json.dumps(cfg.to_dict(), indent=2) + '\n')
    (run_dir / 'reproduce.json').write_text(json.dumps(reproduce, indent=2) + '\n')

    torch.manual_seed(a.seed)
    venv = DummyVecEnv([lambda i=i: Monitor(BlueBotEnv(cfg.to_dict())) for i in range(a.n_envs)])
    venv.seed(a.seed)
    model, venv = new_model(cfg, venv, seed=a.seed, ppo_overrides=ppo_overrides, verbose=0)
    params_before = {k: v.clone() for k, v in model.policy.state_dict().items()}
    stats = EpisodeStats(check_finite=True)
    t0 = time.time()
    model.learn(total_timesteps=total, callback=stats)
    seconds = time.time() - t0
    params_after = model.policy.state_dict()
    params_finite = all(torch.isfinite(v).all().item() for v in params_after.values() if v.is_floating_point())
    changed = any(not torch.equal(params_before[k], params_after[k]) for k in params_before if params_before[k].is_floating_point())
    losses = stats.train_values
    loss_keys = ('train/loss', 'train/policy_gradient_loss', 'train/value_loss', 'train/entropy_loss', 'train/approx_kl')
    losses_finite = bool(losses) and all(np.isfinite(v[k]) for v in losses for k in loss_keys if k in v)
    model.save(run_dir / 'final_model')
    venv.save(str(run_dir / 'vecnormalize.pkl'))
    save_curriculum(venv, run_dir)

    # reload: same deterministic action for the same observation
    probe = BlueBotEnv(cfg.to_dict())
    obs, _ = probe.reset(seed=123)
    norm_obs = venv.normalize_obs(obs[None])
    act1, _ = model.predict(norm_obs, deterministic=True)
    reloaded = PPO.load(run_dir / 'final_model', device='cpu')
    vn = VecNormalize.load(str(run_dir / 'vecnormalize.pkl'), DummyVecEnv([lambda: BlueBotEnv(cfg.to_dict())]))
    act2, _ = reloaded.predict(vn.normalize_obs(obs[None]), deterministic=True)
    reload_same = bool(np.allclose(act1, act2))
    deterministic_env = env_determinism(cfg)

    report = {
        'run_dir': str(run_dir), 'timesteps': int(model.num_timesteps), 'seconds': round(seconds, 1),
        'env_steps_per_second': round(model.num_timesteps / seconds, 1),
        'nonfinite_counts': stats.nonfinite, 'steps_checked': stats.steps_checked,
        'losses_per_update': losses, 'losses_finite': losses_finite,
        'parameters_finite': params_finite, 'parameters_changed': changed,
        'episodes': {k: (v if k != 'lengths' else {'n': len(v), 'mean': float(np.mean(v)) if v else None,
                                                   'min': min(v) if v else None, 'max': max(v) if v else None})
                     for k, v in stats.episodes.items()},
        'reload_gives_same_action': reload_same, 'env_deterministic_same_seed': deterministic_env,
        'files': sorted(p.name for p in run_dir.iterdir())}
    ok = (not any(stats.nonfinite.values()) and losses_finite and params_finite and changed and reload_same
          and deterministic_env)
    report['passed'] = ok
    (run_dir / 'smoke_report.json').write_text(json.dumps(report, indent=2) + '\n')
    (ROOT / 'results' / 'smoke_report.json').write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps({k: v for k, v in report.items() if k != 'losses_per_update'}, indent=2))
    print('last update losses:', losses[-1] if losses else None)
    print('SMOKE TEST', 'PASSED' if ok else 'FAILED')
    return 0 if ok else 1


if __name__ == '__main__':
    sys.exit(main())
