#!/usr/bin/env python3
"""Train Blue Bot to walk with PPO, one curriculum stage per run. SIMULATION ONLY.
Meant for the Mac or a cloud machine (the Pi only runs validation and the smoke test).

    python scripts/train.py --run-name walk_v1 --stage walk --timesteps 250000
    python scripts/train.py --run-name speed_v1 --stage speed --resume runs/walk_v1 --timesteps 20000000
    tensorboard --logdir runs

Stages: walk (0.05 m/s straight, nominal physics, no pushes) -> speed -> commands -> physics -> pushes.
Only move on once evaluate.py shows the current stage walking (alternating steps, no falls).

Adapted from "Juan learns to walk" (scripts/train.py), Copyright 2026 Isaac Velez Aguirre, Apache-2.0.
"""
import argparse
import hashlib
import json
import os
import platform
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.environ['PYTHONPATH'] = str(ROOT) + os.pathsep + os.environ.get('PYTHONPATH', '')   # subprocess workers

import mujoco  # noqa: E402
import numpy as np  # noqa: E402
import stable_baselines3 as sb3  # noqa: E402
import torch  # noqa: E402
from stable_baselines3 import PPO  # noqa: E402
from stable_baselines3.common.callbacks import CheckpointCallback, EvalCallback  # noqa: E402
from stable_baselines3.common.monitor import Monitor  # noqa: E402
from stable_baselines3.common.vec_env import DummyVecEnv, SubprocVecEnv, VecNormalize  # noqa: E402

from blue_bot_rl.callbacks import EpisodeStats  # noqa: E402
from blue_bot_rl.config import EnvConfig  # noqa: E402
from blue_bot_rl.env import BlueBotEnv  # noqa: E402
from blue_bot_rl.training import STAGES, apply_stage, load_curriculum, n_steps_for, new_model, save_curriculum  # noqa: E402


def make_env(cfg_dict, rank, seed):
    def _init():
        env = Monitor(BlueBotEnv(cfg_dict))
        env.reset(seed=seed + rank)
        return env
    return _init


def parse_value(text):
    if ',' in text:
        return tuple(parse_value(v) for v in text.split(','))
    if text in ('true', 'false'):
        return text == 'true'
    try:
        return int(text)
    except ValueError:
        return float(text)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--run-name', required=True)
    p.add_argument('--stage', choices=STAGES, required=True)
    p.add_argument('--timesteps', type=int, default=20_000_000)
    p.add_argument('--n-envs', type=int, default=os.cpu_count())
    p.add_argument('--rollout', type=int, default=36864, help='samples per PPO update (Juan: 36864)')
    p.add_argument('--batch-size', type=int, default=4096)
    p.add_argument('--resume', help='run directory of the previous stage')
    p.add_argument('--min-std', type=float, default=0.1, help='with --resume: raise exploration noise to at least this')
    p.add_argument('--lr', type=float)
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--checkpoint-every', type=int, default=50_000, help='timesteps between checkpoints')
    p.add_argument('--eval-every', type=int, default=50_000, help='timesteps between deterministic evaluations')
    p.add_argument('--eval-episodes', type=int, default=5)
    p.add_argument('--runs-dir', type=Path, default=ROOT / 'runs')
    p.add_argument('--check-finite', action='store_true', help='raise on any NaN/Inf in obs, actions, rewards')
    for group in ('reward', 'command', 'robot', 'randomization'):
        p.add_argument(f'--{group}', nargs='*', default=[], metavar='NAME=VALUE')
    args = p.parse_args()

    run_dir = args.runs_dir / args.run_name
    run_dir.mkdir(parents=True, exist_ok=True)
    if args.resume:   # only Blue Bot runs of this project (never Juan's checkpoints or weights)
        rcfg = Path(args.resume) / 'config.json'
        ok = (Path(args.resume) / 'final_model.zip').exists() and rcfg.exists()
        ok = ok and json.loads(rcfg.read_text()).get('robot', {}).get('model_path', '').endswith('blue_bot_rl.xml')
        if not ok:
            raise SystemExit(f'--resume must be a Blue Bot run directory from this project: {args.resume}')
    try:
        import tensorboard  # noqa: F401
        tb_log = str(run_dir)
    except ImportError:
        tb_log = None
        print('tensorboard not installed: training without TensorBoard charts', flush=True)
    cfg = EnvConfig.load(args.resume) if args.resume else EnvConfig()
    apply_stage(cfg, args.stage)
    for group, items in (('rewards', args.reward), ('command', args.command), ('robot', args.robot),
                         ('randomization', args.randomization)):
        for item in items:
            name, value = item.split('=')
            if not hasattr(getattr(cfg, group), name):
                raise SystemExit(f'unknown {group} setting: {name}')
            setattr(getattr(cfg, group), name, parse_value(value))
    (run_dir / 'config.json').write_text(json.dumps(cfg.to_dict(), indent=2))
    (run_dir / 'command.json').write_text(json.dumps({'argv': sys.argv}, indent=2))

    venv = SubprocVecEnv([make_env(cfg.to_dict(), i, args.seed) for i in range(args.n_envs)])
    eval_env = VecNormalize(DummyVecEnv([make_env(cfg.to_dict(), 10_000, args.seed)]), training=False, norm_reward=False)
    if args.resume:
        venv = VecNormalize.load(str(Path(args.resume) / 'vecnormalize.pkl'), venv)
        custom = {'n_steps': n_steps_for(args.n_envs, args.rollout), 'batch_size': args.batch_size}
        if args.lr:
            custom['learning_rate'] = args.lr
        model = PPO.load(Path(args.resume) / 'final_model', env=venv, device='cpu', tensorboard_log=tb_log,
                         custom_objects=custom)
        with torch.no_grad():
            model.policy.log_std.clamp_(min=float(np.log(args.min_std)))
        load_curriculum(venv, Path(args.resume))
    else:
        overrides = {'n_steps': n_steps_for(args.n_envs, args.rollout), 'batch_size': args.batch_size}
        if args.lr:
            overrides['learning_rate'] = args.lr
        model, venv = new_model(cfg, venv, tensorboard_log=tb_log, seed=args.seed, ppo_overrides=overrides)
    eval_env.obs_rms = venv.obs_rms
    probe = BlueBotEnv(cfg.to_dict())
    params = torch.cat([v.flatten().float() for v in model.policy.state_dict().values() if v.is_floating_point()])
    run_info = {'weights': f'resumed from {args.resume}' if args.resume else 'random initialization (seed %d)' % args.seed,
                'initial_policy_param_sha256': hashlib.sha256(params.numpy().tobytes()).hexdigest(),
                'initial_policy_param_count': int(params.numel()),
                'joint_armature_kg_m2': probe.model.dof_armature[probe.dof_idx].round(8).tolist(),
                'n_envs': args.n_envs, 'n_steps_per_env': int(model.n_steps), 'batch_size': int(model.batch_size),
                'timesteps': args.timesteps, 'checkpoint_every': args.checkpoint_every, 'eval_every': args.eval_every,
                'tensorboard': tb_log is not None, 'versions': {'torch': torch.__version__, 'sb3': sb3.__version__,
                                                               'mujoco': mujoco.__version__, 'python': platform.python_version()}}
    (run_dir / 'run_info.json').write_text(json.dumps(run_info, indent=2) + '\n')
    print(f"weights: {run_info['weights']}; armature {run_info['joint_armature_kg_m2'][0]:g} kg m^2; "
          f"{args.n_envs} envs x {model.n_steps} steps per update; logs in {run_dir}", flush=True)
    del probe
    stats = EpisodeStats(check_finite=args.check_finite, summary_path=run_dir / 'training_summary.json')
    per_env = lambda steps: max(steps // args.n_envs, 1)
    callbacks = [
        stats,
        CheckpointCallback(save_freq=per_env(args.checkpoint_every), save_path=str(run_dir / 'checkpoints'),
                           name_prefix='blue_bot', save_vecnormalize=True),
        EvalCallback(eval_env, n_eval_episodes=args.eval_episodes, eval_freq=per_env(args.eval_every),
                     best_model_save_path=str(run_dir), log_path=str(run_dir), deterministic=True),
    ]
    try:
        model.learn(total_timesteps=args.timesteps, callback=callbacks, reset_num_timesteps=not args.resume)
    finally:
        model.save(run_dir / 'final_model')
        venv.save(str(run_dir / 'vecnormalize.pkl'))
        save_curriculum(venv, run_dir)
        print(f'saved {run_dir}', flush=True)
        venv.close()
        s = stats.summary()
        for part in ('whole_run', 'last_20pct_of_episodes'):
            print(f'--- training episodes ({part}) ---')
            for k, v in s[part].items():
                print(f'  {k:28} {v:.4g}' if isinstance(v, float) else f'  {k:28} {v}')


if __name__ == '__main__':
    main()
