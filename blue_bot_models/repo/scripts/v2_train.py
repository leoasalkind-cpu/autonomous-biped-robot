#!/usr/bin/env python3
"""Blue Bot Walking v2: reference-guided residual PPO. SIMULATION ONLY (Mac, local).

    .venv/bin/python scripts/v2_train.py --run-name smoke_v2_50k --timesteps 50000          # smoke test
    .venv/bin/python scripts/v2_train.py --run-name walk_v2 --timesteps 5000000              # real run
    .venv/bin/python scripts/v2_train.py --run-name walk_v2b --resume runs_v2/walk_v2 --timesteps 5000000
    .venv/bin/tensorboard --logdir runs_v2

Runs go to runs_v2/<name> (v1's runs/ is never written). An existing run directory is refused unless
--resume points at it. The policy starts from RANDOM weights; only Blue Bot v2 runs can be resumed.
Saved per run: config_v2.json (complete, reproducible), command.json, run_info.json, the reference used,
checkpoints/ (model + VecNormalize), final_model.zip, vecnormalize.pkl, curriculum.json, episodes.jsonl,
training_summary.json, TensorBoard events (PPO_*/).
"""
import argparse
import hashlib
import json
import os
import platform
import shutil
import time
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.environ['PYTHONPATH'] = str(ROOT) + os.pathsep + os.environ.get('PYTHONPATH', '')

import mujoco  # noqa: E402
import numpy as np  # noqa: E402
import stable_baselines3 as sb3  # noqa: E402
import torch  # noqa: E402
from stable_baselines3 import PPO  # noqa: E402
from stable_baselines3.common.callbacks import CheckpointCallback  # noqa: E402
from stable_baselines3.common.monitor import Monitor  # noqa: E402
from stable_baselines3.common.vec_env import SubprocVecEnv, VecNormalize  # noqa: E402

from blue_bot_rl.training import load_curriculum, save_curriculum  # noqa: E402
from blue_bot_rl.v2.callbacks_v2 import V2Stats  # noqa: E402
from blue_bot_rl.v2.config_v2 import DEFAULT_REFERENCE, V2Config, default_config  # noqa: E402
from blue_bot_rl.v2.env_v2 import BlueBotV2Env  # noqa: E402
from blue_bot_rl.v2.training_v2 import new_model_v2  # noqa: E402

RUNS = ROOT / 'runs_v2'


def env_class(cfg_dict):
    if ((cfg_dict.get('robust') or {}).get('goal') or {}).get('version', 1) >= 3:
        from blue_bot_rl.v2.env_goal3 import BlueBotGoal3Env
        return BlueBotGoal3Env
    if (cfg_dict.get('robust') or {}).get('goal'):
        from blue_bot_rl.v2.env_goal import BlueBotGoalEnv
        return BlueBotGoalEnv
    if cfg_dict.get('robust'):
        from blue_bot_rl.v2.env_robust import BlueBotRobustEnv
        return BlueBotRobustEnv
    return BlueBotV2Env


def make_env(cfg_dict, rank, seed):
    def _init():
        env = Monitor(env_class(cfg_dict)(cfg_dict))
        env.reset(seed=seed + rank)
        return env
    return _init


def resume_point(run_dir):
    """--continue-run: the most advanced saved state of an interrupted run - final_model.zip (saved in `finally`, also on
    Ctrl+C) if it is at least as far as the newest checkpoint, else the newest checkpoint."""
    import zipfile
    def steps(zp):
        with zipfile.ZipFile(zp) as z:
            return int(json.loads(z.read('data'))['num_timesteps'])
    cands = []
    ck = run_dir / 'checkpoints'
    for zp in ck.glob('checkpoint_*k.zip'):
        cands.append((steps(zp), zp, ck / f'{zp.stem}_vecnormalize.pkl', ck / f'{zp.stem}_curriculum.json'))
    if (run_dir / 'final_model.zip').exists() and (run_dir / 'vecnormalize.pkl').exists():
        cands.append((steps(run_dir / 'final_model.zip'), run_dir / 'final_model.zip', run_dir / 'vecnormalize.pkl',
                      run_dir / 'curriculum.json'))
    if not cands:
        raise SystemExit(f'--continue-run: no checkpoint or final_model in {run_dir}')
    cands.sort(key=lambda c: (c[0], c[1].name == 'final_model.zip'))
    return cands[-1]


def dry_run(args, cfg, run_dir):
    """Resume-path / configuration check WITHOUT training: loads the checkpoint, VecNormalize and curriculum into a
    single in-process env, compares observation/action spaces, runs 3 env steps with the loaded policy (no update),
    constructs the callbacks, writes nothing."""
    from stable_baselines3.common.vec_env import DummyVecEnv
    cd = cfg.to_dict()
    cls = env_class(cd)
    venv = DummyVecEnv([make_env(cd, 0, args.seed)])
    checks = {'run_dir_free': args.continue_run or not (run_dir.exists() and any(run_dir.iterdir())), 'env_class': cls.__name__}
    if args.resume or args.continue_run:
        if args.continue_run:
            _, mz, vz, cz = resume_point(run_dir)
            checks['continue_from'] = str(mz)
        else:
            src = Path(args.resume)
            mz, vz, cz = src / 'final_model.zip', src / 'vecnormalize.pkl', src / 'curriculum.json'
        venv = VecNormalize.load(str(vz), venv)
        venv.training = False
        model = PPO.load(str(mz), env=venv, device='cpu')
        if cz.exists():
            venv.env_method('set_curriculum_state', json.loads(cz.read_text()))
        checks['resumed_total_timesteps'] = int(model.num_timesteps)
        checks['obs_space_match'] = model.observation_space.shape == venv.observation_space.shape
        checks['action_space_match'] = model.action_space.shape == venv.action_space.shape
        obs = venv.reset()
        for _ in range(3):
            a, _ = model.predict(obs, deterministic=True)
            obs, _, _, _ = venv.step(a)
        checks['policy_steps_ok'] = bool(np.all(np.isfinite(obs)))
        checks['curriculum_state'] = venv.env_method('curriculum_state')[0]
    g = cd.get('robust', {}).get('goal', {})
    checks.update({'goal_version': g.get('version', 1), 'episode_seconds': cd['base']['episode_seconds'],
                   'v_max': g.get('v_max'), 'accel': g.get('accel'), 'decel': g.get('decel'),
                   'rewards': {k: cd['rewards'][k] for k in ('yaw', 'lateral_offset', 'lateral_velocity', 'slip', 'clearance',
                                                              'joint_limits')},
                   'ankle_min_deg': cd.get('robust', {}).get('ankle_min_deg'), 'timesteps': args.timesteps,
                   'checkpoint_every': args.goal_ckpt_every if args.goal_env else args.checkpoint_every})
    if args.goal_env and g.get('version', 1) >= 3:
        from blue_bot_rl.v2.callbacks_goal3 import GoalV3Checkpoints, GoalV3Stats
        GoalV3Stats()
        GoalV3Checkpoints(run_dir, cd, every=args.goal_ckpt_every, budget_new=args.budget_new, baseline=args.baseline)
        checks['hardware_model'] = cd['robust'].get('hardware_model', {}).get('path')
        checks['goal3'] = {k: cd['robust']['goal3'][k] for k in ('p_velocity', 'gate', 'vel_sigma', 'dist_sigma', 'lat_vel_scale')}
        checks['budget_new'] = args.budget_new
        if args.resume or args.continue_run:
            info = json.loads((run_dir / 'checkpoint_info.json').read_text()) if args.continue_run else None
            origin = info['budget_origin_total_timesteps'] if info else int(model.num_timesteps)
            checks['budget_origin_total'] = origin
            checks['planned_learn_timesteps'] = origin + args.budget_new - int(model.num_timesteps)
            checks['planned_end_total'] = origin + args.budget_new
        checks['n_checkpoints'] = args.budget_new // args.goal_ckpt_every
        checks['baseline'] = args.baseline
    elif args.goal_env:
        from blue_bot_rl.v2.callbacks_goal import GoalCheckpoints, GoalStats
        GoalStats()
        GoalCheckpoints(run_dir, cd, every=args.goal_ckpt_every, eval_rand=args.goal_eval_rand, eval_back=args.goal_eval_back)
        checks['n_checkpoints'] = args.timesteps // args.goal_ckpt_every
    venv.close()
    print('DRY RUN (no training, nothing written):\n' + json.dumps(checks, indent=1, default=str))
    ok = checks['run_dir_free'] and checks.get('obs_space_match', True) and checks.get('policy_steps_ok', True)
    print('DRY RUN OK' if ok else 'DRY RUN FAILED')
    return ok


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
    p.add_argument('--timesteps', type=int, required=True)
    p.add_argument('--n-envs', type=int, default=min(os.cpu_count() or 4, 10))
    p.add_argument('--rollout', type=int, default=20480, help='samples per PPO update')
    p.add_argument('--batch-size', type=int, default=4096)
    p.add_argument('--lr', type=float)
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--reference', default=str(DEFAULT_REFERENCE))
    p.add_argument('--resume', help='a runs_v2/<name> directory to continue from')
    p.add_argument('--checkpoint-every', type=int, default=250_000)
    p.add_argument('--check-finite', action='store_true')
    p.add_argument('--runs-dir', type=Path, default=RUNS)
    for group in ('residual', 'rewards', 'randomization', 'robust'):
        p.add_argument(f'--{group}', nargs='*', default=[], metavar='NAME=VALUE')
    p.add_argument('--goal-env', action='store_true', help='target reaching (0.25 -> 0.5 -> 1.0 m) on top of the robust '
                   'hardware model (blue_bot_rl/v2/env_goal.py); use with --resume')
    p.add_argument('--episode-seconds', type=float, default=40.0, help='--goal-env episode length')
    p.add_argument('--goal-ckpt-every', type=int, default=250_000, help='--goal-env: checkpoint + quick eval every N NEW steps')
    p.add_argument('--goal-eval-rand', type=int, default=6, help='--goal-env quick eval: randomized trials per target')
    p.add_argument('--goal-eval-back', type=int, default=4, help='--goal-env quick eval: backward-fall trials per target')
    p.add_argument('--no-select', action='store_true', help='--goal-env: skip the best-checkpoint selection at the end')
    p.add_argument('--goal-version', type=int, choices=(1, 2, 3), help='--goal-env behaviour (default: keep the resumed '
                   'config\'s; 2 = fitted backward-fall physics + physics level + mixed distances + heading terms; 3 = Goal V3 '
                   'velocity control: command sequences, gait gate stop, mm/s tracking, blue_bot_rl/v2/env_goal3.py)')
    p.add_argument('--hardware-model', help='Goal V3: hardware-model JSON (default models/hardware/hw_model_v3_initial.json)')
    p.add_argument('--budget-new', type=int, help='Goal V3: total NEW timesteps of this run (default --timesteps); with '
                   '--continue-run only the remainder up to origin + budget is trained')
    p.add_argument('--baseline', help='Goal V3: policy dir evaluated once on the checkpoint seeds and used for vs_v2/* '
                   '(default: the --resume dir)')
    p.add_argument('--continue-run', action='store_true', help='Goal V3: continue an INTERRUPTED run in runs_v2/<run-name> '
                   'from its newest saved state, keeping the budget origin, checkpoint names and seeds')
    p.add_argument('--dry-run', action='store_true', help='build config, resume model, envs and callbacks, check them, '
                   'then EXIT before any PPO update (nothing is written)')
    p.add_argument('--robust-env', action='store_true', help='robust fine-tuning: real single-bus timing, servo '
                   'variation, anti-shuffle reward (blue_bot_rl/v2/env_robust.py); use with --resume')
    args = p.parse_args()

    ref = json.loads(Path(args.reference).read_text())
    if not ref.get('report', {}).get('passed'):
        raise SystemExit(f'{args.reference} is not a validated reference: run scripts/v2_reference_search.py first')
    run_dir = args.runs_dir / args.run_name
    args.budget_new = args.budget_new or args.timesteps
    args.baseline = args.baseline or args.resume
    if args.continue_run:
        if not (run_dir / 'checkpoint_info.json').exists():
            raise SystemExit(f'--continue-run: {run_dir} is not a started Goal V3 run (no checkpoint_info.json)')
        args.baseline = args.baseline or json.loads((run_dir / 'checkpoint_info.json').read_text()).get('baseline')
    elif run_dir.exists() and (not args.resume or Path(args.resume).resolve() != run_dir.resolve()):
        if any(run_dir.iterdir()):
            raise SystemExit(f'{run_dir} already exists: choose a new --run-name (existing policies are never overwritten)')
    if not args.dry_run:
        run_dir.mkdir(parents=True, exist_ok=True)
    if args.continue_run:
        cfg = V2Config.load(run_dir)                      # the run's own config (hardware model included), unchanged
    elif args.resume:
        src = Path(args.resume)
        if not ((src / 'config_v2.json').exists() and (src / 'final_model.zip').exists()):
            raise SystemExit(f'--resume must be a Blue Bot v2 run directory: {src}')
        cfg = V2Config.load(src)
    else:
        cfg = default_config(args.reference)
    if args.goal_env and args.continue_run:
        args.robust_env = False                           # nothing to re-apply: keep the saved config exactly
    elif args.goal_env and args.goal_version == 3:
        from blue_bot_rl.v2.env_goal3 import make_goal3
        make_goal3(cfg, hw=args.hardware_model, episode_seconds=args.episode_seconds)
        args.robust_env = False                           # make_goal3 already applied the robust + hardware model
    elif args.goal_env:
        from blue_bot_rl.v2.env_goal import make_goal
        make_goal(cfg, episode_seconds=args.episode_seconds, version=args.goal_version)
        args.robust_env = True
    if args.robust_env:
        from blue_bot_rl.v2.env_robust import ROBUST_DEFAULTS, make_robust
        rob = {}
        for item in args.robust:
            name, value = item.split('=')
            if name not in ROBUST_DEFAULTS:
                raise SystemExit(f'unknown robust setting: {name}')
            rob[name] = parse_value(value)
        if not args.goal_env:
            make_robust(cfg, rob)
        else:
            cfg.robust.update(rob)
    elif args.robust:
        raise SystemExit('--robust settings need --robust-env')
    for group, items in (('residual', args.residual), ('rewards', args.rewards), ('randomization', args.randomization)):
        target = cfg.base.randomization if group == 'randomization' else getattr(cfg, group)
        for item in items:
            name, value = item.split('=')
            if not hasattr(target, name):
                raise SystemExit(f'unknown {group} setting: {name}')
            setattr(target, name, parse_value(value))
    if args.dry_run:
        return dry_run(args, cfg, run_dir)
    stamp = time.strftime('%Y%m%d_%H%M%S')
    if args.continue_run:                                 # never rewrite the run's config / command / reference
        (run_dir / f'command_continue_{stamp}.json').write_text(json.dumps({'argv': sys.argv}, indent=2))
    else:
        (run_dir / 'config_v2.json').write_text(json.dumps(cfg.to_dict(), indent=2))
        (run_dir / 'command.json').write_text(json.dumps({'argv': sys.argv}, indent=2))
        shutil.copy(args.reference, run_dir / 'stepping_reference.json')
    is_v3 = args.goal_env and (cfg.robust.get('goal') or {}).get('version', 1) >= 3
    tb_log = str(run_dir)

    n_steps = max(1, args.rollout // args.n_envs)
    venv = SubprocVecEnv([make_env(cfg.to_dict(), i, args.seed) for i in range(args.n_envs)])
    if args.resume or args.continue_run:
        if args.continue_run:
            _, mz, vz, cz = resume_point(run_dir)
        else:
            src = Path(args.resume)
            mz, vz, cz = src / 'final_model.zip', src / 'vecnormalize.pkl', src / 'curriculum.json'
        venv = VecNormalize.load(str(vz), venv)
        custom = {'n_steps': n_steps, 'batch_size': args.batch_size}
        if args.lr:
            custom['learning_rate'] = args.lr
        model = PPO.load(str(mz), env=venv, device='cpu', tensorboard_log=tb_log, custom_objects=custom)
        if cz.exists():
            venv.env_method('set_curriculum_state', json.loads(cz.read_text()))
        weights = f'resumed from {mz}'
    else:
        model, venv = new_model_v2(cfg, venv, n_steps, args.batch_size, tensorboard_log=tb_log, seed=args.seed, lr=args.lr)
        weights = f'random initialization (seed {args.seed})'
    params = torch.cat([v.flatten().float() for v in model.policy.state_dict().values() if v.is_floating_point()])
    probe = env_class(cfg.to_dict())(cfg.to_dict())
    info = {'weights': weights, 'env': type(probe).__name__, 'initial_policy_param_sha256': hashlib.sha256(params.numpy().tobytes()).hexdigest(),
            'n_envs': args.n_envs, 'n_steps_per_env': int(model.n_steps), 'batch_size': int(model.batch_size),
            'timesteps': args.timesteps, 'actor_obs_dim': probe.actor_obs_dim, 'privileged_obs_dim': probe.privileged_obs_dim,
            'reference': cfg.reference.to_dict(), 'reference_file_sha256': hashlib.sha256(Path(args.reference).read_bytes()).hexdigest(),
            'simulation_only': True,
            'versions': {'torch': torch.__version__, 'sb3': sb3.__version__, 'mujoco': mujoco.__version__,
                         'python': platform.python_version()}}
    learn_steps = args.timesteps
    if is_v3:                                             # budget = NEW steps counted from the run's origin
        if args.continue_run:
            ci = json.loads((run_dir / 'checkpoint_info.json').read_text())
            learn_steps = int(ci['budget_end_total_timesteps']) - int(model.num_timesteps)
            if learn_steps <= 0:
                raise SystemExit(f'budget already complete: {int(model.num_timesteps):,} >= {ci["budget_end_total_timesteps"]:,}')
        else:
            learn_steps = args.budget_new
        info.update({'budget_new': args.budget_new, 'learn_timesteps_this_invocation': learn_steps,
                     'start_total_timesteps': int(model.num_timesteps), 'hardware_model': cfg.robust.get('hardware_model', {}).get('path')})
    (run_dir / (f'run_info_continue_{stamp}.json' if args.continue_run else 'run_info.json')).write_text(json.dumps(info, indent=2) + '\n')
    print(f'{weights}; {args.n_envs} envs x {model.n_steps} steps per update; logs in {run_dir}', flush=True)
    stats = V2Stats(run_dir, check_finite=args.check_finite)
    ckpt = CheckpointCallback(save_freq=max(args.checkpoint_every // args.n_envs, 1), save_path=str(run_dir / 'checkpoints'),
                              name_prefix='blue_bot_v2', save_vecnormalize=True)
    callbacks = [stats, ckpt]
    if is_v3:
        from blue_bot_rl.v2.callbacks_goal3 import GoalV3Checkpoints, GoalV3Stats
        callbacks = [stats, GoalV3Stats(), GoalV3Checkpoints(run_dir, cfg.to_dict(), every=args.goal_ckpt_every,
                                                             budget_new=args.budget_new, baseline=args.baseline)]
        print(f'Goal V3 run: start {int(model.num_timesteps):,} total timesteps; this invocation trains {learn_steps:,} '
              f'(budget {args.budget_new:,} new); checkpoint + eval every {args.goal_ckpt_every:,} new steps -> '
              f'{run_dir}/progress.csv', flush=True)
    elif args.goal_env:
        from blue_bot_rl.v2.callbacks_goal import GoalCheckpoints, GoalStats
        callbacks = [stats, GoalStats(), GoalCheckpoints(run_dir, cfg.to_dict(), every=args.goal_ckpt_every,
                                                         eval_rand=args.goal_eval_rand, eval_back=args.goal_eval_back)]
        print(f'goal run: resumed at {int(model.num_timesteps)} total timesteps; checkpoint + held-out eval every '
              f'{args.goal_ckpt_every} new steps -> {run_dir}/progress.csv', flush=True)
    try:
        model.learn(total_timesteps=learn_steps, callback=callbacks, reset_num_timesteps=not (args.resume or args.continue_run))
    finally:
        model.save(run_dir / 'final_model')
        venv.save(str(run_dir / 'vecnormalize.pkl'))
        try:                                     # each finalization step on its own: one failure must not lose the rest
            save_curriculum(venv, run_dir)
        except Exception as e:                   # noqa: BLE001
            print(f'WARNING: curriculum not saved ({type(e).__name__}: {e})', flush=True)
        s = stats.summary()
        (run_dir / 'training_summary.json').write_text(json.dumps(s, indent=2) + '\n')
        try:
            venv.close()
        except Exception as e:                   # noqa: BLE001
            print(f'WARNING: venv.close failed ({e})', flush=True)
        print(f'saved {run_dir}', flush=True)
        if args.goal_env and not args.no_select and (run_dir / 'progress.csv').exists():
            import subprocess
            if is_v3:                            # gated selection: the baseline competes, NO IMPROVEMENT is possible
                sel = [sys.executable, str(ROOT / 'scripts' / 'v31_select.py'), str(run_dir)]
                if args.baseline:
                    sel += ['--baseline', str(args.baseline)]
            else:
                sel = [sys.executable, str(ROOT / 'scripts' / 'v2_select_goal.py'), str(run_dir)]
                if args.resume:                  # compare against the policy this run continued from
                    sel += ['--baseline', str(args.resume)]
            try:                                 # weights are already saved; a selection failure must not affect them
                subprocess.run(sel, check=False)
            except Exception as e:               # noqa: BLE001
                print(f'WARNING: selection failed ({e}); run it separately', flush=True)
        for part in ('whole_run', 'last_20pct_of_episodes'):
            print(f'--- training episodes ({part}) ---')
            for k, v in s[part].items():
                print(f'  {k:28} {v:.4g}' if isinstance(v, float) else f'  {k:28} {v}')


if __name__ == '__main__':
    main()
