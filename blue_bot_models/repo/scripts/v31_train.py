#!/usr/bin/env python3
"""Goal V3.1 training: speed control + stopping on top of Goal V2 WITHOUT forgetting how to walk. SIMULATION ONLY.
The user runs this command; it is never started automatically.

What is different from the Goal V3 run (evidence: results/v31/GOAL_V3_POSTMORTEM.md):
  * environment blue_bot_rl/v2/env_goal31.py: bounded new penalties (reward scale >= 0.67), Goal V2's progress at
    level 0, gait gate / velocity sequences / new terms introduced gradually by an introduction LEVEL, >= 60 % Goal V2
    goal tasks, physics level frozen at 1.0, ankle floor barrier; same observation / action interface;
  * PPO: learning rate 3e-5 (was 3e-4), clip 0.1 (0.2), target KL 0.01 (0.02), critic warm-up (actor frozen for the first
    2 rollouts);
  * protected evaluation gate every --ckpt-every new steps against Goal V2 on identical seeds: the level only rises
    while Goal V2's gait, balance and safety are preserved; 2 consecutive failures STOP the run;
  * BUDGET GUARD: more than --pilot-max (500k) new steps is refused unless --approved-by points at a v31_select.py
    report that approved continued training (a checkpoint that preserves Goal V2).

    .venv/bin/python scripts/v31_train.py --run-name walk_v31_pilot --timesteps 500000 --dry-run      # checks only
    .venv/bin/python scripts/v31_train.py --run-name walk_v31_pilot --timesteps 500000                # the pilot
Every previous run, checkpoint and model is read-only here; an existing run directory is refused.
"""
import argparse
import hashlib
import json
import os
import platform
import shutil
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.environ['PYTHONPATH'] = str(ROOT) + os.pathsep + os.environ.get('PYTHONPATH', '')

import mujoco  # noqa: E402
import numpy as np  # noqa: E402
import stable_baselines3 as sb3  # noqa: E402
import torch  # noqa: E402
from stable_baselines3 import PPO  # noqa: E402
from stable_baselines3.common.monitor import Monitor  # noqa: E402
from stable_baselines3.common.vec_env import DummyVecEnv, SubprocVecEnv, VecNormalize  # noqa: E402

from blue_bot_rl.training import save_curriculum  # noqa: E402
from blue_bot_rl.v2.callbacks_goal3 import GoalV3Stats  # noqa: E402
from blue_bot_rl.v2.callbacks_goal31 import CriticWarmup, GoalV31Gate  # noqa: E402
from blue_bot_rl.v2.callbacks_v2 import V2Stats  # noqa: E402
from blue_bot_rl.v2.config_v2 import V2Config  # noqa: E402
from blue_bot_rl.v2.env_goal3 import make_goal3  # noqa: E402
from blue_bot_rl.v2.env_goal31 import BlueBotGoal31Env, make_goal31  # noqa: E402

RUNS = ROOT / 'runs_v2'
V2_BEST = RUNS / 'walk_v2_goal2_5m' / 'best_goal_policy'


def make_env(cfg_d, rank, seed):
    def _init():
        env = Monitor(BlueBotGoal31Env(cfg_d))
        env.reset(seed=seed + rank)
        return env
    return _init


def source_files(resume):
    """--resume: a policy directory (final_model.zip, vecnormalize.pkl, curriculum.json, config_v2.json) or a checkpoint
    .zip with its _vecnormalize.pkl / _curriculum.json / _config.json."""
    p = Path(resume)
    if p.is_dir():
        return p / 'final_model.zip', p / 'vecnormalize.pkl', p / 'curriculum.json', p / 'config_v2.json'
    stem = p.with_suffix('')
    return p, Path(f'{stem}_vecnormalize.pkl'), Path(f'{stem}_curriculum.json'), Path(f'{stem}_config.json')


def check_approval(args):
    if args.timesteps <= args.pilot_max:
        return f'pilot ({args.timesteps:,} <= {args.pilot_max:,} new steps)'
    if not args.approved_by:
        raise SystemExit(f'{args.timesteps:,} new steps > pilot limit {args.pilot_max:,}: refused. Run the pilot, then '
                         'scripts/v31_select.py on it, and pass --approved-by <selection dir>/report.json if it approves.')
    rep = json.loads(Path(args.approved_by).read_text())
    if not rep.get('continue_training_approved'):
        raise SystemExit(f'{args.approved_by} does NOT approve continued training (no checkpoint preserved Goal V2): refused.')
    ok = [str(Path(rep['run']) / 'checkpoints' / f'{c}.zip') for c in rep['preserving_candidates']]
    if str(Path(args.resume).resolve()) not in [str(Path(o).resolve()) for o in ok]:
        raise SystemExit('--resume must be one of the checkpoints the report approved:\n  ' + '\n  '.join(ok))
    return f'approved by {args.approved_by}'


def ppo_overrides(args, n_steps):
    return {'learning_rate': args.lr, 'clip_range': args.clip_range, 'target_kl': args.target_kl, 'n_epochs': args.n_epochs,
            'n_steps': n_steps, 'batch_size': args.batch_size}


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--run-name', required=True)
    p.add_argument('--timesteps', type=int, required=True, help='NEW timesteps of this run')
    p.add_argument('--resume', default=str(V2_BEST))
    p.add_argument('--baseline', default=str(V2_BEST), help='policy every checkpoint must preserve (protected gate)')
    p.add_argument('--hardware-model', help='hardware-model JSON (default models/hardware/hw_model_v3_initial.json)')
    p.add_argument('--n-envs', type=int, default=10)
    p.add_argument('--rollout', type=int, default=20480)
    p.add_argument('--batch-size', type=int, default=4096)
    p.add_argument('--lr', type=float, default=3e-5)
    p.add_argument('--clip-range', type=float, default=0.1)
    p.add_argument('--target-kl', type=float, default=0.01)
    p.add_argument('--n-epochs', type=int, default=5)
    p.add_argument('--critic-warmup', type=int, default=40960, help='new steps with the actor frozen')
    p.add_argument('--ckpt-every', type=int, default=100_000)
    p.add_argument('--level-start', type=float, help='introduction level at the start (default 0, or the resumed V3.1 checkpoint\'s)')
    p.add_argument('--level-step', type=float, default=0.1)
    p.add_argument('--level-max', type=float, default=0.3)
    p.add_argument('--max-fails', type=int, default=2)
    p.add_argument('--pilot-max', type=int, default=500_000)
    p.add_argument('--approved-by', help='v31_select.py report.json approving continued training (needed above --pilot-max)')
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--dry-run', action='store_true', help='build and check everything, then EXIT before any PPO update')
    p.add_argument('--dry-run-gate', action='store_true', help='with --dry-run: also run the protected evaluation of the '
                   'baseline against itself (simulation, ~1 min)')
    a = p.parse_args()
    approval = check_approval(a)
    run_dir = RUNS / a.run_name
    if run_dir.exists() and any(run_dir.iterdir()):
        raise SystemExit(f'{run_dir} already exists: choose a new --run-name (nothing is ever overwritten)')
    mz, vz, cz, cfgz = source_files(a.resume)
    for f in (mz, vz):
        if not f.exists():
            raise SystemExit(f'missing {f}')
    src_cfg = json.loads(cfgz.read_text()) if cfgz.exists() else None
    if src_cfg is None:
        raise SystemExit(f'missing {cfgz}')
    cur = json.loads(cz.read_text()) if cz.exists() else {}
    if a.level_start is None:                                     # continuing a V3.1 checkpoint keeps its level
        a.level_start = float(cur.get('v31_level', 0.0))
    cfg = V2Config.from_dict(src_cfg)
    if 'goal31' in src_cfg.get('robust', {}):                     # continuing a V3.1 checkpoint: keep its config
        cfg.robust['goal31']['level'] = a.level_start
    else:
        make_goal31(cfg, hw=a.hardware_model, overrides={'level': a.level_start})
    cfg_d = cfg.to_dict()
    ev = V2Config.load(Path(a.baseline))                          # evaluation env: identical to scripts/v31_select.py
    make_goal3(ev)
    eval_cfg_d = ev.to_dict()
    n_steps = max(1, a.rollout // a.n_envs)
    over = ppo_overrides(a, n_steps)
    if a.dry_run:
        venv = VecNormalize.load(str(vz), DummyVecEnv([make_env(cfg_d, 0, a.seed)]))
        venv.training = False
        model = PPO.load(str(mz), env=venv, device='cpu', custom_objects=over)
        if cz.exists():
            venv.env_method('set_curriculum_state', json.loads(cz.read_text()))
        from stable_baselines3.common.logger import configure
        model.set_logger(configure(None, []))             # in-memory logger only (nothing written)
        model._update_learning_rate(model.policy.optimizer)
        obs = venv.reset()
        for _ in range(3):
            act, _ = model.predict(obs, deterministic=True)
            obs, _, _, _ = venv.step(act)
        st = venv.env_method('curriculum_state')[0]
        checks = {'approval': approval, 'run_dir_free': not (run_dir.exists() and any(run_dir.iterdir())), 'resume': str(mz),
                  'resumed_total_timesteps': int(model.num_timesteps), 'env_class': 'BlueBotGoal31Env',
                  'obs_space_match': model.observation_space.shape == venv.observation_space.shape,
                  'action_space_match': model.action_space.shape == venv.action_space.shape,
                  'policy_steps_finite': bool(np.all(np.isfinite(obs))),
                  'ppo': {'learning_rate_now': model.policy.optimizer.param_groups[0]['lr'], 'clip_range': float(model.clip_range(1.0)),
                          'target_kl': model.target_kl, 'n_epochs': model.n_epochs, 'n_steps_per_env': model.n_steps,
                          'batch_size': model.batch_size, 'std': float(torch.exp(model.policy.log_std).mean())},
                  'curriculum_state': st, 'goal31': cfg_d['robust']['goal31'],
                  'schedule': {'new_steps': a.timesteps, 'checkpoints': a.timesteps // a.ckpt_every, 'critic_warmup_steps': a.critic_warmup,
                               'level': f'{a.level_start} +{a.level_step} per PASS (max {a.level_max}), -{a.level_step} per FAIL; '
                                        f'{a.max_fails} consecutive FAILs stop the run'},
                  'baseline': a.baseline}
        CriticWarmup(a.critic_warmup)
        gate = GoalV31Gate(run_dir, eval_cfg_d, a.baseline, every=a.ckpt_every, budget_new=a.timesteps, level0=a.level_start,
                           level_step=a.level_step, level_max=a.level_max, max_fails=a.max_fails, train_cfg_d=cfg_d)
        if a.dry_run_gate:
            import multiprocessing as mp
            from blue_bot_rl.v2 import selection as S
            with mp.get_context('spawn').Pool(10) as pool:
                r = S.evaluate(pool, {'baseline': (str(Path(a.baseline) / 'final_model.zip'), str(Path(a.baseline) / 'vecnormalize.pkl')),
                                      'resume': (str(mz), str(vz))}, eval_cfg_d, gate.seeds)
            chk = S.check(r['resume'], r['baseline'], S.QUICK_TOL)
            checks['protected_gate_on_resume_policy'] = chk
            checks['protected_baseline_core'] = {k: r['baseline']['core_randomized_1.0'][k] for k in ('success', 'unsafe', 'forward_m', 'alt_per_s', 'clear_mm')}
        venv.close()
        ok = checks['run_dir_free'] and checks['obs_space_match'] and checks['action_space_match'] and checks['policy_steps_finite'] \
            and abs(checks['ppo']['learning_rate_now'] - a.lr) < 1e-12 and checks.get('protected_gate_on_resume_policy', {'eligible': True})['eligible']
        print('DRY RUN (no PPO update, nothing written):\n' + json.dumps(checks, indent=1, default=str))
        print('DRY RUN OK' if ok else 'DRY RUN FAILED')
        sys.exit(0 if ok else 1)

    run_dir.mkdir(parents=True, exist_ok=True)
    stamp = time.strftime('%Y%m%d_%H%M%S')
    (run_dir / 'config_v2.json').write_text(json.dumps(cfg_d, indent=2))
    (run_dir / 'command.json').write_text(json.dumps({'argv': sys.argv, 'started': stamp, 'approval': approval}, indent=2))
    ref = ROOT / 'models' / 'v2' / 'stepping_reference.json'
    if ref.exists():
        shutil.copy(ref, run_dir / 'stepping_reference.json')
    venv = VecNormalize.load(str(vz), SubprocVecEnv([make_env(cfg_d, i, a.seed) for i in range(a.n_envs)]))
    model = PPO.load(str(mz), env=venv, device='cpu', tensorboard_log=str(run_dir), custom_objects=over)
    if cz.exists():
        venv.env_method('set_curriculum_state', json.loads(cz.read_text()))
    params = torch.cat([v.flatten().float() for v in model.policy.state_dict().values() if v.is_floating_point()])
    info = {'weights': f'resumed from {mz}', 'env': 'BlueBotGoal31Env', 'initial_policy_param_sha256': hashlib.sha256(params.numpy().tobytes()).hexdigest(),
            'start_total_timesteps': int(model.num_timesteps), 'new_timesteps': a.timesteps, 'approval': approval,
            'ppo': {k: v for k, v in over.items()}, 'critic_warmup': a.critic_warmup, 'baseline': a.baseline,
            'hardware_model': cfg_d['robust'].get('hardware_model', {}).get('path'), 'simulation_only': True,
            'versions': {'torch': torch.__version__, 'sb3': sb3.__version__, 'mujoco': mujoco.__version__, 'python': platform.python_version()}}
    (run_dir / 'run_info.json').write_text(json.dumps(info, indent=2) + '\n')
    stats = V2Stats(run_dir)
    gate = GoalV31Gate(run_dir, eval_cfg_d, a.baseline, every=a.ckpt_every, budget_new=a.timesteps, level0=a.level_start,
                       level_step=a.level_step, level_max=a.level_max, max_fails=a.max_fails, train_cfg_d=cfg_d)
    print(f'Goal V3.1: {info["weights"]} at {int(model.num_timesteps):,} total steps; {a.timesteps:,} new steps ({approval}); '
          f'lr {a.lr:g}, clip {a.clip_range}, target KL {a.target_kl}; protected gate every {a.ckpt_every:,} -> {run_dir}/progress.csv',
          flush=True)
    try:
        model.learn(total_timesteps=a.timesteps, callback=[stats, GoalV3Stats(), CriticWarmup(a.critic_warmup), gate],
                    reset_num_timesteps=False)
    finally:
        model.save(run_dir / 'final_model')
        venv.save(str(run_dir / 'vecnormalize.pkl'))
        try:
            save_curriculum(venv, run_dir)
        except Exception as e:                   # noqa: BLE001
            print(f'WARNING: curriculum not saved ({type(e).__name__}: {e})', flush=True)
        (run_dir / 'training_summary.json').write_text(json.dumps(stats.summary(), indent=2) + '\n')
        try:
            venv.close()
        except Exception as e:                   # noqa: BLE001
            print(f'WARNING: venv.close failed ({e})', flush=True)
        print(f'saved {run_dir}' + ('  (STOPPED by the protected gate - see STOPPED.json)' if gate.stop else ''), flush=True)
        print(f'next: .venv/bin/python scripts/v31_select.py {run_dir.relative_to(ROOT)}', flush=True)


if __name__ == '__main__':
    main()
