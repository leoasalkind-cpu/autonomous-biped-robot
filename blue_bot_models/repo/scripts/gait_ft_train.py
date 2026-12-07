#!/usr/bin/env python3
"""Gait fine-tuning PILOT: slower, longer steps on top of Goal V2 (blue_bot_rl/v2/gait_ft.py). SIMULATION ONLY.
The user runs this; it never starts automatically. Separate from Goal V3.1 (own run directory, own environment class;
Goal V3.1's code and runs are only imported / read).

  * starts from Goal V2's best policy (weights + VecNormalize + curriculum), reward = Goal V2's (no new terms);
  * gait level 0.25 (5 % slower, 3.75 % longer stride - passes the protected gate unchanged) -> +0.125 per protected
    PASS -> 1.0 (20 % slower, 15 % longer stride); 30 % rehearsal episodes at the original gait;
  * lr 3e-5, clip 0.1, target KL 0.01, critic warm-up 40,960 steps;
  * protected gate every 100k new steps vs Goal V2 (original gait) on identical seeds; 2 consecutive FAILs stop;
  * more than 500k new steps refused unless --approved-by points at a gait_ft_select.py report that approved it.

    .venv/bin/python scripts/gait_ft_train.py --run-name walk_gait_ft_pilot --timesteps 500000 --dry-run
    .venv/bin/python scripts/gait_ft_train.py --run-name walk_gait_ft_pilot --timesteps 500000
"""
import argparse
import importlib.util
import json
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.environ['PYTHONPATH'] = str(ROOT) + os.pathsep + os.environ.get('PYTHONPATH', '')

import numpy as np  # noqa: E402
import torch  # noqa: E402
from stable_baselines3 import PPO  # noqa: E402
from stable_baselines3.common.monitor import Monitor  # noqa: E402
from stable_baselines3.common.vec_env import DummyVecEnv, SubprocVecEnv, VecNormalize  # noqa: E402

from blue_bot_rl.training import save_curriculum  # noqa: E402
from blue_bot_rl.v2.callbacks_goal31 import CriticWarmup  # noqa: E402
from blue_bot_rl.v2.callbacks_v2 import V2Stats  # noqa: E402
from blue_bot_rl.v2.config_v2 import V2Config  # noqa: E402
from blue_bot_rl.v2.gait_ft import BlueBotGaitFTEnv, GaitFTGate, gait_spec, make_gait_ft  # noqa: E402

_spec = importlib.util.spec_from_file_location('v31_train', ROOT / 'scripts' / 'v31_train.py')
v31 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(v31)                         # read-only reuse: source_files(), ppo_overrides()
RUNS = ROOT / 'runs_v2'
V2_BEST = RUNS / 'walk_v2_goal2_5m' / 'best_goal_policy'


def make_env(cfg_d, rank, seed):
    def _init():
        env = Monitor(BlueBotGaitFTEnv(cfg_d))
        env.reset(seed=seed + rank)
        return env
    return _init


def check_approval(a):
    if a.timesteps <= a.pilot_max:
        return f'pilot ({a.timesteps:,} <= {a.pilot_max:,} new steps)'
    if not a.approved_by:
        raise SystemExit(f'{a.timesteps:,} new steps > pilot limit {a.pilot_max:,}: refused. Run the pilot, then scripts/gait_ft_select.py, '
                         'and pass --approved-by <report.json> if it approves continuation.')
    rep = json.loads(Path(a.approved_by).read_text())
    if not rep.get('continue_training_approved'):
        raise SystemExit(f'{a.approved_by} does NOT approve continued training: refused.')
    ok = [str(Path(p).resolve()) for p in rep['preserving_checkpoints']]
    if str(Path(a.resume).resolve()) not in ok:
        raise SystemExit('--resume must be one of the approved checkpoints:\n  ' + '\n  '.join(ok))
    return f'approved by {a.approved_by}'


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--run-name', required=True)
    p.add_argument('--timesteps', type=int, required=True)
    p.add_argument('--resume', default=str(V2_BEST))
    p.add_argument('--baseline', default=str(V2_BEST))
    p.add_argument('--target-freq', type=float, default=0.8)
    p.add_argument('--target-stride', type=float, default=1.15)
    p.add_argument('--target-swing', type=float, help='optional swing share at gait level 1 (original 0.397)')
    p.add_argument('--gait-level-start', type=float, help='default 0.25, or the resumed checkpoint\'s level')
    p.add_argument('--gait-level-step', type=float, default=0.125)
    p.add_argument('--rehearsal', type=float, default=0.3, help='share of episodes at the ORIGINAL gait')
    p.add_argument('--n-envs', type=int, default=10)
    p.add_argument('--rollout', type=int, default=20480)
    p.add_argument('--batch-size', type=int, default=4096)
    p.add_argument('--lr', type=float, default=3e-5)
    p.add_argument('--clip-range', type=float, default=0.1)
    p.add_argument('--target-kl', type=float, default=0.01)
    p.add_argument('--n-epochs', type=int, default=5)
    p.add_argument('--critic-warmup', type=int, default=40960)
    p.add_argument('--ckpt-every', type=int, default=100_000)
    p.add_argument('--max-fails', type=int, default=2)
    p.add_argument('--pilot-max', type=int, default=500_000)
    p.add_argument('--approved-by')
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--dry-run', action='store_true')
    p.add_argument('--dry-run-gate', action='store_true', help='with --dry-run: protected evaluation of the start policy at the '
                   'start gait level vs Goal V2 (simulation, ~1 min)')
    a = p.parse_args()
    approval = check_approval(a)
    run_dir = RUNS / a.run_name
    if run_dir.exists() and any(run_dir.iterdir()):
        raise SystemExit(f'{run_dir} already exists: choose a new --run-name')
    mz, vz, cz, cfgz = v31.source_files(a.resume)
    for f in (mz, vz, cfgz):
        if not f.exists():
            raise SystemExit(f'missing {f}')
    src = json.loads(cfgz.read_text())
    cur = json.loads(cz.read_text()) if cz.exists() else {}
    if a.gait_level_start is None:
        a.gait_level_start = float(cur.get('gait_level', 0.25))
    g = {'target_freq': a.target_freq, 'target_stride': a.target_stride, 'target_swing': a.target_swing,
         'gait_level': a.gait_level_start, 'rehearsal': a.rehearsal}
    cfg = V2Config.from_dict(src)
    if 'gait_ft' in src.get('robust', {}):
        cfg.robust['gait_ft'].update(g)
    else:
        make_gait_ft(cfg, g)
    cfg_d = cfg.to_dict()
    n_steps = max(1, a.rollout // a.n_envs)
    over = v31.ppo_overrides(a, n_steps)
    gate_kw = dict(every=a.ckpt_every, budget_new=a.timesteps, level0=a.gait_level_start, level_step=a.gait_level_step, level_max=1.0,
                   max_fails=a.max_fails, train_cfg_d=cfg_d, gait_overrides=g)
    if a.dry_run:
        from stable_baselines3.common.logger import configure
        venv = VecNormalize.load(str(vz), DummyVecEnv([make_env(cfg_d, 0, a.seed)]))
        venv.training = False
        model = PPO.load(str(mz), env=venv, device='cpu', custom_objects=over)
        model.set_logger(configure(None, []))
        model._update_learning_rate(model.policy.optimizer)
        if cz.exists():
            venv.env_method('set_curriculum_state', cur)
        venv.env_method('set_gait_level', a.gait_level_start)
        obs = venv.reset()
        for _ in range(3):
            act, _ = model.predict(obs, deterministic=True)
            obs, _, _, _ = venv.step(act)
        e = venv.envs[0].unwrapped
        checks = {'approval': approval, 'run_dir_free': True, 'resume': str(mz), 'resumed_total_timesteps': int(model.num_timesteps),
                  'obs_space_match': model.observation_space.shape == venv.observation_space.shape,
                  'action_space_match': model.action_space.shape == venv.action_space.shape, 'policy_steps_finite': bool(np.all(np.isfinite(obs))),
                  'ppo': {'learning_rate_now': model.policy.optimizer.param_groups[0]['lr'], 'clip_range': float(model.clip_range(1.0)),
                          'target_kl': model.target_kl, 'n_epochs': model.n_epochs},
                  'gait': {'start_level': a.gait_level_start, 'start_spec': gait_spec(a.gait_level_start, g), 'target_spec': gait_spec(1.0, g),
                           'episode_gait_level': e.episode_gait_level, 'env_period_s': e.reference.p.period, 'env_speed_gain': e.reference.p.speed_gain,
                           'v31_level_forced_zero': e.lam == 0.0, 'rehearsal': a.rehearsal},
                  'schedule': f'{a.timesteps:,} new steps, gate every {a.ckpt_every:,}, level +{a.gait_level_step} per PASS / -{a.gait_level_step} per FAIL, '
                              f'{a.max_fails} consecutive FAILs stop'}
        CriticWarmup(a.critic_warmup)
        gate = GaitFTGate(run_dir, {}, a.baseline, **gate_kw)
        ok = checks['obs_space_match'] and checks['action_space_match'] and checks['policy_steps_finite'] and abs(checks['ppo']['learning_rate_now'] - a.lr) < 1e-12
        if a.dry_run_gate:
            import multiprocessing as mp
            from blue_bot_rl.v2 import gait_ft as F
            with mp.get_context('spawn').Pool(10) as pool:
                base = F.evaluate(pool, a.baseline, gait_spec(0.0, g), gate.seeds)
                cand = F.evaluate(pool, (str(mz), str(vz)), gait_spec(a.gait_level_start, g), gate.seeds)
            chk = F.check_gait(cand, base)
            checks['protected_gate_start_policy_at_start_level'] = chk
            checks['start_vs_v2'] = {c: {k: (round(cand[c][k], 3), round(base[c][k], 3)) for k in ('success', 'unsafe', 'stride_mm', 'alt_per_s_raw', 'slip_per_forward')}
                                     for c in cand}
            ok = ok and chk['eligible']
        venv.close()
        print('DRY RUN (no PPO update, nothing written):\n' + json.dumps(checks, indent=1, default=str))
        print('DRY RUN OK' if ok else 'DRY RUN FAILED')
        sys.exit(0 if ok else 1)

    run_dir.mkdir(parents=True)
    (run_dir / 'config_v2.json').write_text(json.dumps(cfg_d, indent=2))
    (run_dir / 'command.json').write_text(json.dumps({'argv': sys.argv, 'started': time.strftime('%Y%m%d_%H%M%S'), 'approval': approval}, indent=2))
    venv = VecNormalize.load(str(vz), SubprocVecEnv([make_env(cfg_d, i, a.seed) for i in range(a.n_envs)]))
    model = PPO.load(str(mz), env=venv, device='cpu', tensorboard_log=str(run_dir), custom_objects=over)
    if cz.exists():
        venv.env_method('set_curriculum_state', cur)
    (run_dir / 'run_info.json').write_text(json.dumps({'weights': f'resumed from {mz}', 'env': 'BlueBotGaitFTEnv', 'start_total_timesteps': int(model.num_timesteps),
                                                       'new_timesteps': a.timesteps, 'approval': approval, 'ppo': over, 'gait': g,
                                                       'critic_warmup': a.critic_warmup, 'baseline': a.baseline, 'simulation_only': True,
                                                       'torch': torch.__version__}, indent=2) + '\n')
    stats = V2Stats(run_dir)
    gate = GaitFTGate(run_dir, {}, a.baseline, **gate_kw)
    print(f'gait fine-tuning pilot: {mz} -> {run_dir}; gait level {a.gait_level_start} -> target {gait_spec(1.0, g)}; {approval}', flush=True)
    try:
        model.learn(total_timesteps=a.timesteps, callback=[stats, CriticWarmup(a.critic_warmup), gate], reset_num_timesteps=False)
    finally:
        model.save(run_dir / 'final_model')
        venv.save(str(run_dir / 'vecnormalize.pkl'))
        try:
            save_curriculum(venv, run_dir)
        except Exception as e:                   # noqa: BLE001
            print(f'WARNING: curriculum not saved ({e})', flush=True)
        (run_dir / 'training_summary.json').write_text(json.dumps(stats.summary(), indent=2) + '\n')
        try:
            venv.close()
        except Exception:                        # noqa: BLE001
            pass
        print(f'saved {run_dir}' + ('  (STOPPED by the protected gate - see STOPPED.json)' if gate.stop else ''), flush=True)
        print(f'next: .venv/bin/python scripts/gait_ft_select.py {run_dir.relative_to(ROOT)}', flush=True)


if __name__ == '__main__':
    main()
