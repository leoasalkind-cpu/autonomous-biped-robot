#!/usr/bin/env python3
"""Goal SU (stable first steps) PILOT training - SIMULATION ONLY; the user runs it, nothing starts automatically.

    .venv/bin/python scripts/su_train.py --pilot                   # 400k new steps from Goal V2 (250k..500k allowed)
    .venv/bin/python scripts/su_train.py --pilot --dry-run         # checks only: no PPO update, nothing written
then judge it:
    .venv/bin/python scripts/su_select.py runs_v2/walk_su_first_step_pilot

Environment blue_bot_rl/v2/env_startup.py (Goal V2 task + reward, Goal V2 reference unchanged, bounded startup terms,
20 % Goal V2 rehearsal, 40 % short startup episodes). Initialised from runs_v2/walk_v2_goal2_5m/best_goal_policy
(read only). Conservative PPO: lr 3e-5, clip 0.1, target KL 0.01, 5 epochs, 40k-step critic warm-up (actor frozen);
introduction level 0 -> 0.6 over the first 60 % of the pilot; checkpoint + collapse guard every 50k; the Goal V4
PPO-health monitor stops the run on unstable updates. Longer training is NOT available here: it needs an IMPROVEMENT
report from su_select.py and a separate, explicitly approved command.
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
from stable_baselines3 import PPO  # noqa: E402
from stable_baselines3.common.monitor import Monitor  # noqa: E402
from stable_baselines3.common.vec_env import DummyVecEnv, SubprocVecEnv, VecNormalize  # noqa: E402

from blue_bot_rl.training import save_curriculum  # noqa: E402
from blue_bot_rl.v2.callbacks_goal31 import CriticWarmup  # noqa: E402
from blue_bot_rl.v2.callbacks_startup import SUSchedule  # noqa: E402
from blue_bot_rl.v2.callbacks_v2 import V2Stats  # noqa: E402
from blue_bot_rl.v2.config_v2 import V2Config  # noqa: E402
from blue_bot_rl.v2.env_startup import BlueBotStartupEnv, make_startup  # noqa: E402


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


v31 = _load('v31_train', ROOT / 'scripts' / 'v31_train.py')        # read-only reuse: source_files(), ppo_overrides()
v4 = _load('v4_train', ROOT / 'scripts' / 'v4_train.py')           # read-only reuse: PPOHealth
RUNS = ROOT / 'runs_v2'
V2_BEST = RUNS / 'walk_v2_goal2_5m' / 'best_goal_policy'
PILOT = 'walk_su_first_step_pilot'


def make_env(cfg_d, rank, seed):
    def _init():
        env = Monitor(BlueBotStartupEnv(cfg_d))
        env.reset(seed=seed + rank)
        return env
    return _init


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--pilot', action='store_true', required=True)
    p.add_argument('--run-name', default=PILOT)
    p.add_argument('--timesteps', type=int, default=400_000)
    p.add_argument('--resume', default=str(V2_BEST))
    p.add_argument('--baseline', default=str(V2_BEST))
    p.add_argument('--set', nargs='*', default=[], metavar='KEY=VALUE', help='env_startup.SU scalar overrides')
    p.add_argument('--level-max', type=float, default=0.6)
    p.add_argument('--ckpt-every', type=int, default=50_000)
    p.add_argument('--no-guard', action='store_true', help='skip the in-training collapse guard (not recommended)')
    p.add_argument('--n-envs', type=int, default=10)
    p.add_argument('--rollout', type=int, default=20480)
    p.add_argument('--batch-size', type=int, default=4096)
    p.add_argument('--lr', type=float, default=3e-5)
    p.add_argument('--clip-range', type=float, default=0.1)
    p.add_argument('--target-kl', type=float, default=0.01)
    p.add_argument('--n-epochs', type=int, default=5)
    p.add_argument('--critic-warmup', type=int, default=40960)
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--dry-run', action='store_true')
    a = p.parse_args()
    if not 250_000 <= a.timesteps <= 500_000:
        raise SystemExit('the Goal SU pilot is limited to 250k..500k new steps')
    if a.lr > 3e-5 or a.clip_range > 0.1 or a.target_kl > 0.01:
        raise SystemExit('conservative PPO only: lr <= 3e-5, clip <= 0.1, target KL <= 0.01 (Goal V3 lesson)')
    if 'walk_v2_goal3' in str(a.resume):
        raise SystemExit('never initialise from the failed Goal V3 policy')
    run_dir = RUNS / a.run_name
    if run_dir.exists() and any(run_dir.iterdir()) and not a.dry_run:
        raise SystemExit(f'{run_dir} exists: choose another --run-name (nothing is overwritten)')
    over = {k: float(v) for k, v in (x.split('=') for x in a.set)}

    mz, vz, cz, cfgz = v31.source_files(a.resume)
    for f in (mz, vz, cfgz):
        if not f.exists():
            raise SystemExit(f'missing {f}')
    cfg = V2Config.from_dict(json.loads(cfgz.read_text()))
    make_startup(cfg, over)
    cfg_d = cfg.to_dict()
    cur = json.loads(cz.read_text()) if cz.exists() else {}
    ppo = v31.ppo_overrides(a, max(1, a.rollout // a.n_envs))

    if a.dry_run:
        from stable_baselines3.common.logger import configure
        venv = VecNormalize.load(str(vz), DummyVecEnv([make_env(cfg_d, 0, a.seed)]))
        venv.training = False
        model = PPO.load(str(mz), env=venv, device='cpu', custom_objects=ppo)
        model.set_logger(configure(None, []))
        if cur:
            venv.env_method('set_curriculum_state', cur)
        venv.env_method('set_su_level', a.level_max)
        obs = venv.reset()
        keys = set()
        for _ in range(60):
            act, _ = model.predict(obs, deterministic=True)
            obs, _, _, infos = venv.step(act)
            keys |= {k for k in infos[0] if k.startswith('su/')}
        e = venv.envs[0].unwrapped
        checks = {'run_dir': str(run_dir), 'resume': str(mz), 'resumed_total_timesteps': int(model.num_timesteps),
                  'obs_space_match': model.observation_space.shape == venv.observation_space.shape,
                  'action_space_match': model.action_space.shape == venv.action_space.shape,
                  'finite': bool(np.all(np.isfinite(obs))), 'ppo': {k: v for k, v in ppo.items()},
                  'env': {'class': type(e).__name__, 'stride_gain': e.reference.p.speed_gain, 'period_s': e.reference.p.period,
                          'crouch_m': e.reference.p.crouch_m, 'ramp_s': e.reference.p.ramp_s, 'v31_level': e.lam,
                          'su_level': e.lam_su, 'ankle_floor_deg': float(np.degrees(e._ankle_lo).min()), 'info_keys': sorted(keys)},
                  'schedule': {'timesteps': a.timesteps, 'level_max': a.level_max, 'ramp_frac': 0.6, 'ckpt_every': a.ckpt_every,
                               'critic_warmup': a.critic_warmup, 'guard': not a.no_guard}}
        ok = checks['obs_space_match'] and checks['action_space_match'] and checks['finite'] and e.reference.p.speed_gain == 1.0
        venv.close()
        print('DRY RUN (no PPO update, nothing written):\n' + json.dumps(checks, indent=1, default=str))
        print('DRY RUN OK' if ok else 'DRY RUN FAILED')
        sys.exit(0 if ok else 1)

    run_dir.mkdir(parents=True, exist_ok=True)
    stamp = time.strftime('%Y%m%d_%H%M%S')
    (run_dir / 'config_v2.json').write_text(json.dumps(cfg_d, indent=2))
    (run_dir / f'command_{stamp}.json').write_text(json.dumps({'argv': sys.argv}, indent=2))
    venv = VecNormalize.load(str(vz), SubprocVecEnv([make_env(cfg_d, i, a.seed) for i in range(a.n_envs)]))
    model = PPO.load(str(mz), env=venv, device='cpu', tensorboard_log=str(run_dir), custom_objects=ppo)
    if cur:
        venv.env_method('set_curriculum_state', cur)
    (run_dir / f'run_info_{stamp}.json').write_text(json.dumps({'weights': f'resumed from {mz}', 'start_total_timesteps': int(model.num_timesteps),
                                                                'learn_timesteps': a.timesteps, 'ppo': ppo, 'startup': cfg_d['robust']['startup'],
                                                                'simulation_only': True}, indent=2) + '\n')
    health = v4.PPOHealth(model, run_dir)
    sched = SUSchedule(run_dir, a.baseline, a.timesteps, cfg_d, ckpt_every=a.ckpt_every, level_max=a.level_max,
                       health=health, quick=not a.no_guard)
    cbs = [V2Stats(run_dir), CriticWarmup(a.critic_warmup), sched]
    print(f'Goal SU PILOT: {mz} -> {run_dir}; {a.timesteps:,} new steps; level 0 -> {a.level_max} over 60 %; '
          f'checkpoint + guard every {a.ckpt_every:,}', flush=True)
    try:
        model.learn(total_timesteps=a.timesteps, callback=cbs, reset_num_timesteps=False)
    finally:
        model.save(run_dir / 'final_model', exclude=['train'])
        venv.save(str(run_dir / 'vecnormalize.pkl'))
        try:
            save_curriculum(venv, run_dir)
        except Exception as e:                   # noqa: BLE001
            print(f'WARNING: curriculum not saved ({e})', flush=True)
        try:
            venv.close()
        except Exception:                        # noqa: BLE001
            pass
        print(f'saved {run_dir}' + (f'; STOPPED: {sched.stop}' if sched.stop else '; budget finished'), flush=True)
        print(f'next: .venv/bin/python scripts/su_select.py {run_dir.relative_to(ROOT)}')


if __name__ == '__main__':
    main()
