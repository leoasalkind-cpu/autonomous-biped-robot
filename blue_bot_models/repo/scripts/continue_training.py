#!/usr/bin/env python3
"""Continue an existing Blue Bot PPO run to a TOTAL timestep target, exactly as it was trained: same policy
weights, Adam optimizer state, observation/reward normalization, configuration (model, rewards, limits,
armature, curriculum), rollout size, batch size and epochs. No new stage, no exploration-noise clamp, no
overrides. Stable-Baselines3 semantics: learn(remaining, reset_num_timesteps=False) with
remaining = total - timesteps already completed. SIMULATION ONLY.

    # short resume test (one PPO update into runs/_resume_tests/)
    python scripts/continue_training.py --from runs/walk_250k --test
    # new continuation run
    python scripts/continue_training.py --from runs/walk_250k --run-name walk_20m --total-timesteps 20000000 \
        --checkpoint-every 500000 --eval-every 1000000 --eval-episodes 20
    # resume an interrupted continuation in place, from its newest saved state
    python scripts/continue_training.py --resume-run runs/walk_20m --total-timesteps 20000000 ...

Safety: the source run is only read (hashed before/after); a new run never reuses a populated directory;
checkpoints are never overwritten; SIGTERM / SIGINT stop training gracefully and save final_model.
"""
import argparse
import hashlib
import json
import os
import signal
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.environ['PYTHONPATH'] = str(ROOT) + os.pathsep + os.environ.get('PYTHONPATH', '')   # subprocess workers

import numpy as np  # noqa: E402
import torch  # noqa: E402
from stable_baselines3 import PPO  # noqa: E402
from stable_baselines3.common.callbacks import BaseCallback  # noqa: E402
from stable_baselines3.common.monitor import Monitor  # noqa: E402
from stable_baselines3.common.save_util import load_from_zip_file  # noqa: E402
from stable_baselines3.common.vec_env import DummyVecEnv, SubprocVecEnv, VecNormalize  # noqa: E402

from blue_bot_rl.callbacks import EpisodeStats, summarize  # noqa: E402
from blue_bot_rl.config import EnvConfig  # noqa: E402
from blue_bot_rl.env import BlueBotEnv  # noqa: E402
from blue_bot_rl.evaluation import HELDOUT_SEED0, run_episodes, walking_score  # noqa: E402
from blue_bot_rl.symmetry import SymmetricRunningMeanStd  # noqa: E402
from blue_bot_rl.training import load_curriculum, save_curriculum  # noqa: E402

RUN_DIR_ALLOWED = {'training.log', 'train.pid', 'caffeinate.pid'}   # may pre-exist (created by the launcher)


def now():
    return datetime.now(timezone.utc).isoformat(timespec='seconds')


def make_env(cfg_dict, rank, seed):
    def _init():
        env = Monitor(BlueBotEnv(cfg_dict))
        env.reset(seed=seed + rank)
        return env
    return _init


def file_hashes(paths):
    return {str(p): hashlib.sha256(Path(p).read_bytes()).hexdigest() for p in paths}


def state_equal(a, b):
    if isinstance(a, dict):
        return isinstance(b, dict) and a.keys() == b.keys() and all(state_equal(a[k], b[k]) for k in a)
    if isinstance(a, (list, tuple)):
        return len(a) == len(b) and all(state_equal(x, y) for x, y in zip(a, b))
    if torch.is_tensor(a):
        return torch.is_tensor(b) and a.shape == b.shape and torch.equal(a, b)
    return a == b


def param_hash(policy):
    flat = torch.cat([v.flatten().float() for v in policy.state_dict().values() if v.is_floating_point()])
    return hashlib.sha256(flat.numpy().tobytes()).hexdigest()


def zip_timesteps(path):
    data, _, _ = load_from_zip_file(path, device='cpu', load_data=True)
    return int(data['num_timesteps'])


class MilestoneCheckpoint(BaseCallback):
    """Model + VecNormalize + curriculum whenever TOTAL timesteps cross a multiple of `every`. Existing files
    are never overwritten; checkpoints/index.json is appended (survives interruptions)."""

    def __init__(self, every, out_dir):
        super().__init__()
        self.every, self.out_dir = every, Path(out_dir)
        idx = self.out_dir / 'index.json'
        self.index = json.loads(idx.read_text()) if idx.exists() else []

    def _on_training_start(self):
        self.out_dir.mkdir(parents=True, exist_ok=True)
        self.last = self.num_timesteps // self.every

    def _on_step(self):
        k = self.num_timesteps // self.every
        if k > self.last:
            self.last = k
            name = f'blue_bot_{k * self.every}_steps'
            if (self.out_dir / f'{name}.zip').exists():          # never overwrite a completed checkpoint
                name += f'_resumed_{int(self.num_timesteps)}'
            vn_name = name.replace('blue_bot_', 'blue_bot_vecnormalize_', 1) + '.pkl'
            self.model.save(self.out_dir / name)
            self.model.get_vec_normalize_env().save(str(self.out_dir / vn_name))
            try:
                states = self.training_env.env_method('curriculum_state')
                (self.out_dir / name.replace('blue_bot_', 'blue_bot_curriculum_', 1)).with_suffix('.json').write_text(
                    json.dumps(states[0], indent=2))
            except Exception:  # noqa: BLE001 (curriculum is constant in the walk stage)
                pass
            self.index.append({'milestone': k * self.every, 'num_timesteps': int(self.num_timesteps), 'model': name,
                               'vecnormalize': vn_name, 'saved_utc': now()})
            (self.out_dir / 'index.json').write_text(json.dumps(self.index, indent=2) + '\n')
            print(f'[{now()}] checkpoint {name} at {self.num_timesteps} timesteps', flush=True)
        return True


class WalkingEval(BaseCallback):
    """Every `every` TOTAL timesteps (at a rollout boundary): the current deterministic policy on fixed
    held-out seeds, run in parallel worker processes while the training workers wait. Logs heldout/* to
    TensorBoard, appends heldout_inline.jsonl, and saves best_walking/ when walking_score improves."""

    def __init__(self, every, episodes, seconds, cfg_dict, run_dir, workers):
        super().__init__()
        self.every, self.episodes, self.seconds, self.cfg_dict = every, episodes, seconds, cfg_dict
        self.run_dir = Path(run_dir)
        self.workers = max(1, min(workers, episodes))
        self.command = cfg_dict['command']['speed_range'][1]
        best = self.run_dir / 'best_walking' / 'best_walking.json'
        self.best = json.loads(best.read_text())['walking_score'] if best.exists() else -1.0
        self.pool = None
        self.last_result = None

    def _on_training_start(self):
        self.last = self.num_timesteps // self.every
        self.pool = ProcessPoolExecutor(max_workers=self.workers)

    def _on_step(self):
        return True

    def _on_rollout_end(self):
        k = self.num_timesteps // self.every
        if k <= self.last:
            return
        self.last = k
        t0 = time.time()
        tmp = self.run_dir / 'eval_tmp'
        tmp.mkdir(exist_ok=True)
        mp, vp = tmp / f'model_{self.num_timesteps}.zip', tmp / f'vecnormalize_{self.num_timesteps}.pkl'
        self.model.save(mp)
        self.model.get_vec_normalize_env().save(str(vp))
        seeds = list(range(HELDOUT_SEED0, HELDOUT_SEED0 + self.episodes))
        tasks = [(str(mp), str(vp), self.cfg_dict, self.seconds, seeds[i::self.workers]) for i in range(self.workers)]
        eps = [e for part in self.pool.map(run_episodes, tasks) for e in part]
        s = summarize(eps)
        score = walking_score(s, self.command)
        rec = {'num_timesteps': int(self.num_timesteps), 'walking_score': score, 'utc': now(),
               'eval_seconds': round(time.time() - t0, 1), **s}
        with open(self.run_dir / 'heldout_inline.jsonl', 'a') as f:
            f.write(json.dumps(rec) + '\n')
        for key in ('walking_score', 'survival_rate', 'mean_forward_m', 'mean_forward_speed_mps', 'mean_alternating_steps',
                    'mean_alternating_share', 'mean_swing_clearance_mm', 'mean_stance_slip_m', 'stance_slip_per_forward_m',
                    'episodes_with_leg_contact', 'max_leg_overlap_mm', 'fall_rate', 'hardware_stop_rate'):
            if key in rec:
                self.logger.record(f'heldout/{key}', rec[key])
        improved = score > self.best
        if improved:
            self.best = score
            bdir = self.run_dir / 'best_walking'
            bdir.mkdir(exist_ok=True)
            os.replace(mp, bdir / 'model.zip')
            os.replace(vp, bdir / 'vecnormalize.pkl')
            (bdir / 'best_walking.json').write_text(json.dumps(rec, indent=2) + '\n')
        for p in (mp, vp):
            if p.exists():
                p.unlink()
        self.last_result = rec
        print(f'[{now()}] held-out eval @ {self.num_timesteps}: walking_score {score:.3f} '
              f'(survival {s["survival_rate"]:.2f}, forward {s["mean_forward_m"]:.3f} m, alternating steps '
              f'{s["mean_alternating_steps"]:.1f}, slip/fwd {s["stance_slip_per_forward_m"]:.2f}, leg-contact eps '
              f'{s["episodes_with_leg_contact"]}){" NEW BEST" if improved else ""} [{rec["eval_seconds"]} s]', flush=True)

    def _on_training_end(self):
        if self.pool:
            self.pool.shutdown(wait=False, cancel_futures=True)


class Progress(BaseCallback):
    """runs/<name>/progress.json after every rollout: timesteps, speed, ETA, latest checkpoint, best score."""

    def __init__(self, run_dir, target, ckpt, evalcb):
        super().__init__()
        self.run_dir, self.target, self.ckpt, self.evalcb = Path(run_dir), target, ckpt, evalcb

    def _on_training_start(self):
        self.t0, self.s0 = time.time(), self.num_timesteps

    def _on_step(self):
        return True

    def _on_rollout_end(self):
        el = time.time() - self.t0
        fps = (self.num_timesteps - self.s0) / max(el, 1e-9)
        left = max(self.target - self.num_timesteps, 0)
        prog = {'updated_utc': now(), 'pid': os.getpid(), 'num_timesteps': int(self.num_timesteps), 'target': self.target,
                'percent': round(100 * self.num_timesteps / self.target, 2), 'session_steps_per_second': round(fps, 1),
                'session_elapsed_h': round(el / 3600, 3), 'eta_h': round(left / fps / 3600, 2) if fps > 0 else None,
                'latest_checkpoint': self.ckpt.index[-1]['model'] if self.ckpt.index else None,
                'best_walking_score': self.evalcb.best if self.evalcb else None,
                'last_heldout': self.evalcb.last_result if self.evalcb else None}
        tmp = self.run_dir / 'progress.json.tmp'
        tmp.write_text(json.dumps(prog, indent=2) + '\n')
        os.replace(tmp, self.run_dir / 'progress.json')
        if self.n_calls and (self.num_timesteps // 100_000) != ((self.num_timesteps - self.model.n_steps * self.model.n_envs) // 100_000):
            print(f'[{now()}] {self.num_timesteps}/{self.target} ({prog["percent"]}%), {fps:.0f} steps/s, '
                  f'ETA {prog["eta_h"]} h', flush=True)


def graceful_stop(signum, frame):
    raise KeyboardInterrupt(f'signal {signum}')


def main():
    p = argparse.ArgumentParser()
    g = p.add_mutually_exclusive_group(required=True)
    g.add_argument('--from', dest='src', type=Path, help='existing run directory to continue from (read only)')
    g.add_argument('--resume-run', type=Path, help='continue an interrupted continuation run in place')
    p.add_argument('--run-name', help='NEW run directory name (with --from)')
    p.add_argument('--runs-dir', type=Path, default=ROOT / 'runs')
    p.add_argument('--total-timesteps', type=int, default=3_000_000, help='TOTAL target incl. completed steps')
    p.add_argument('--checkpoint-every', type=int, default=250_000, help='in TOTAL timesteps')
    p.add_argument('--eval-every', type=int, default=0, help='held-out walking evaluation interval (0 = off)')
    p.add_argument('--eval-episodes', type=int, default=20)
    p.add_argument('--eval-seconds', type=float, help='held-out episode length (default: the run\'s own)')
    p.add_argument('--n-envs', type=int, help='default: the source run\'s worker count (keeps the rollout size)')
    p.add_argument('--seed', type=int, default=1, help='environment seeds for this session\'s workers')
    p.add_argument('--test', action='store_true', help='short resume test: one PPO update into runs/_resume_tests/')
    a = p.parse_args()
    signal.signal(signal.SIGTERM, graceful_stop)
    signal.signal(signal.SIGINT, graceful_stop)   # also when started in the background (SIGINT ignored by default)

    inplace = a.resume_run is not None
    if inplace:
        out = (a.resume_run if a.resume_run.is_absolute() else Path.cwd() / a.resume_run).resolve()
        prev = json.loads((out / 'continuation_info.json').read_text())
        cands = []
        if (out / 'final_model.zip').exists() and (out / 'vecnormalize.pkl').exists():
            cands.append((zip_timesteps(out / 'final_model.zip'), out / 'final_model.zip', out / 'vecnormalize.pkl'))
        idx = out / 'checkpoints' / 'index.json'
        for c in (json.loads(idx.read_text()) if idx.exists() else []):
            vn = out / 'checkpoints' / c.get('vecnormalize', f'blue_bot_vecnormalize_{c["milestone"]}_steps.pkl')
            if (out / 'checkpoints' / f'{c["model"]}.zip').exists() and vn.exists():
                cands.append((c['num_timesteps'], out / 'checkpoints' / f'{c["model"]}.zip', vn))
        if not cands:
            raise SystemExit(f'nothing to resume in {out}')
        _, src_model, src_vn = max(cands, key=lambda c: c[0])
        src_cfg_dir = out
        src_n_envs = int(prev['n_envs'])
        protected = sorted(p_ for p_ in (out / 'checkpoints').glob('*') if p_.is_file() and p_.name != 'index.json') \
            if (out / 'checkpoints').exists() else []   # completed checkpoints must survive untouched
    else:
        src = (a.src if a.src.is_absolute() else Path.cwd() / a.src).resolve()
        for f in ('final_model.zip', 'vecnormalize.pkl', 'config.json'):
            if not (src / f).exists():
                raise SystemExit(f'source run is missing {f}: {src}')
        src_model, src_vn, src_cfg_dir = src / 'final_model.zip', src / 'vecnormalize.pkl', src
        info0 = json.loads((src / 'run_info.json').read_text()) if (src / 'run_info.json').exists() else {}
        stamp = datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S')
        out = (a.runs_dir / '_resume_tests' / f'{src.name}_{stamp}') if a.test else \
            (a.runs_dir / (a.run_name or f'{src.name}_to_{a.total_timesteps // 1000}k'))
        out = out.resolve()
        if out == src or src in out.parents:
            raise SystemExit(f'output must be outside the source run: {out}')
        if out.exists() and any(x.name not in RUN_DIR_ALLOWED for x in out.iterdir()):
            raise SystemExit(f'{out} already contains a run: use --resume-run {out} to continue it')
        out.mkdir(parents=True, exist_ok=True)
        protected = sorted(x for x in src.rglob('*') if x.is_file())
    src_cfg_json = json.loads((src_cfg_dir / 'config.json').read_text())
    if not src_cfg_json.get('robot', {}).get('model_path', '').endswith('blue_bot_rl.xml'):
        raise SystemExit('not a Blue Bot run of this project')
    before_hashes = file_hashes(protected)
    (out / 'train.pid').write_text(f'{os.getpid()}\n')
    try:
        import tensorboard  # noqa: F401
        tb_log = str(out)
    except ImportError:
        tb_log = None
        print('tensorboard not installed: no TensorBoard charts for this run', flush=True)

    cfg = EnvConfig.load(src_cfg_dir)
    if cfg.to_dict() != EnvConfig.from_dict(src_cfg_json).to_dict():
        raise SystemExit('configuration did not round-trip unchanged')
    if not inplace:
        (out / 'config.json').write_text(json.dumps(cfg.to_dict(), indent=2))
        src_n_envs = int(info0.get('n_envs') or 0) or None
    data, saved_params, _ = load_from_zip_file(src_model, device='cpu')
    start_steps = int(data['num_timesteps'])
    src_n_envs = src_n_envs or int(data.get('n_envs') or 1)
    n_envs = a.n_envs or src_n_envs

    venv = SubprocVecEnv([make_env(cfg.to_dict(), i, 1000 * a.seed + 97 * start_steps % 10007) for i in range(n_envs)])
    venv = VecNormalize.load(str(src_vn), venv)
    venv.training = True
    model = PPO.load(src_model, env=venv, device='cpu', tensorboard_log=tb_log)   # no custom_objects: unchanged
    cur = src_cfg_dir / 'curriculum.json'
    if cur.exists():
        load_curriculum(venv, src_cfg_dir)
    checks = {
        'policy_weights_equal_saved': state_equal(model.policy.state_dict(), saved_params['policy']),
        'optimizer_state_equal_saved': state_equal(model.policy.optimizer.state_dict(), saved_params['policy.optimizer']),
        'optimizer_has_adam_moments': any('exp_avg' in s for s in model.policy.optimizer.state_dict()['state'].values()),
        'num_timesteps_restored': int(model.num_timesteps) == start_steps and start_steps > 0,
        'n_steps_unchanged': int(model.n_steps) == int(data['n_steps']),
        'batch_size_unchanged': int(model.batch_size) == int(data['batch_size']),
        'n_epochs_unchanged': int(model.n_epochs) == int(data['n_epochs']),
        'learning_rate_unchanged': model.learning_rate == data['learning_rate'],
        'workers_unchanged': n_envs == src_n_envs,
        'obs_normalization_restored': isinstance(venv.obs_rms, SymmetricRunningMeanStd) and float(venv.obs_rms.count) > 1,
        'reward_normalization_restored': bool(venv.norm_reward) and float(venv.ret_rms.count) > 1,
        'armature_is_model_value': bool(np.allclose(BlueBotEnv(cfg.to_dict()).model.dof_armature[6:], 5e-5)),
    }
    if not inplace and info0.get('initial_policy_param_sha256'):
        checks['not_random_init'] = param_hash(model.policy) != info0['initial_policy_param_sha256']
    probe = BlueBotEnv(cfg.to_dict())
    obs, _ = probe.reset(seed=424242)
    ref_vn = VecNormalize.load(str(src_vn), DummyVecEnv([lambda: BlueBotEnv(cfg.to_dict())]))
    ref = PPO.load(src_model, device='cpu')
    a_ref, _ = ref.predict(ref_vn.normalize_obs(obs[None]), deterministic=True)
    a_new, _ = model.predict(venv.normalize_obs(obs[None]), deterministic=True)
    checks['same_action_as_saved_model'] = bool(np.array_equal(a_ref, a_new))
    del probe, ref, ref_vn
    rollout = int(model.n_steps) * n_envs
    adam = [float(s['step']) for s in model.policy.optimizer.state_dict()['state'].values() if 'step' in s]
    session = {'started_utc': now(), 'pid': os.getpid(), 'mode': 'test' if a.test else ('resume_in_place' if inplace else 'continuation'),
               'resumed_from': str(src_model), 'start_num_timesteps': start_steps, 'n_envs': n_envs,
               'n_steps_per_env': int(model.n_steps), 'rollout_size': rollout, 'batch_size': int(model.batch_size),
               'n_epochs': int(model.n_epochs), 'learning_rate': model.learning_rate if not callable(model.learning_rate) else 'schedule',
               'policy_std': torch.exp(model.policy.log_std).detach().numpy().round(5).tolist(),
               'adam_step_count': max(adam) if adam else None, 'checks': checks,
               'target_total_timesteps': a.total_timesteps, 'checkpoint_every': a.checkpoint_every,
               'eval_every': a.eval_every, 'eval_episodes': a.eval_episodes}
    if inplace:
        info = prev
        info.setdefault('sessions', []).append(session)
    else:
        info = {'source_run': str(src), 'source_num_timesteps': start_steps, 'n_envs': n_envs,
                'target_total_timesteps': a.total_timesteps, 'source_file_hashes': before_hashes, 'sessions': [session]}
    (out / 'continuation_info.json').write_text(json.dumps(info, indent=2, default=str) + '\n')
    print(f'[{now()}] resuming {src_model} at {start_steps} timesteps: {n_envs} workers x {model.n_steps} steps '
          f'(rollout {rollout}), batch {model.batch_size}, Adam step {session["adam_step_count"]}', flush=True)
    for k, v in checks.items():
        print(f'  [{"OK" if v else "FAIL"}] {k}', flush=True)
    if not all(checks.values()):
        venv.close()
        raise SystemExit('resume verification failed: nothing was trained')

    if a.test:
        remaining, every = rollout, rollout
    else:
        remaining, every = a.total_timesteps - start_steps, a.checkpoint_every
        if remaining <= 0:
            print(f'already at {start_steps} >= {a.total_timesteps} timesteps: nothing to do', flush=True)
            venv.close()
            return
    before = {k: v.clone() for k, v in model.policy.state_dict().items()}
    stats = EpisodeStats(check_finite=a.test, summary_path=out / ('training_summary.json' if not inplace else f'training_summary_{start_steps}.json'))
    ckpt = MilestoneCheckpoint(every, out / 'checkpoints')
    evalcb = None
    if a.eval_every > 0 or a.test:
        evalcb = WalkingEval(rollout if a.test else a.eval_every, a.eval_episodes, a.eval_seconds or cfg.episode_seconds,
                             cfg.to_dict(), out, workers=n_envs)
    callbacks = [stats, ckpt] + ([evalcb] if evalcb else []) + [Progress(out, start_steps + remaining, ckpt, evalcb)]
    print(f'[{now()}] training {remaining} more timesteps ({start_steps} -> {start_steps + remaining}), checkpoint every '
          f'{every}, held-out eval every {a.eval_every if not a.test else rollout} ({a.eval_episodes} episodes) -> {out}', flush=True)
    t0 = time.time()
    interrupted = False
    try:
        model.learn(total_timesteps=remaining, callback=callbacks, reset_num_timesteps=False, tb_log_name='PPO')
    except KeyboardInterrupt as e:
        interrupted = True
        print(f'[{now()}] stopping on request ({e}); saving...', flush=True)
    finally:
        model.save(out / 'final_model')
        venv.save(str(out / 'vecnormalize.pkl'))
        try:
            save_curriculum(venv, out)
            venv.close()
        except Exception:  # noqa: BLE001 (workers may already be gone after a signal)
            pass
    after = file_hashes(protected)
    result = {'end_num_timesteps': int(model.num_timesteps), 'seconds': round(time.time() - t0, 1), 'interrupted': interrupted,
              'protected_files_unchanged': after == before_hashes, 'policy_changed': not state_equal(before, model.policy.state_dict()),
              'checkpoints_this_session': [c for c in ckpt.index if c['num_timesteps'] > start_steps]}
    if a.test:
        result['advanced_by_exactly_one_rollout'] = int(model.num_timesteps) - start_steps == rollout
        c = ckpt.index[-1] if ckpt.index else None
        ok = False
        if c:
            m2 = PPO.load(out / 'checkpoints' / c['model'], device='cpu')
            vn2 = VecNormalize.load(str(out / 'checkpoints' / c['vecnormalize']), DummyVecEnv([lambda: BlueBotEnv(cfg.to_dict())]))
            o, _ = BlueBotEnv(cfg.to_dict()).reset(seed=7)
            act, _ = m2.predict(vn2.normalize_obs(o[None]), deterministic=True)
            ok = bool(np.all(np.isfinite(act)))
        result['checkpoint_reloads'] = ok
        result['heldout_eval_ran'] = bool(evalcb and evalcb.last_result)
        result['no_nonfinite_values'] = not any(stats.nonfinite.values())
    session['result'] = result
    info['result'] = {'end_num_timesteps': int(model.num_timesteps)}
    (out / 'continuation_info.json').write_text(json.dumps(info, indent=2, default=str) + '\n')
    print(json.dumps({k: v for k, v in result.items() if k != 'checkpoints_this_session'}, indent=2), flush=True)
    if not result['protected_files_unchanged']:
        raise SystemExit('PROTECTED FILES CHANGED - investigate')
    if a.test:
        ok = all(result[k] for k in ('advanced_by_exactly_one_rollout', 'checkpoint_reloads', 'heldout_eval_ran',
                                     'no_nonfinite_values', 'policy_changed', 'protected_files_unchanged'))
        print('RESUME TEST', 'PASSED' if ok else 'FAILED', f'({out})', flush=True)
        sys.exit(0 if ok else 1)
    print(f'[{now()}] {"interrupted" if interrupted else "finished"} at {model.num_timesteps} timesteps. '
          f'Resume with: --resume-run {out}', flush=True)


if __name__ == '__main__':
    main()
