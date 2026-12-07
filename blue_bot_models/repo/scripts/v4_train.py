#!/usr/bin/env python3
"""Goal V4 training (SIMULATION ONLY; the user runs every command - nothing starts automatically).

  PILOT   500k new steps from Goal V2, quick protected gate every 100k, introduction level 0 -> <= 0.5:
            .venv/bin/python scripts/v4_train.py --pilot
          then judge it:  .venv/bin/python scripts/v4_select.py runs_v2/walk_v4_human_gait_30m_pilot
  MAIN    only with an approving pilot report, from an approved pilot checkpoint; adaptive budget (30M soft milestone,
          5M extensions while the BEST keeps improving, 60M cap, automatic stop on regression / collapse / plateau):
            .venv/bin/python scripts/v4_train.py --main --approved-by runs_v2/walk_v4_human_gait_30m_pilot/selection_v4/report.json \
                --resume runs_v2/walk_v4_human_gait_30m_pilot/checkpoints/checkpoint_<N>k.zip
  RESUME  after an interruption (same run, same state, same budget):
            .venv/bin/python scripts/v4_train.py --main --continue-run
  RAISE   the cap only if the run reported further_training_justified at its cap:
            .venv/bin/python scripts/v4_train.py --main --continue-run --cap 80000000

Environment blue_bot_rl/v2/env_goal4.py (Goal V2 reward + bounded posture / foot-placement terms, stride 1.15, original
cadence, 20 % Goal V2 rehearsal). PPO: lr 3e-5, clip 0.1, target KL 0.01, critic warm-up; a PPO-health monitor stops the
run if updates become unstable (median approx_kl > 0.08 over 20 updates, or explained variance < 0 for 10 updates).
Goal V2 and every earlier run are read only; run directories are never overwritten.
"""
import argparse
import importlib.util
import json
import os
import statistics
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.environ['PYTHONPATH'] = str(ROOT) + os.pathsep + os.environ.get('PYTHONPATH', '')

import numpy as np  # noqa: E402
import torch  # noqa: E402
from stable_baselines3 import PPO  # noqa: E402
from stable_baselines3.common.callbacks import BaseCallback  # noqa: E402
from stable_baselines3.common.monitor import Monitor  # noqa: E402
from stable_baselines3.common.vec_env import DummyVecEnv, SubprocVecEnv, VecNormalize  # noqa: E402

from blue_bot_rl.training import save_curriculum  # noqa: E402
from blue_bot_rl.v2 import v4_eval as E  # noqa: E402
from blue_bot_rl.v2.callbacks_goal3 import GoalV3Stats  # noqa: E402
from blue_bot_rl.v2.callbacks_goal4 import V4Adaptive, V4Stats  # noqa: E402
from blue_bot_rl.v2.callbacks_goal31 import CriticWarmup  # noqa: E402
from blue_bot_rl.v2.callbacks_v2 import V2Stats  # noqa: E402
from blue_bot_rl.v2.config_v2 import V2Config  # noqa: E402
from blue_bot_rl.v2.env_goal4 import BlueBotGoal4Env, make_goal4  # noqa: E402

_spec = importlib.util.spec_from_file_location('v31_train', ROOT / 'scripts' / 'v31_train.py')
v31 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(v31)                                     # read-only reuse: source_files(), ppo_overrides()
RUNS = ROOT / 'runs_v2'
V2_BEST = RUNS / 'walk_v2_goal2_5m' / 'best_goal_policy'
MAIN, PILOT = 'walk_v4_human_gait_30m', 'walk_v4_human_gait_30m_pilot'


def make_env(cfg_d, rank, seed):
    def _init():
        env = Monitor(BlueBotGoal4Env(cfg_d))
        env.reset(seed=seed + rank)
        return env
    return _init


class PPOHealth:
    """Wraps model.train: records approx_kl / clip_fraction / explained_variance of every update (ppo_health.csv) and
    flags instability like Goal V3's (approx_kl 10x the target, explained variance < 0)."""

    def __init__(self, model, run_dir, kl_max=0.08, ev_bad=10):
        self.model, self.path, self.kl_max, self.ev_bad = model, Path(run_dir) / 'ppo_health.csv', kl_max, ev_bad
        self.kl, self.ev, self.reason = [], [], None
        orig = model.train

        def train():
            orig()
            v = dict(model.logger.name_to_value)
            kl, ev, cf = v.get('train/approx_kl', np.nan), v.get('train/explained_variance', np.nan), v.get('train/clip_fraction', np.nan)
            self.kl.append(kl)
            self.ev.append(ev)
            new = not self.path.exists()
            with open(self.path, 'a') as f:
                if new:
                    f.write('total_steps,approx_kl,clip_fraction,explained_variance\n')
                f.write(f'{model.num_timesteps},{kl},{cf},{ev}\n')
            if len(self.kl) >= 20 and statistics.median(self.kl[-20:]) > self.kl_max:
                self.reason = f'PPO unstable: median approx_kl {statistics.median(self.kl[-20:]):.3f} > {self.kl_max} over 20 updates'
            if len(self.ev) >= self.ev_bad and all(e < 0 for e in self.ev[-self.ev_bad:]):
                self.reason = f'value function failing: explained variance < 0 for {self.ev_bad} updates'
        model.train = train


class HealthStop(BaseCallback):
    def __init__(self, health, adaptive):
        super().__init__()
        self.h, self.a = health, adaptive

    def _on_step(self):
        if self.h.reason and not self.a.stop:
            self.a._stop(self.h.reason)
        return not self.a.stop


def main():
    p = argparse.ArgumentParser()
    g = p.add_mutually_exclusive_group(required=True)
    g.add_argument('--pilot', action='store_true')
    g.add_argument('--main', action='store_true')
    p.add_argument('--run-name')
    p.add_argument('--timesteps', type=int, help='pilot: new steps (<= 500k)')
    p.add_argument('--resume', default=str(V2_BEST), help='pilot: Goal V2 (default); main: an APPROVED pilot checkpoint .zip')
    p.add_argument('--approved-by', help='main: scripts/v4_select.py report.json of the pilot')
    p.add_argument('--continue-run', action='store_true', help='main: resume this run from its newest checkpoint and state')
    p.add_argument('--baseline', default=str(V2_BEST))
    p.add_argument('--ref-crouch-mm', type=float, help='reference crouch proposal (current 12.8 mm; recommended 9, results/v4/reference_proposals.json)')
    p.add_argument('--set', nargs='*', default=[], metavar='KEY=VALUE', help='env_goal4.GOAL4 overrides')
    p.add_argument('--milestone', type=int, default=30_000_000)
    p.add_argument('--increment', type=int, default=5_000_000)
    p.add_argument('--cap', type=int, default=60_000_000)
    p.add_argument('--quick-every', type=int)
    p.add_argument('--big-every', type=int, default=2_500_000)
    p.add_argument('--level-step', type=float, default=0.1)
    p.add_argument('--n-envs', type=int, default=10)
    p.add_argument('--rollout', type=int, default=20480)
    p.add_argument('--batch-size', type=int, default=4096)
    p.add_argument('--lr', type=float, default=3e-5)
    p.add_argument('--clip-range', type=float, default=0.1)
    p.add_argument('--target-kl', type=float, default=0.01)
    p.add_argument('--n-epochs', type=int, default=5)
    p.add_argument('--critic-warmup', type=int, default=40960)
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--runs-dir', type=Path, default=RUNS, help=argparse.SUPPRESS)
    p.add_argument('--dry-run', action='store_true')
    p.add_argument('--dry-run-gate', action='store_true', help='with --dry-run: quick protected evaluation of the start policy')
    a = p.parse_args()
    a.run_name = a.run_name or (PILOT if a.pilot else MAIN)
    run_dir = a.runs_dir / a.run_name
    over = {k: float(v) for k, v in (x.split('=') for x in a.set)}
    if a.ref_crouch_mm is not None:
        over['ref'] = {'crouch_m': a.ref_crouch_mm / 1000.0}

    if a.pilot:
        a.timesteps = a.timesteps or 500_000
        if a.timesteps > 500_000:
            raise SystemExit('pilot is limited to 500k new steps; longer training needs --main with an approving pilot report')
        quick, cap, level_max, approval = a.quick_every or 100_000, a.timesteps, 0.5, f'pilot ({a.timesteps:,} steps)'
    elif a.continue_run:
        st_path = run_dir / 'adaptive_state.json'
        if not st_path.exists():
            raise SystemExit(f'--continue-run: {st_path} not found')
        st = json.loads(st_path.read_text())
        old_cap = st['params']['cap']
        if a.cap > old_cap and not st.get('further_training_justified'):
            raise SystemExit(f'raising the cap {old_cap:,} -> {a.cap:,} refused: the run did not report further_training_justified')
        if st.get('stopped') and a.cap <= old_cap:
            raise SystemExit(f'the run STOPPED ({st["stopped"]["reason"]}); not resumed')
        if st.get('stopped') and a.cap > old_cap:
            st.pop('stopped')
            st['allowed_end'] = min(st['allowed_end'] + st['params']['increment'], a.cap)
            st['params']['cap'] = a.cap
            st_path.write_text(json.dumps(st, indent=1) + '\n')
        a.cap = max(a.cap, old_cap) if a.cap > old_cap else old_cap
        cks = sorted((run_dir / 'checkpoints').glob('checkpoint_*k.zip'), key=lambda z: int(z.stem.split('_')[1][:-1]))
        if not cks:
            raise SystemExit('no checkpoint to continue from')
        a.resume = str(cks[-1])
        quick, cap, level_max, approval = a.quick_every or 250_000, a.cap, 1.0, f'continue {a.run_name} from {cks[-1].name}'
    else:
        if not a.approved_by:
            raise SystemExit('--main needs --approved-by <pilot selection report.json> (and --resume <approved checkpoint>)')
        rep = json.loads(Path(a.approved_by).read_text())
        if not rep.get('continue_training_approved'):
            raise SystemExit(f'{a.approved_by} does NOT approve longer training: refused')
        ok = [str(Path(x).resolve()) for x in rep['preserving_checkpoints']]
        if str(Path(a.resume).resolve()) not in ok:
            raise SystemExit('--resume must be an approved pilot checkpoint:\n  ' + '\n  '.join(ok))
        if run_dir.exists() and any(run_dir.iterdir()):
            raise SystemExit(f'{run_dir} exists: use --continue-run to resume it')
        quick, cap, level_max, approval = a.quick_every or 250_000, a.cap, 1.0, f'approved by {a.approved_by}'
    if a.pilot and run_dir.exists() and any(run_dir.iterdir()):
        raise SystemExit(f'{run_dir} exists: choose another --run-name (nothing is overwritten)')
    if 'walk_v2_goal3' in str(a.resume):
        raise SystemExit('never initialise from the failed Goal V3 policy')

    mz, vz, cz, cfgz = v31.source_files(a.resume)
    for f in (mz, vz, cfgz):
        if not f.exists():
            raise SystemExit(f'missing {f}')
    src = json.loads(cfgz.read_text())
    cur = json.loads(cz.read_text()) if cz.exists() else {}
    cfg = V2Config.from_dict(src)
    if 'goal4' not in src.get('robust', {}):
        make_goal4(cfg, over)
    cfg_d = cfg.to_dict()
    cand_spec = E.policy_spec(cfg_d)
    n_steps = max(1, a.rollout // a.n_envs)
    ppo = v31.ppo_overrides(a, n_steps)
    done = 0 if not a.continue_run else int(json.loads((run_dir / 'adaptive_state.json').read_text()).get('origin', 0))
    kw = dict(quick_every=quick, big_every=a.big_every, level_step=a.level_step, level_max=level_max, milestone=a.milestone,
              increment=a.increment, cap=cap, pilot=a.pilot)

    if a.dry_run:
        from stable_baselines3.common.logger import configure
        venv = VecNormalize.load(str(vz), DummyVecEnv([make_env(cfg_d, 0, a.seed)]))
        venv.training = False
        model = PPO.load(str(mz), env=venv, device='cpu', custom_objects=ppo)
        model.set_logger(configure(None, []))
        model._update_learning_rate(model.policy.optimizer)
        if cur:
            venv.env_method('set_curriculum_state', cur)
        obs = venv.reset()
        for _ in range(5):
            act, _ = model.predict(obs, deterministic=True)
            obs, _, _, infos = venv.step(act)
        e = venv.envs[0].unwrapped
        checks = {'mode': 'pilot' if a.pilot else 'main', 'approval': approval, 'run_dir': str(run_dir), 'resume': str(mz),
                  'resumed_total_timesteps': int(model.num_timesteps),
                  'obs_space_match': model.observation_space.shape == venv.observation_space.shape,
                  'action_space_match': model.action_space.shape == venv.action_space.shape, 'policy_steps_finite': bool(np.all(np.isfinite(obs))),
                  'ppo': {'lr_now': model.policy.optimizer.param_groups[0]['lr'], 'clip_range': float(model.clip_range(1.0)),
                          'target_kl': model.target_kl, 'n_epochs': model.n_epochs, 'n_steps_per_env': model.n_steps, 'std': float(torch.exp(model.policy.log_std).mean().detach())},
                  'env': {'class': type(e).__name__, 'stride_gain': e.reference.p.speed_gain, 'period_s': e.reference.p.period,
                          'crouch_m': e.reference.p.crouch_m, 'gate_off': not e.gated, 'v31_level': e.lam, 'v4_level': e.lam4,
                          'ankle_floor_deg': float(np.degrees(e._ankle_lo).min()), 'new_terms_logged': sorted(k for k in infos[0] if 'v4' in k)},
                  'schedule': kw, 'cand_spec': cand_spec}
        V4Adaptive(run_dir, a.baseline, cand_spec, cfg_d, **kw)
        ok = checks['obs_space_match'] and checks['action_space_match'] and checks['policy_steps_finite'] and abs(checks['ppo']['lr_now'] - a.lr) < 1e-12
        if a.dry_run_gate:
            import multiprocessing as mp
            with mp.get_context('spawn').Pool(10) as pool:
                r = E.evaluate(pool, {'base': (a.baseline, {'stride': 1.15}), 'start': ((str(mz), str(vz)), cand_spec)}, E.QUICK_CELLS)
            okq, fail = E.eligibility(r['start']['cells'], r['base']['cells'], quick=True)
            checks['quick_gate_start_policy'] = {'eligible': okq, 'failures': fail}
            ok = ok and okq
        venv.close()
        print('DRY RUN (no PPO update, nothing written):\n' + json.dumps(checks, indent=1, default=str))
        print('DRY RUN OK' if ok else 'DRY RUN FAILED')
        sys.exit(0 if ok else 1)

    run_dir.mkdir(parents=True, exist_ok=True)
    stamp = time.strftime('%Y%m%d_%H%M%S')
    if not a.continue_run:
        (run_dir / 'config_v2.json').write_text(json.dumps(cfg_d, indent=2))
    (run_dir / f'command_{stamp}.json').write_text(json.dumps({'argv': sys.argv, 'approval': approval}, indent=2))
    venv = VecNormalize.load(str(vz), SubprocVecEnv([make_env(cfg_d, i, a.seed) for i in range(a.n_envs)]))
    model = PPO.load(str(mz), env=venv, device='cpu', tensorboard_log=str(run_dir), custom_objects=ppo)
    if cur:
        venv.env_method('set_curriculum_state', cur)
    learn = cap if a.pilot else cap - (int(model.num_timesteps) - done if a.continue_run else 0)
    (run_dir / f'run_info_{stamp}.json').write_text(json.dumps({'weights': f'resumed from {mz}', 'start_total_timesteps': int(model.num_timesteps),
                                                                'learn_timesteps': learn, 'approval': approval, 'ppo': ppo, 'schedule': kw,
                                                                'goal4': cfg_d['robust']['goal4'], 'simulation_only': True}, indent=2) + '\n')
    adaptive = V4Adaptive(run_dir, a.baseline, cand_spec, cfg_d, **kw)
    health = PPOHealth(model, run_dir)
    cbs = [V2Stats(run_dir), GoalV3Stats(), V4Stats(), adaptive, HealthStop(health, adaptive)]
    if not a.continue_run:
        cbs.insert(3, CriticWarmup(a.critic_warmup))
    print(f'Goal V4 {"PILOT" if a.pilot else "MAIN"}: {mz} -> {run_dir}; up to {learn:,} new steps ({approval}); quick gate every {quick:,}'
          + ('' if a.pilot else f', large eval every {a.big_every:,}, milestone {a.milestone:,}, cap {cap:,}'), flush=True)
    try:
        model.learn(total_timesteps=max(learn, 1), callback=cbs, reset_num_timesteps=False)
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
        st = json.loads((run_dir / 'adaptive_state.json').read_text()) if (run_dir / 'adaptive_state.json').exists() else {}
        print(f'saved {run_dir}; best = {st.get("best", {}).get("name")}; '
              + (f'STOPPED: {st["stopped"]["reason"]}' if st.get('stopped') else 'budget finished'), flush=True)
        print(f'next: .venv/bin/python scripts/v4_select.py {run_dir.relative_to(ROOT)}   |   .venv/bin/python scripts/v4_monitor.py {run_dir.relative_to(ROOT)}')


if __name__ == '__main__':
    main()
