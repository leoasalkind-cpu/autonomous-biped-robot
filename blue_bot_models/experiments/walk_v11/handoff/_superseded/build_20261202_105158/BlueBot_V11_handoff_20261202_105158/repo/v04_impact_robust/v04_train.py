#!/usr/bin/env python3
"""V04 Impact-Aware Robust Walking - one training arm (SIMULATION ONLY; the user runs it, never started automatically).

    .venv/bin/python v04_impact_robust/v04_train.py --arm B_j500 --run-dir runs_v2/v04_B_j500
    .venv/bin/python v04_impact_robust/v04_train.py --arm B_j500 --run-dir /tmp/x --dry-run   # builds, stops BEFORE learn

ARMS (identical environment, V04 objective, randomization, PPO, budget, checkpoints and seeds; they differ ONLY in):
  A_v2    parent Goal V2 (runs_v2/walk_v2_goal2_5m/best_goal_policy: final_model.zip + vecnormalize.pkl + curriculum.json)
          on Goal V2's own gait (SteppingReference, 12.8 mm crouch)
  B_j500  parent Juan 500K (runs_v2/juan_50m_measured/checkpoints/checkpoint_500k{.zip,_vecnormalize.pkl,_curriculum.json})
          on Juan's retargeted gait (JuanReference, 9 mm crouch)
Both parents have the same 137-input observation (actor 106) and 8-D action; no migration (checked in the dry run).
Environment config (both arms): the Juan run's V2Config (measured mass, hardware model v3) + v04_env.make_v04.
PPO (conservative, as V03): lr 3e-5, clip 0.1, target KL 0.01, 5 epochs, 10 envs x 2048, batch 4096, init std 0.08,
40,960-step critic warm-up, PPO-health stop. SU startup terms ramp 0 -> 1 over 150k new steps; the V04 terms ramp
0.25 -> 1 over the first 100k. Checkpoint every 50k (+ VecNormalize, curriculum, config).
DEVELOPMENT EVALUATION + GUARD at every checkpoint on V04_DEV (6 seeds x 13 cells; parent, Goal V2 and Juan 500K on the
same seeds, evaluated once): a checkpoint is BAD if all-cell unsafe > parent + 0.15, forward < 0.6 x parent, cadence
< 0.6 x parent (refusing to walk / shuffling), hard landings per touchdown > parent + 0.03, or a NaN metric; two
consecutive BAD checkpoints or a PPO-health failure stop the run. Selection and the V05 gate: v04_post.py.
"""
import argparse
import csv
import json
import math
import multiprocessing as mp
import os
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
PATHS = [str(ROOT), str(ROOT / 'juan_imitation'), str(ROOT / 'startup_stability_exp'), str(ROOT / 'ss10m_exp'),
         str(ROOT / 'v03_balance_juan'), str(HERE)]
for p in PATHS:
    if p not in sys.path:
        sys.path.insert(0, p)
os.environ['PYTHONPATH'] = os.pathsep.join(PATHS + [os.environ.get('PYTHONPATH', '')])

import numpy as np  # noqa: E402
from stable_baselines3.common.callbacks import BaseCallback  # noqa: E402

J500 = ROOT / 'runs_v2' / 'juan_50m_measured' / 'checkpoints' / 'checkpoint_500k'
V2 = ROOT / 'runs_v2' / 'walk_v2_goal2_5m' / 'best_goal_policy'
ARMS = {'A_v2': {'init': 'goal_v2', 'reference': 'v2', 'eval_ref': 'v2'},
        'B_j500': {'init': 'juan_500k', 'reference': 'juan', 'eval_ref': 'juan'}}
SU_RAMP, V04_RAMP, V04_START = 150_000, 100_000, 0.25
PROTECTED = ('walk_v2_goal2_5m', 'juan_50m_measured', 'walk_ji_juan_ref_pilot', 'walk_ji_measured_pilot', 'ss10m_juan500k',
             'v03_att_j500_pilot', 'v03_att_v2_pilot', 'v03_base_j500_pilot')
GUARD = dict(unsafe_over_parent=0.15, forward_frac=0.6, cadence_frac=0.6, hard_over_parent=0.03)
KEY = ('unsafe_all', 'unsafe_stiff_slow', 'unsafe_early', 'unsafe_late', 'broke_rate', 'hard25_per_td', 'forward_m', 'cadence_steps_s')


def source_files(init):
    if init == 'juan_500k':
        return Path(str(J500) + '.zip'), Path(str(J500) + '_vecnormalize.pkl'), Path(str(J500) + '_curriculum.json')
    return V2 / 'final_model.zip', V2 / 'vecnormalize.pkl', V2 / 'curriculum.json'


def v04_config(arm):
    from blue_bot_rl.v2.config_v2 import V2Config
    from v04_env import make_v04
    cfg = V2Config.from_dict(json.loads(Path(str(J500) + '_config.json').read_text()))
    crouch = json.loads((V2 / 'config_v2.json').read_text())['reference']['crouch_m']
    make_v04(cfg, ARMS[arm]['reference'], v2_crouch_m=crouch)
    return cfg.to_dict()


def guard_decision(c, parent, prev_bad):
    why = []
    if any(not np.isfinite(c.get(k, float('nan'))) for k in KEY):
        why.append('NaN metric')
    if c['unsafe_all'] > parent['unsafe_all'] + GUARD['unsafe_over_parent']:
        why.append(f"unsafe {c['unsafe_all']:.2f} > parent {parent['unsafe_all']:.2f} + {GUARD['unsafe_over_parent']}")
    if c['forward_m'] < GUARD['forward_frac'] * parent['forward_m']:
        why.append(f"forward {c['forward_m']:.2f} < {GUARD['forward_frac']} x parent {parent['forward_m']:.2f} (refusing to walk?)")
    if c['cadence_steps_s'] < GUARD['cadence_frac'] * parent['cadence_steps_s']:
        why.append(f"cadence {c['cadence_steps_s']:.2f} < {GUARD['cadence_frac']} x parent {parent['cadence_steps_s']:.2f} (stepping stopped?)")
    if c['hard25_per_td'] > parent['hard25_per_td'] + GUARD['hard_over_parent']:
        why.append(f"hard landings {c['hard25_per_td']:.3f} > parent {parent['hard25_per_td']:.3f} + {GUARD['hard_over_parent']}")
    bad = bool(why)
    return bad, why, bad and prev_bad


class V04Schedule(BaseCallback):
    def __init__(self, run_dir, cfg_d, arm, every=50_000, dev_n=6, workers=8, guard=True):
        super().__init__()
        self.dir, self.cfg_d, self.arm, self.every, self.dev_n, self.workers, self.guard_on = Path(run_dir), cfg_d, arm, int(every), dev_n, workers, guard
        self.health, self.stop, self.origin, self.next_ck, self.pool, self.base, self.prev_bad = None, None, None, None, None, None, False
        self.state = {'arm': arm, 'checkpoints': [], 'guard': [], 'best_dev': None}
        self.su = self.lam = 0.0

    def new_steps(self):
        return int(self.num_timesteps) - self.origin

    def _push(self):
        n = self.new_steps()
        self.su = min(1.0, n / SU_RAMP)
        self.lam = min(1.0, V04_START + (1.0 - V04_START) * n / V04_RAMP)
        self.training_env.env_method('set_ss_state', {'stage': 1, 'su': self.su, 'v31': 0.0, 'pace': 0.0})
        self.training_env.env_method('set_v04_level', self.lam)
        self.logger.record('v04/su_level', self.su)
        self.logger.record('v04/level', self.lam)

    def _on_training_start(self):
        self.origin = int(self.num_timesteps)
        self.next_ck = self.every
        (self.dir / 'checkpoints').mkdir(parents=True, exist_ok=True)
        self._push()

    def _on_rollout_end(self):
        self._push()

    def _save(self):
        stem = self.dir / 'checkpoints' / f'checkpoint_{self.new_steps() // 1000}k'
        self.model.save(str(stem) + '.zip', exclude=['train'])
        self.training_env.save(str(stem) + '_vecnormalize.pkl')
        Path(str(stem) + '_curriculum.json').write_text(json.dumps(self.training_env.env_method('curriculum_state')[0], indent=1))
        Path(str(stem) + '_config.json').write_text(json.dumps(self.cfg_d, indent=1))
        self.state['checkpoints'].append({'name': stem.name, 'new_steps': self.new_steps(), 'su_level': self.su, 'v04_level': self.lam, 'time': time.time()})
        return stem

    def _guard(self, stem):
        import v04_eval as W
        if self.pool is None:
            self.pool = mp.get_context('spawn').Pool(self.workers)
        arm = ARMS[self.arm]
        pols = {'cand': ((str(stem) + '.zip', str(stem) + '_vecnormalize.pkl'), arm['eval_ref'])}
        if self.base is None:
            pols.update({'juan_500k': W.BASELINES['juan_500k'][:2], 'goal_v2': W.BASELINES['goal_v2'][:2]})
        S = W.summarize(W.evaluate(pols, W.seed_set('V04_DEV', self.dev_n), self.pool))
        if self.base is None:
            self.base = {'juan_500k': S['juan_500k'], 'goal_v2': S['goal_v2']}
            (self.dir / 'baselines_dev.json').write_text(json.dumps({k: {x: y for x, y in v.items() if x != 'cells'} for k, v in self.base.items()}, indent=1, default=float))
        c, parent = S['cand'], self.base[arm['init']]
        bad, why, stop = guard_decision(c, parent, self.prev_bad)
        self.prev_bad = bad
        score = W.v04_score(c)
        row = {'checkpoint': stem.name, 'new_steps': self.new_steps(), 'su_level': self.su, 'v04_level': self.lam, 'score': score, 'bad': bad,
               **{k: v for k, v in c.items() if k != 'cells'}}
        path = self.dir / 'metrics.csv'
        new = not path.exists()
        with open(path, 'a', newline='') as f:
            w = csv.DictWriter(f, fieldnames=list(row))
            if new:
                w.writeheader()
            w.writerow(row)
        self.state['guard'].append({'checkpoint': stem.name, 'bad': bad, 'why': why})
        if not bad and (self.state['best_dev'] is None or score > self.state['best_dev']['score']):
            self.state['best_dev'] = {'checkpoint': stem.name, 'score': score, 'new_steps': self.new_steps()}
        j, g = self.base['juan_500k'], self.base['goal_v2']
        print(f"[V04 dev] {stem.name}: unsafe {c['unsafe_all']:.3f} (J500 {j['unsafe_all']:.3f}, V2 {g['unsafe_all']:.3f}); stiff/slow {c['unsafe_stiff_slow']:.2f} "
              f"(J500 {j['unsafe_stiff_slow']:.2f}, V2 {g['unsafe_stiff_slow']:.2f}); broke {c['broke_rate']:.3f}; hard/td {c['hard25_per_td']:.4f} "
              f"(J500 {j['hard25_per_td']:.4f}, V2 {g['hard25_per_td']:.4f}); DS<30 {c['ds_lt30_frac']:.3f}; early {c['unsafe_early']:.3f} late {c['unsafe_late']:.3f}; "
              f"fwd {c['forward_m']:.2f} m, cadence {c['cadence_steps_s']:.2f}/s, 1 m {c['reached_1m']:.2f}; score {score:.2f}"
              + (f"  BAD: {'; '.join(why)}" if bad else ''), flush=True)
        if stop:
            self.stop = 'guard (2 consecutive): ' + '; '.join(why)

    def _write(self):
        self.state.update({'stopped': self.stop, 'new_steps': self.new_steps() if self.origin is not None else 0, 'updated': time.time()})
        (self.dir / 'v04_state.json').write_text(json.dumps(self.state, indent=1, default=float) + '\n')

    def _on_step(self):
        if self.health is not None and self.health.reason and not self.stop:
            self.stop = self.health.reason
        if not self.stop and self.new_steps() >= self.next_ck:
            self.next_ck += self.every
            stem = self._save()
            if self.guard_on:
                self._guard(stem)
            self._write()
        if self.stop:
            print(f'[V04] STOPPING: {self.stop}', flush=True)
            self._write()
            return False
        return True

    def _on_training_end(self):
        self._write()
        if self.pool is not None:
            self.pool.close(); self.pool.join(); self.pool = None


def make_env(cfg_d, rank, seed):
    def _init():
        from stable_baselines3.common.monitor import Monitor
        from v04_env import V04Env
        env = Monitor(V04Env(cfg_d))
        env.reset(seed=seed + rank)
        return env
    return _init


def build(a, run_dir, n_envs, vec_cls):
    """-> (model, venv, cfg_d, info, v4). Shared by training, --dry-run and the preflight (identical construction)."""
    import importlib.util
    from stable_baselines3 import PPO
    from stable_baselines3.common.vec_env import VecNormalize
    arm = ARMS[a.arm]
    cfg_d = v04_config(a.arm)
    mz, vz, cz = source_files(arm['init'])
    for f in (mz, vz, cz):
        if not f.exists():
            raise SystemExit(f'missing {f}')
    ppo = {'learning_rate': a.lr, 'clip_range': a.clip_range, 'target_kl': a.target_kl, 'n_epochs': a.n_epochs,
           'n_steps': max(1, a.rollout // n_envs), 'batch_size': a.batch_size}
    venv_raw = vec_cls([make_env(cfg_d, i, a.seed) for i in range(n_envs)])
    venv = VecNormalize.load(str(vz), venv_raw)
    model = PPO.load(str(mz), env=venv, device='cpu', tensorboard_log=str(run_dir) if run_dir else None, custom_objects=ppo)
    venv.training = True
    model.policy.log_std.data.fill_(math.log(a.init_std))
    cur = json.loads(cz.read_text())
    venv.env_method('set_curriculum_state', cur)
    venv.env_method('set_v04_level', V04_START)
    spec = importlib.util.spec_from_file_location('v4_train', ROOT / 'scripts' / 'v4_train.py')
    v4 = importlib.util.module_from_spec(spec); spec.loader.exec_module(v4)
    info = {'experiment': 'V04 Impact-Aware Robust Walking', 'version': 'V04-1', 'arm': a.arm, 'init': arm['init'], 'reference': arm['reference'],
            'eval_ref': arm['eval_ref'], 'source': str(mz), 'source_vecnormalize': str(vz), 'source_curriculum': str(cz),
            'source_total_timesteps': int(model.num_timesteps), 'ppo': ppo, 'init_std': a.init_std, 'critic_warmup': a.critic_warmup,
            'timesteps': a.timesteps, 'ckpt_every': a.ckpt_every, 'dev_n': a.dev_n, 'su_ramp': SU_RAMP, 'v04_ramp': [V04_START, V04_RAMP],
            'guard': GUARD, 'v04': cfg_d['robust']['v04'], 'v03': cfg_d['robust']['v03'], 'short_frac': cfg_d['robust']['startup']['short_frac'],
            'obs_dim': int(model.observation_space.shape[0]), 'actor_obs_dim': int(model.policy_kwargs['actor_obs_dim']), 'simulation_only': True}
    return model, venv, cfg_d, info, v4


def parser():
    p = argparse.ArgumentParser()
    p.add_argument('--arm', choices=sorted(ARMS), required=True)
    p.add_argument('--run-dir', required=True)
    p.add_argument('--timesteps', type=int, default=500_000)
    p.add_argument('--ckpt-every', type=int, default=50_000)
    p.add_argument('--dev-n', type=int, default=6)
    p.add_argument('--n-envs', type=int, default=10)
    p.add_argument('--rollout', type=int, default=20480)
    p.add_argument('--batch-size', type=int, default=4096)
    p.add_argument('--lr', type=float, default=3e-5)
    p.add_argument('--clip-range', type=float, default=0.1)
    p.add_argument('--target-kl', type=float, default=0.01)
    p.add_argument('--n-epochs', type=int, default=5)
    p.add_argument('--init-std', type=float, default=0.08)
    p.add_argument('--critic-warmup', type=int, default=40960)
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--dry-run', action='store_true', help='build everything, check, and stop BEFORE model.learn (no training)')
    return p


def check_args(a):
    if a.lr > 3e-5 or a.clip_range > 0.1 or a.target_kl > 0.01 or not 0 < a.init_std <= 0.10:
        raise SystemExit('conservative PPO only: lr <= 3e-5, clip <= 0.1, target KL <= 0.01, 0 < init std <= 0.10')
    if not 50_000 <= a.timesteps <= 1_000_000:
        raise SystemExit('V04 arms are limited to 50k .. 1,000,000 new steps')
    run_dir = Path(a.run_dir).resolve()
    if any(run_dir == ROOT / 'runs_v2' / n or (ROOT / 'runs_v2' / n) in run_dir.parents for n in PROTECTED):
        raise SystemExit(f'{run_dir} is a protected run directory')
    return run_dir


def dry_run(a):
    """no PPO update, nothing written: builds the real envs / policy / normalizer and checks them."""
    from stable_baselines3 import PPO
    from stable_baselines3.common.vec_env import DummyVecEnv
    model, venv, cfg_d, info, v4 = build(a, None, 2, DummyVecEnv)
    e = venv.envs[0].unwrapped
    mz, vz, _ = source_files(ARMS[a.arm]['init'])
    parent = PPO.load(str(mz), device='cpu')
    venv.training = False
    obs = venv.reset()
    fin, max_diff, costs = True, 0.0, []
    for _ in range(120):
        act, _ = model.predict(obs, deterministic=True)
        pa, _ = parent.predict(obs, deterministic=True)
        max_diff = max(max_diff, float(np.abs(act - pa).max()))
        obs, _, _, infos = venv.step(act)
        fin &= bool(np.all(np.isfinite(obs)))
        costs += [i.get('v04/cost', float('nan')) for i in infos]
    want_ref = {'v2': 'SteppingReference', 'juan': 'JuanReference'}[ARMS[a.arm]['reference']]
    checks = {'obs_space_match': model.observation_space.shape == venv.observation_space.shape == venv.obs_rms.mean.shape == (137,),
              'action_dim': int(model.action_space.shape[0]), 'env_class': type(e).__name__, 'reference': type(e.reference).__name__,
              'crouch_m': e.reference.p.crouch_m, 'actor_obs_dim': int(model.policy_kwargs['actor_obs_dim']),
              'deterministic_action_equals_parent': max_diff, 'v04_cost_finite': bool(np.all(np.isfinite(costs))),
              'v04_level': e.v04_level, 'short_frac': e.su['short_frac'], 'finite_120_steps': fin}
    ok = (checks['obs_space_match'] and fin and checks['reference'] == want_ref and checks['action_dim'] == 8 and checks['actor_obs_dim'] == 106
          and max_diff < 1e-6 and checks['v04_cost_finite'] and abs(checks['short_frac'] - 0.15) < 1e-9)
    venv.close()
    print('DRY RUN (no PPO update, nothing written):\n' + json.dumps({'info': info, 'checks': checks}, indent=1, default=str))
    print('DRY RUN OK' if ok else 'DRY RUN FAILED')
    return ok


def main():
    a = parser().parse_args()
    run_dir = check_args(a)
    if a.dry_run:
        sys.exit(0 if dry_run(a) else 1)
    if run_dir.exists() and any(run_dir.iterdir()):
        raise SystemExit(f'{run_dir} exists and is not empty (nothing is overwritten)')
    from stable_baselines3.common.vec_env import SubprocVecEnv
    from blue_bot_rl.training import save_curriculum
    from blue_bot_rl.v2.callbacks_goal31 import CriticWarmup
    from blue_bot_rl.v2.callbacks_v2 import V2Stats
    run_dir.mkdir(parents=True, exist_ok=True)
    stamp = time.strftime('%Y%m%d_%H%M%S')
    model, venv, cfg_d, info, v4 = build(a, run_dir, a.n_envs, SubprocVecEnv)
    (run_dir / 'config_v2.json').write_text(json.dumps(cfg_d, indent=2))
    (run_dir / f'command_{stamp}.json').write_text(json.dumps({'argv': sys.argv, 'cwd': os.getcwd(), 'pid': os.getpid()}, indent=2))
    (run_dir / f'run_info_{stamp}.json').write_text(json.dumps({**info, 'started': stamp, 'pid': os.getpid()}, indent=2, default=str) + '\n')
    sched = V04Schedule(run_dir, cfg_d, a.arm, every=a.ckpt_every, dev_n=a.dev_n)
    sched.health = v4.PPOHealth(model, run_dir)
    print(f"V04 {a.arm}: {info['source']} -> {run_dir}; {a.timesteps:,} new steps; reference {info['reference']}; obs {info['obs_dim']}", flush=True)
    t0 = time.time()
    try:
        model.learn(total_timesteps=a.timesteps, callback=[V2Stats(run_dir), CriticWarmup(a.critic_warmup), sched], reset_num_timesteps=False)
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
        sched._write()
        done = {'stopped': sched.stop, 'new_steps': sched.new_steps() if sched.origin is not None else 0, 'hours': (time.time() - t0) / 3600,
                'best_dev': sched.state['best_dev']}
        (run_dir / 'DONE.json').write_text(json.dumps(done, indent=1, default=float) + '\n')
        print(f'saved {run_dir}; ' + (f'STOPPED: {sched.stop}' if sched.stop else 'budget finished') + f'; {json.dumps(done, default=float)}', flush=True)


if __name__ == '__main__':
    main()
