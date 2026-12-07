#!/usr/bin/env python3
"""V03 Balance-Aware Juan PILOT (SIMULATION ONLY; the user runs it - never started automatically).

    .venv/bin/python v03_balance_juan/v03_train.py --arm att_j500 --run-dir runs_v2/v03_att_j500_pilot
    .venv/bin/python v03_balance_juan/v03_train.py --arm att_j500 --run-dir /tmp/x --dry-run   # builds everything, stops BEFORE learn

ARMS (same environment, reward, randomization, budget and seeds; they differ only in what is being tested):
  att_j500   attitude observation (140 inputs, zero-initialised) + V03 env, initialised from Juan 500K
  att_v2     attitude observation + V03 env, initialised from Goal V2 (its weights; Juan reference in the env)
  base_j500  CONTROL: original 137 inputs + V03 env (randomization / reward only), initialised from Juan 500K
Environment: v03_env (Juan reference, measured mass, correlated stiffness + stiff-and-slow corner, CoM / lean / pitch-kick
startup randomization, Goal SU startup terms with sagittal caps + foot-edge term; V3.1 / pace levels 0 = no speed work).
PPO (the Juan runs' conservative settings): lr 3e-5, clip 0.1, target KL 0.01, 5 epochs, 10 envs x 2048, batch 4096,
init std 0.08, 40,960-step critic warm-up, Goal V4 PPO-health stop. Startup terms ramp 0 -> 1 over the first 150k steps.
Checkpoint every 50k (+ VecNormalize + curriculum + config). GUARD at every checkpoint on V03_QUICK seeds (baselines Juan
500K and Goal V2 on the same seeds, evaluated once): stop when two consecutive checkpoints have all-cell unsafe >
max(baselines) + 0.25, forward < 0.6 x Juan 500K or 1 m success < Juan 500K - 0.4, or a NaN metric, or PPO health fails.
No speed optimisation here: v03_post.py applies the advance gate on the LOCKED final set.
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
PATHS = [str(ROOT), str(ROOT / 'juan_imitation'), str(ROOT / 'startup_stability_exp'), str(ROOT / 'ss10m_exp'), str(HERE)]
for p in PATHS:
    if p not in sys.path:
        sys.path.insert(0, p)
os.environ['PYTHONPATH'] = os.pathsep.join(PATHS + [os.environ.get('PYTHONPATH', '')])

import numpy as np  # noqa: E402
from stable_baselines3.common.callbacks import BaseCallback  # noqa: E402

J500 = ROOT / 'runs_v2' / 'juan_50m_measured' / 'checkpoints' / 'checkpoint_500k'
V2 = ROOT / 'runs_v2' / 'walk_v2_goal2_5m' / 'best_goal_policy'
ARMS = {'att_j500': ('att', 'j500'), 'att_v2': ('att', 'v2'), 'base_j500': ('base', 'j500')}
SU_RAMP = 150_000
PROTECTED = ('walk_v2_goal2_5m', 'juan_50m_measured', 'walk_ji_juan_ref_pilot', 'walk_ji_measured_pilot', 'ss10m_juan500k')


def source_files(init):
    if init == 'j500':
        return Path(str(J500) + '.zip'), Path(str(J500) + '_vecnormalize.pkl'), Path(str(J500) + '_curriculum.json')
    return V2 / 'final_model.zip', V2 / 'vecnormalize.pkl', V2 / 'curriculum.json'


def v03_score(s):
    """ranking only (guards use explicit thresholds): ss_eval.safety_score + extra weight on stiff/slow and late failures."""
    import ss_eval as E
    return E.safety_score(s) - 2.0 * s.get('unsafe_stiff_slow', 0.0) - 1.0 * s.get('unsafe_late', 0.0)


class V03Schedule(BaseCallback):
    def __init__(self, run_dir, cfg_d, arch, every=50_000, quick_n=2, workers=8, guard=True):
        super().__init__()
        self.dir, self.cfg_d, self.arch, self.every, self.quick_n, self.workers, self.guard_on = Path(run_dir), cfg_d, arch, int(every), quick_n, workers, guard
        self.health, self.stop, self.origin, self.next_ck, self.pool, self.base, self.prev_bad = None, None, None, None, None, None, False
        self.state = {'arch': arch, 'checkpoints': [], 'guard': [], 'best': None}

    def new_steps(self):
        return int(self.num_timesteps) - self.origin

    def _push(self):
        su = min(1.0, self.new_steps() / SU_RAMP)
        self.training_env.env_method('set_ss_state', {'stage': 1, 'su': su, 'v31': 0.0, 'pace': 0.0})
        self.logger.record('v03/su_level', su)
        self.su = su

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
        self.state['checkpoints'].append({'name': stem.name, 'new_steps': self.new_steps(), 'su_level': self.su, 'time': time.time()})
        return stem

    def _guard(self, stem):
        import v03_eval as VE
        from train_ss10m import guard_decision
        if self.pool is None:
            self.pool = mp.get_context('spawn').Pool(self.workers)
        pols = {'cand': ((str(stem) + '.zip', str(stem) + '_vecnormalize.pkl'), 'juan', self.arch)}
        if self.base is None:
            pols.update({'juan_500k': VE.BASELINES['juan_500k'], 'goal_v2': VE.BASELINES['goal_v2']})
        S = VE.summarize(VE.evaluate(pols, VE.seed_set('V03_QUICK', self.quick_n), self.pool))
        if self.base is None:
            self.base = {'juan_500k': S['juan_500k'], 'goal_v2': S['goal_v2']}
            (self.dir / 'baselines_quick.json').write_text(json.dumps({k: {x: y for x, y in v.items() if x != 'cells'} for k, v in self.base.items()}, indent=1, default=float))
        c, j, g = S['cand'], self.base['juan_500k'], self.base['goal_v2']
        bad, why, stop = guard_decision(c, j, g, self.prev_bad)
        self.prev_bad = bad
        score = v03_score(c)
        row = {'checkpoint': stem.name, 'new_steps': self.new_steps(), 'su_level': self.su, 'score': score, 'bad': bad,
               **{k: v for k, v in c.items() if k != 'cells'}}
        path = self.dir / 'metrics.csv'
        new = not path.exists()
        with open(path, 'a', newline='') as f:
            w = csv.DictWriter(f, fieldnames=list(row))
            if new:
                w.writeheader()
            w.writerow(row)
        self.state['guard'].append({'checkpoint': stem.name, 'bad': bad, 'why': why})
        if not bad and (self.state['best'] is None or score > self.state['best']['score']):
            self.state['best'] = {'checkpoint': stem.name, 'score': score, 'new_steps': self.new_steps()}
        print(f"[V03 guard] {stem.name}: unsafe {c['unsafe_all']:.2f} (J500 {j['unsafe_all']:.2f}, V2 {g['unsafe_all']:.2f}); "
              f"stiff/slow {c['unsafe_stiff_slow']:.2f} (J500 {j['unsafe_stiff_slow']:.2f}, V2 {g['unsafe_stiff_slow']:.2f}); early {c['unsafe_early']:.2f} "
              f"late {c['unsafe_late']:.2f}; startup fwd pitch {c['su_fwd_pitch_deg']:.1f} deg; 1 m {c['reached_1m']:.2f} in {c['time_to_1m_s']:.1f} s; "
              f"score {score:.2f}" + (f"  BAD: {'; '.join(why)}" if bad else ''), flush=True)
        if stop:
            self.stop = 'collapse guard (2 consecutive): ' + '; '.join(why)

    def _write(self):
        self.state.update({'stopped': self.stop, 'new_steps': self.new_steps() if self.origin is not None else 0, 'updated': time.time()})
        (self.dir / 'v03_state.json').write_text(json.dumps(self.state, indent=1, default=float) + '\n')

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
            print(f'[V03] STOPPING: {self.stop}', flush=True)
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
        from v03_env import make_env_class
        env = Monitor(make_env_class(cfg_d)(cfg_d))
        env.reset(seed=seed + rank)
        return env
    return _init


def build(a, run_dir, n_envs, vec_cls):
    """-> (model, venv, cfg_d, info). Shared by training and --dry-run (identical construction)."""
    import importlib.util
    from stable_baselines3 import PPO
    from stable_baselines3.common.vec_env import VecNormalize
    from blue_bot_rl.v2.config_v2 import V2Config
    from v03_env import make_v03, V03ObsEnv
    arch, init = ARMS[a.arm]
    cfg = V2Config.from_dict(json.loads(Path(str(J500) + '_config.json').read_text()))    # Juan reference + measured mass
    make_v03(cfg, attitude_obs=(arch == 'att'))
    cfg_d = cfg.to_dict()
    mz, vz, cz = source_files(init)
    for f in (mz, vz):
        if not f.exists():
            raise SystemExit(f'missing {f}')
    ppo = {'learning_rate': a.lr, 'clip_range': a.clip_range, 'target_kl': a.target_kl, 'n_epochs': a.n_epochs,
           'n_steps': max(1, a.rollout // n_envs), 'batch_size': a.batch_size}
    venv_raw = vec_cls([make_env(cfg_d, i, a.seed) for i in range(n_envs)])
    surgery = None
    if arch == 'att':
        import v03_surgery as S
        probe = V03ObsEnv(cfg_d)
        model, venv, src, vn_old = S.extend(mz, vz, probe, venv_raw, ppo_kwargs=ppo, tensorboard_log=str(run_dir) if run_dir else None)
        surgery = {'src': src, 'vn_old': vn_old}
    else:
        venv = VecNormalize.load(str(vz), venv_raw)
        model = PPO.load(str(mz), env=venv, device='cpu', tensorboard_log=str(run_dir) if run_dir else None, custom_objects=ppo)
    venv.training = True
    model.policy.log_std.data.fill_(math.log(a.init_std))
    cur = json.loads(cz.read_text()) if cz.exists() else {}
    if cur:
        venv.env_method('set_curriculum_state', cur)
    spec = importlib.util.spec_from_file_location('v4_train', ROOT / 'scripts' / 'v4_train.py')
    v4 = importlib.util.module_from_spec(spec); spec.loader.exec_module(v4)
    info = {'arm': a.arm, 'arch': arch, 'init': init, 'source': str(mz), 'source_vecnormalize': str(vz), 'source_total_timesteps': int(model.num_timesteps),
            'ppo': ppo, 'init_std': a.init_std, 'critic_warmup': a.critic_warmup, 'timesteps': a.timesteps, 'ckpt_every': a.ckpt_every,
            'su_ramp': SU_RAMP, 'v03': cfg_d['robust']['v03'], 'obs_dim': int(model.observation_space.shape[0]),
            'actor_obs_dim': int(model.policy_kwargs['actor_obs_dim']), 'simulation_only': True}
    return model, venv, cfg_d, info, v4, surgery


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--arm', choices=sorted(ARMS), required=True)
    p.add_argument('--run-dir', required=True)
    p.add_argument('--timesteps', type=int, default=500_000)
    p.add_argument('--ckpt-every', type=int, default=50_000)
    p.add_argument('--quick-n', type=int, default=2)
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
    a = p.parse_args()
    if a.lr > 3e-5 or a.clip_range > 0.1 or a.target_kl > 0.01 or not 0 < a.init_std <= 0.10:
        raise SystemExit('conservative PPO only: lr <= 3e-5, clip <= 0.1, target KL <= 0.01, 0 < init std <= 0.10')
    if not 50_000 <= a.timesteps <= 1_000_000:
        raise SystemExit('the V03 pilot is limited to 50k .. 1,000,000 new steps')
    run_dir = Path(a.run_dir).resolve()
    if any(run_dir == ROOT / 'runs_v2' / n or (ROOT / 'runs_v2' / n) in run_dir.parents for n in PROTECTED):
        raise SystemExit(f'{run_dir} is a protected run directory')
    if a.dry_run:
        from stable_baselines3.common.vec_env import DummyVecEnv
        model, venv, cfg_d, info, v4, surg = build(a, None, 2, DummyVecEnv)
        e = venv.envs[0].unwrapped
        checks = {'obs_space_match': model.observation_space.shape == venv.observation_space.shape == venv.obs_rms.mean.shape,
                  'env_class': type(e).__name__, 'reference': type(e.reference).__name__, 'crouch_m': e.reference.p.crouch_m,
                  'actor_obs_dim': int(model.policy_kwargs['actor_obs_dim'])}
        if surg is not None:
            import v03_surgery as S
            from v03_env import V03Env, V03ObsEnv
            import copy
            cfg_old = copy.deepcopy(cfg_d); cfg_old['robust']['v03']['attitude_obs'] = False
            eo, en = V03Env(cfg_old), V03ObsEnv(cfg_d)
            for x in (eo, en):
                x.eval_case, x.cfg.randomization.enabled = 'nominal', False
            checks['identity_vs_source'] = S.identity_check(surg['src'], surg['vn_old'], model, venv, eo, en, steps=80, seed=1)
        venv.training = False
        obs = venv.reset()
        fin = True
        for _ in range(80):
            act, _ = model.predict(obs, deterministic=True)
            obs, _, _, _ = venv.step(act)
            fin &= bool(np.all(np.isfinite(obs)))
        checks['finite_80_steps'] = fin
        ok = checks['obs_space_match'] and fin and checks['reference'] == 'JuanReference' and (
            surg is None or (checks['identity_vs_source']['max_action_diff'] < 1e-5 and checks['identity_vs_source']['max_value_diff'] < 1e-3))
        venv.close()
        print('DRY RUN (no PPO update, nothing written):\n' + json.dumps({'info': info, 'checks': checks}, indent=1, default=str))
        print('DRY RUN OK' if ok else 'DRY RUN FAILED')
        sys.exit(0 if ok else 1)
    if run_dir.exists() and any(run_dir.iterdir()):
        raise SystemExit(f'{run_dir} exists and is not empty (nothing is overwritten)')
    from stable_baselines3.common.vec_env import SubprocVecEnv
    from blue_bot_rl.training import save_curriculum
    from blue_bot_rl.v2.callbacks_goal31 import CriticWarmup
    from blue_bot_rl.v2.callbacks_v2 import V2Stats
    run_dir.mkdir(parents=True, exist_ok=True)
    stamp = time.strftime('%Y%m%d_%H%M%S')
    model, venv, cfg_d, info, v4, _ = build(a, run_dir, a.n_envs, SubprocVecEnv)
    (run_dir / 'config_v2.json').write_text(json.dumps(cfg_d, indent=2))
    (run_dir / f'command_{stamp}.json').write_text(json.dumps({'argv': sys.argv, 'cwd': os.getcwd(), 'pid': os.getpid()}, indent=2))
    (run_dir / f'run_info_{stamp}.json').write_text(json.dumps({**info, 'started': stamp, 'pid': os.getpid()}, indent=2, default=str) + '\n')
    sched = V03Schedule(run_dir, cfg_d, info['arch'], every=a.ckpt_every, quick_n=a.quick_n)
    sched.health = v4.PPOHealth(model, run_dir)
    print(f"V03 pilot {a.arm}: {info['source']} -> {run_dir}; {a.timesteps:,} new steps; obs {info['obs_dim']} (actor {info['actor_obs_dim']})", flush=True)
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
                'best': sched.state['best']}
        (run_dir / 'DONE.json').write_text(json.dumps(done, indent=1, default=float) + '\n')
        print(f'saved {run_dir}; ' + (f'STOPPED: {sched.stop}' if sched.stop else 'budget finished') + f'; {json.dumps(done, default=float)}', flush=True)


if __name__ == '__main__':
    main()
