#!/usr/bin/env python3
"""BlueBot Walk V8 training, one branch (SIMULATION ONLY; the user launches run_v8.sh, nothing starts automatically).

    .venv/bin/python experiments/walk_v8/v8/v8_train.py --branch A --run-dir experiments/walk_v8/runs/v8_A --max-steps 1200000
    .venv/bin/python experiments/walk_v8/v8/v8_train.py --branch C --run-dir /tmp/x --dry-run     # builds and checks, no PPO update

RESUMABLE: a run dir with DONE.json is skipped (exit 0); a run dir with checkpoints but no DONE.json continues from its latest
checkpoint (model, reward normaliser, monitor state) up to the same --max-steps; otherwise a fresh start.

WHAT TRAINS (identical in A / B / C): one residual e on top of the frozen V06-A2 400K composite (env_v8.V8Env),
    a = clip(a_V05A + w d_A2 + K8 e, -1, 1),  K8 = 0.5, e's inputs = the 116 Pi-available entries.
  init = V06-A2 400K's learner (actor + critic) with the actor OUTPUT LAYER ZEROED -> e = 0 at step 0 (the Pi walker exactly);
  V06-A2's reward normaliser; applied exploration std 0.09 action units (V06-A2's), learner std 0.18.
  PPO = V06-A2's settings: lr 3e-5, clip 0.1, target KL 0.01, 10 epochs, rollout 4096 (8 x 512), batch 512, gamma 0.99, lambda 0.95;
  critic warm-up 40,960 steps (actor frozen; V8's value targets differ from V06-A2's), as V06-A2 did.
  Same seed, same non-friction randomization, same objective (env_v8.R8), same budget. ONLY the friction treatment differs
  (results/friction_frozen.json, frozen by probe.py before training).

MONITOR (every 250k steps, V8_DEV seeds 12 x {v7_shell, v7_cad}; never V8_FINAL): the checkpoint and the parent (cached) on the SAME
episodes in 4 conditions: Pi profile at grip A, B, N(ormal/high) and the native 0.065 profile at grip N.
  low   = mean walk_score over (pi, A) and (pi, B)                                         <- what V8 is for
  SAFE  = stops <= parent + 0.08 in every condition; (pi, N) walk_score >= parent - 0.05; (native, N) walk_score >= parent - 0.08;
          return success (mean over A / B / N) >= parent - 0.08
  SEVERE = stops > parent + 0.25 in any condition -> stop the branch.
  best_safe.json = the SAFE checkpoint with the highest 'low' (never overwritten by a worse one). PPO health (approx-KL > 0.04 /
  negative explained variance, scripts/v4_train.PPOHealth) -> stop. Budgets are equal; no plateau stop (fair comparison).
"""
import argparse
import csv
import json
import math
import os
import pickle
import re
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as CM  # noqa: E402
import v8_eval as VE  # noqa: E402
from stable_baselines3.common.callbacks import BaseCallback  # noqa: E402

PPO_ = dict(lr=3e-5, clip=0.1, kl=0.01, epochs=10, rollout=4096, batch=512, warmup=40_960)
MON = dict(every=int(os.environ.get('V8_MON_EVERY', 250_000)), n=12, stop_margin=0.08, normal_margin=0.05, native_margin=0.08, ret_margin=0.08, severe=0.25)
CONDS = [('pi', 'A'), ('pi', 'B'), ('pi', 'N'), ('native', 'N')]
KL_MAX = 0.04


def learner_std():
    return CM.PPO_STD_APPLIED / CM.K8


def branch_friction(branch):
    fr = CM.frozen_friction()
    return {k: v for k, v in fr[branch].items() if k in ('kind', 'mu', 'bands')}


def build(branch, run_dir, n_envs, vec_cls, seed=0, resume_stem=None):
    import torch as th
    from stable_baselines3 import PPO
    from stable_baselines3.common.vec_env import VecNormalize
    from env_v8 import make_env
    pf = CM.PARENT_FILES
    for k, f in pf.items():
        if not f.exists():
            raise SystemExit(f'missing parent file {f}')
    cfg_d = CM.v8_config(branch, branch_friction(branch))
    venv = VecNormalize(vec_cls([make_env(cfg_d, i, seed) for i in range(n_envs)]), norm_obs=False, norm_reward=True, gamma=0.99)
    ppo = {'learning_rate': PPO_['lr'], 'clip_range': PPO_['clip'], 'target_kl': PPO_['kl'], 'n_epochs': PPO_['epochs'],
           'n_steps': max(1, PPO_['rollout'] // n_envs), 'batch_size': PPO_['batch'], 'gamma': 0.99, 'gae_lambda': 0.95, 'ent_coef': 0.0,
           'vf_coef': 0.5, 'max_grad_norm': 1.0}
    src = (str(resume_stem) + '.zip') if resume_stem else str(pf['a2_zip'])
    model = PPO.load(src, env=venv, device='cpu', tensorboard_log=str(run_dir) if run_dir else None, custom_objects=ppo)
    with open((str(resume_stem) + '_vecnormalize.pkl') if resume_stem else pf['a2_vecnormalize'], 'rb') as f:
        venv.ret_rms = pickle.load(f).ret_rms
    venv.clip_reward = 10.0
    if not resume_stem:
        import v06_startup as S
        S.zero_actor_output(model.policy)                           # e = 0 at step 0 (V8 = the Pi's V06-A2 composite)
        with th.no_grad():
            model.policy.log_std.fill_(math.log(learner_std()))
        model.num_timesteps = 0                                      # PPO.load restores V06-A2's own 400k counter
        model._num_timesteps_at_start = 0
    model.set_random_seed(seed)
    CM.push_state(venv)
    info = {'experiment': 'BlueBot Walk V8', 'branch': branch, 'friction': cfg_d['robust']['v8']['friction'],
            'parent': 'V06-A2 400K composite (frozen; the Pi walker)', 'init': src + ('' if resume_stem else ' with action_net zeroed; critic kept'),
            'resumed': bool(resume_stem), 'k8': CM.K8, 'learner_std': learner_std(), 'applied_std': CM.PPO_STD_APPLIED, 'ppo': ppo,
            'critic_warmup': PPO_['warmup'], 'monitor': MON, 'mass': CM.MASS, 'parent_sha256': {k: CM.sha(v) for k, v in pf.items()},
            'simulation_only': True}
    return model, venv, cfg_d, info


class V8Schedule(BaseCallback):
    def __init__(self, run_dir, cfg_d, max_steps, workers=8, state=None):
        super().__init__()
        self.dir, self.cfg_d, self.max_steps, self.workers = Path(run_dir), cfg_d, int(max_steps), workers
        self.pool, self.base_rows, self.health, self.stop, self.stop_kind = None, None, None, None, None
        self.state = state or {'checkpoints': [], 'best_safe': None, 'resumes': []}
        self.next_ck = None
        self.fr = CM.frozen_friction()
        self.real_f = None

    def _on_training_start(self):
        (self.dir / 'checkpoints').mkdir(parents=True, exist_ok=True)
        n = int(self.num_timesteps)
        self.next_ck = (n // MON['every'] + 1) * MON['every']
        new = not (self.dir / 'realized_friction.csv').exists()
        self.real_f = open(self.dir / 'realized_friction.csv', 'a', newline='')
        self.real_w = csv.writer(self.real_f)
        if new:
            self.real_w.writerow(['steps', 'kind', 'band', 'mu', 'mu_eff', 'stopped', 'travel_m', 'slide_mm', 'steps_clean', 'ret_success'])
        # resume after an interruption: a checkpoint saved but not yet evaluated (killed during its monitor run) is evaluated first
        seen = {c['checkpoint'] for c in self.state['checkpoints']}
        for z in sorted(self.dir.glob('checkpoints/checkpoint_*k.zip'), key=lambda p: int(re.findall(r'(\d+)k', p.name)[-1])):
            k = int(re.findall(r'(\d+)k', z.name)[-1]) * 1000
            if z.stem not in seen and k <= n + 1000:
                print(f'[V8 {self.dir.name}] evaluating unevaluated checkpoint {z.stem} (interrupted before its monitor run)', flush=True)
                rec = self.evaluate_checkpoint(str(z)[:-4])
                rec['steps'] = k
                self._record(rec)
        if self.state['checkpoints']:
            self._write()

    def evaluate_checkpoint(self, stem):
        if self.pool is None:
            self.pool = VE.pool(self.workers)
        s = VE.seeds('V8_DEV', MON['n'])
        cand = f'V8:{stem}.zip'
        if self.base_rows is None:
            self.base_rows = {c: VE.evaluate(['PARENT'], c[0], c[1], s, self.pool, self.fr) for c in CONDS}
        rec = {'checkpoint': Path(stem).name, 'steps': int(self.num_timesteps) if getattr(self, 'model', None) is not None else 0}
        safe, severe, why = True, False, []
        for prof, grip in CONDS:
            rows = VE.evaluate([cand], prof, grip, s, self.pool, self.fr) + self.base_rows[(prof, grip)]
            c, b = VE.summarize(rows, cand), VE.summarize(rows, 'PARENT')
            key = f'{prof}_{grip}'
            rec[key] = {'cand': c, 'parent': b, 'paired': {k: VE.paired(rows, cand, 'PARENT', k) for k in ('walk_score', 'travel_m', 'slide_rate', 'steps')}}
            if c['stopped'] > b['stopped'] + MON['stop_margin']:
                safe = False
                why.append(f"{key} stops {c['stopped']:.2f} > parent {b['stopped']:.2f} + {MON['stop_margin']}")
            if c['stopped'] > b['stopped'] + MON['severe']:
                severe = True
        if rec['pi_N']['cand']['walk_score'] < rec['pi_N']['parent']['walk_score'] - MON['normal_margin']:
            safe = False
            why.append(f"pi_N walk_score {rec['pi_N']['cand']['walk_score']:.2f} < parent {rec['pi_N']['parent']['walk_score']:.2f} - {MON['normal_margin']}")
        if rec['native_N']['cand']['walk_score'] < rec['native_N']['parent']['walk_score'] - MON['native_margin']:
            safe = False
            why.append(f"native walk_score {rec['native_N']['cand']['walk_score']:.2f} < parent {rec['native_N']['parent']['walk_score']:.2f} - {MON['native_margin']}")
        rc = np.mean([rec[f'pi_{g}']['cand']['ret_success'] for g in 'ABN'])
        rp = np.mean([rec[f'pi_{g}']['parent']['ret_success'] for g in 'ABN'])
        if rc < rp - MON['ret_margin']:
            safe = False
            why.append(f'return success {rc:.2f} < parent {rp:.2f} - {MON["ret_margin"]}')
        rec['low'] = 0.5 * (rec['pi_A']['cand']['walk_score'] + rec['pi_B']['cand']['walk_score'])
        rec['low_parent'] = 0.5 * (rec['pi_A']['parent']['walk_score'] + rec['pi_B']['parent']['walk_score'])
        rec['ret_success'], rec['ret_success_parent'] = float(rc), float(rp)
        rec['verdict'] = 'SEVERE' if severe else 'SAFE' if safe else 'NOT_SAFE'
        rec['why'] = why
        return rec

    def _save(self):
        n = int(self.num_timesteps)
        stem = self.dir / 'checkpoints' / f'checkpoint_{n // 1000}k'
        self.model.save(str(stem) + '.zip', exclude=['train'])
        self.training_env.save(str(stem) + '_vecnormalize.pkl')
        Path(str(stem) + '_config.json').write_text(json.dumps(self.cfg_d, indent=1))
        return stem

    def _checkpoint(self):
        stem = self._save()
        self._record(self.evaluate_checkpoint(stem))

    def _record(self, rec):
        self.state['checkpoints'].append(rec)
        A, Bc, N, nat = rec['pi_A'], rec['pi_B'], rec['pi_N'], rec['native_N']

        def f(x, k, fmt='{:.2f}'):
            return f"{fmt.format(x['cand'][k])} ({fmt.format(x['parent'][k])})"
        print(f"[V8 {self.dir.name} {rec['checkpoint']} {time.strftime('%H:%M:%S')}] {rec['verdict']} | low {rec['low']:.3f} (parent {rec['low_parent']:.3f}) | "
              f"A: score {f(A, 'walk_score')} travel {f(A, 'travel_m', '{:.3f}')} slide {f(A, 'slide_rate', '{:.0f}')} steps {f(A, 'steps', '{:.0f}')} stops {f(A, 'stopped')} | "
              f"B: score {f(Bc, 'walk_score')} slide {f(Bc, 'slide_rate', '{:.0f}')} | N: score {f(N, 'walk_score')} stops {f(N, 'stopped')} | "
              f"native: score {f(nat, 'walk_score')} stops {f(nat, 'stopped')} | return {rec['ret_success']:.2f} ({rec['ret_success_parent']:.2f})"
              + (f" | {'; '.join(rec['why'])}" if rec['why'] else ''), flush=True)
        if rec['verdict'] == 'SEVERE':
            self.stop, self.stop_kind = 'severe: ' + '; '.join(rec['why']), 'severe'
            return
        if rec['verdict'] == 'SAFE':
            best = self.state['best_safe']
            if best is None or rec['low'] > best['low']:
                self.state['best_safe'] = {'checkpoint': rec['checkpoint'], 'low': rec['low'], 'steps': rec['steps']}
                (self.dir / 'best_safe.json').write_text(json.dumps(self.state['best_safe'], indent=1) + '\n')

    def _write(self):
        self.state.update({'stopped': self.stop, 'stop_kind': self.stop_kind, 'steps': int(self.num_timesteps), 'updated': time.time()})
        (self.dir / 'v8_state.json').write_text(json.dumps(self.state, indent=1, default=float) + '\n')
        if self.state['checkpoints']:
            with open(self.dir / 'monitor.csv', 'w', newline='') as f:
                w = csv.writer(f)
                sub = ['walk_score', 'walk_ok', 'stopped', 'ret_success', 'travel_m', 'slide_rate', 'steps', 'clear_mm']
                w.writerow(['checkpoint', 'steps', 'verdict', 'low', 'low_parent'] + [f'{p}_{g}_{who}_{k}' for p, g in CONDS for who in ('cand', 'parent') for k in sub])
                for r in self.state['checkpoints']:
                    w.writerow([r['checkpoint'], r['steps'], r['verdict'], r['low'], r['low_parent']]
                               + [r[f'{p}_{g}'][who][k] for p, g in CONDS for who in ('cand', 'parent') for k in sub])

    def _on_step(self):
        if self.health is not None and self.health.reason and not self.stop:
            self.stop, self.stop_kind = self.health.reason, 'ppo'
        for info in self.locals.get('infos', []):
            v = info.get('v8')
            if v:
                self.real_w.writerow([int(self.num_timesteps), v['kind'], v['band'], round(v['mu'], 4), round(v['mu_eff'], 4) if np.isfinite(v['mu_eff']) else '',
                                      v['stopped'], round(v['travel_m'], 4), round(v['slide_mm'], 1), v['steps'], v['ret_success']])
                for k in ('stopped', 'travel_ratio', 'slide_mm', 'steps', 'ret_success', 'e_abs_mean', 'c8_lag', 'c8_slip'):
                    x = v.get(k, float('nan'))
                    if np.isfinite(x):
                        self.logger.record_mean(f'v8_ep/{k}_{v["kind"]}', float(x))
        if not self.stop and self.num_timesteps >= self.next_ck:
            self.next_ck += MON['every']
            self.real_f.flush()
            self._checkpoint()
            self._write()
        if not self.stop and self.num_timesteps >= self.max_steps:
            self.stop, self.stop_kind = f'budget {self.max_steps // 1000}k reached', 'budget'
        if self.stop:
            print(f'[V8 {self.dir.name}] STOPPING ({self.stop_kind}): {self.stop}', flush=True)
            self._write()
            return False
        return True

    def _on_training_end(self):
        self._write()
        if self.real_f:
            self.real_f.close()
        if self.pool is not None:
            self.pool.close()
            self.pool.join()
            self.pool = None


class Warmup(BaseCallback):
    """V06-A2's critic warm-up (actor frozen for the first `steps` steps of the branch; not repeated on resume)."""

    def __init__(self, steps):
        super().__init__()
        self.steps, self.frozen = int(steps), []

    def _on_training_start(self):
        if int(self.num_timesteps) < self.steps:
            p = self.model.policy
            self.frozen = [q for q in list(p.mlp_extractor.policy_net.parameters()) + list(p.action_net.parameters()) + [p.log_std] if q.requires_grad]
            for q in self.frozen:
                q.requires_grad_(False)
            print(f'[critic warm-up] actor frozen until {self.steps:,} steps', flush=True)

    def _on_step(self):
        if self.frozen and int(self.num_timesteps) >= self.steps:
            for q in self.frozen:
                q.requires_grad_(True)
            self.frozen = []
            print(f'[critic warm-up] done at {int(self.num_timesteps):,} steps', flush=True)
        return True


def check_run_dir(p):
    rd = Path(p).resolve()
    if CM.REPO.resolve() in rd.parents or rd == CM.REPO.resolve():
        raise SystemExit(f'{rd} is inside repo/ (existing walkers and runs are protected); use experiments/walk_v8/runs/...')
    return rd


def latest_checkpoint(run_dir):
    cks = sorted((run_dir / 'checkpoints').glob('checkpoint_*k.zip'), key=lambda p: int(re.findall(r'(\d+)k', p.name)[-1]))
    return Path(str(cks[-1])[:-4]) if cks else None


def dry_run(branch, seed=0):
    """full setup with 2 workers, 300 env steps with the initial policy (deterministic), friction / mass / config checks."""
    from stable_baselines3.common.vec_env import DummyVecEnv
    model, venv, cfg_d, info = build(branch, None, 2, DummyVecEnv, seed)
    w = venv.envs[0].env
    obs = venv.reset()
    fin, max_e = True, 0.0
    for _ in range(300):
        act, _ = model.predict(obs, deterministic=True)
        max_e = max(max_e, float(np.abs(act).max()))
        obs, r, d, infos = venv.step(act)
        fin &= bool(np.all(np.isfinite(obs)) and np.all(np.isfinite(r)))
    kinds, mus, bands, kg = [], [], [], []
    for k in range(60):
        _, inf = w.reset(seed=900 + k)
        st = inf['v8_start']
        kinds.append(st['kind'])
        mus.append(st['mu_eff'])
        bands.append(st['band'])
        kg.append(float(w.env.model.body_mass[1:].sum()))
    parent = json.loads(CM.PARENT_FILES['a2_config'].read_text())
    diff = sorted(k for k in set(cfg_d['robust']) | set(parent['robust']) if cfg_d['robust'].get(k) != parent['robust'].get(k))
    other = sorted(k for k in set(cfg_d) | set(parent) if k != 'robust' and cfg_d.get(k) != parent.get(k))
    std = float(np.exp(model.policy.log_std.detach().numpy()).mean())
    mus = np.array(mus, float)
    checks = {'finite': fin, 'max_abs_e_300_steps': max_e, 'pi_share': kinds.count('pi') / len(kinds),
              'mu_eff_min_mean_max': [float(np.nanmin(mus)), float(np.nanmean(mus)), float(np.nanmax(mus))],
              'bands': {b: bands.count(b) for b in sorted(set(bands))}, 'friction': cfg_d['robust']['v8']['friction'],
              'mass_kg_min_mean_max': [min(kg), float(np.mean(kg)), max(kg)], 'config_robust_keys_changed_vs_v06a2': diff,
              'config_other_keys_changed': other, 'k8': w.k8, 'startup_k': w.k_s, 'learner_std': std, 'applied_std': std * w.k8}
    fr = cfg_d['robust']['v8']['friction']
    if fr['kind'] == 'fixed':
        fok = abs(checks['mu_eff_min_mean_max'][0] - fr['mu']) < 1e-9 and abs(checks['mu_eff_min_mean_max'][2] - fr['mu']) < 1e-9
    else:
        cnt = list(checks['bands'].values())
        fok = len(cnt) == 3 and max(cnt) - min(cnt) <= 1 and fr['bands'][0][0] - 1e-9 <= checks['mu_eff_min_mean_max'][0] and checks['mu_eff_min_mean_max'][2] <= fr['bands'][-1][1] + 1e-9
    ok = (fin and max_e == 0.0 and diff == ['juan', 'v8'] and not other and abs(checks['applied_std'] - CM.PPO_STD_APPLIED) < 1e-6
          and 0.4 <= checks['pi_share'] <= 0.8 and fok and 1.65 <= min(kg) and max(kg) <= 1.95)
    venv.close()
    return ok, {'info': info, 'checks': checks}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--branch', required=True, choices=CM.BRANCHES)
    ap.add_argument('--run-dir', required=True)
    ap.add_argument('--max-steps', type=int, required=True)
    ap.add_argument('--n-envs', type=int, default=8)
    ap.add_argument('--workers', type=int, default=8)
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--dry-run', action='store_true')
    ap.add_argument('--no-monitor', action='store_true', help='benchmark only: no checkpoint evaluation')
    a = ap.parse_args()
    if not 20_000 <= a.max_steps <= 12_000_000:
        raise SystemExit('V8 budget limited to 20k .. 12M steps per branch')
    run_dir = check_run_dir(a.run_dir)
    if a.dry_run:
        ok, rep = dry_run(a.branch, a.seed)
        print(f'V8 DRY RUN branch {a.branch} (no PPO update, nothing written):\n' + json.dumps(rep, indent=1, default=str))
        print('DRY RUN OK' if ok else 'DRY RUN FAILED')
        sys.exit(0 if ok else 1)
    if (run_dir / 'DONE.json').exists():
        print(f'[V8 {run_dir.name}] DONE.json present - branch complete, skipped', flush=True)
        return
    resume = latest_checkpoint(run_dir) if run_dir.exists() else None
    import importlib.util
    from stable_baselines3.common.vec_env import SubprocVecEnv
    run_dir.mkdir(parents=True, exist_ok=True)
    stamp = time.strftime('%Y%m%d_%H%M%S')
    model, venv, cfg_d, info = build(a.branch, run_dir, a.n_envs, SubprocVecEnv, a.seed, resume_stem=resume)
    state = None
    if resume:
        n_ck = int(model.num_timesteps)
        state = (json.loads((run_dir / 'v8_state.json').read_text()) if (run_dir / 'v8_state.json').exists()
                 else {'checkpoints': [], 'best_safe': None, 'resumes': []})
        state['checkpoints'] = [c for c in state['checkpoints'] if c['steps'] <= n_ck]
        bs = state.get('best_safe')
        if bs and bs['steps'] > n_ck:
            state['best_safe'] = None
        state.setdefault('resumes', []).append({'from': resume.name, 'steps': n_ck, 'at': stamp})
    (run_dir / 'config_v2.json').write_text(json.dumps(cfg_d, indent=2))
    (run_dir / f'run_info_{stamp}.json').write_text(json.dumps({**info, 'argv': sys.argv, 'cwd': os.getcwd(), 'pid': os.getpid(), 'started': stamp},
                                                               indent=2, default=str) + '\n')
    spec = importlib.util.spec_from_file_location('v4_train', CM.REPO / 'scripts' / 'v4_train.py')
    v4 = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(v4)
    sched = V8Schedule(run_dir, cfg_d, a.max_steps, workers=a.workers, state=state)
    if a.no_monitor:
        MON['every'] = 10 ** 12
    sched.health = v4.PPOHealth(model, run_dir, kl_max=KL_MAX)
    n0 = int(model.num_timesteps)
    print(f"[V8 {run_dir.name}] {time.strftime('%Y-%m-%d %H:%M:%S')} branch {a.branch} friction {info['friction']} | "
          f"{'RESUME from ' + resume.name if resume else 'fresh: ' + info['init']} | steps {n0:,} -> {a.max_steps:,}", flush=True)
    t0 = time.time()
    try:
        model.learn(total_timesteps=max(1, a.max_steps - n0), callback=[Warmup(PPO_['warmup']), sched], reset_num_timesteps=False)
    finally:
        model.save(run_dir / 'final_model', exclude=['train'])
        venv.save(str(run_dir / 'vecnormalize.pkl'))
        try:
            venv.close()
        except Exception:                        # noqa: BLE001
            pass
        sched._write()
        hours = (time.time() - t0) / 3600
        rate = (int(model.num_timesteps) - n0) / max(time.time() - t0, 1e-6)
        print(f'[V8 {run_dir.name}] {int(model.num_timesteps):,} steps, {hours:.2f} h this session, {rate:.0f} steps/s', flush=True)
        finished = sched.stop_kind in ('budget', 'severe', 'ppo') or int(model.num_timesteps) >= a.max_steps
        if finished and not a.no_monitor:
            done = {'branch': a.branch, 'stopped': sched.stop, 'stop_kind': sched.stop_kind, 'steps': int(model.num_timesteps),
                    'hours_last_session': hours, 'steps_per_s_last_session': rate, 'best_safe': sched.state['best_safe'],
                    'friction': info['friction'], 'finished': time.strftime('%Y-%m-%dT%H:%M:%S')}
            (run_dir / 'DONE.json').write_text(json.dumps(done, indent=1, default=float) + '\n')
            print(f'[V8 {run_dir.name}] DONE {json.dumps(done, default=float)}', flush=True)
        elif a.no_monitor:
            (run_dir / 'BENCH.json').write_text(json.dumps({'steps': int(model.num_timesteps) - n0, 'seconds': time.time() - t0, 'steps_per_s': rate}) + '\n')


if __name__ == '__main__':
    main()
