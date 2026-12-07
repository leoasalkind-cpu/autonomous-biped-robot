#!/usr/bin/env python3
"""BlueBot Walk V9 training, one branch (SIMULATION ONLY; the user launches run_v9.sh).

    .venv/bin/python experiments/walk_v9/v9/v9_train.py --branch B --run-dir experiments/walk_v9/runs/v9_B --max-steps 7000000
    .venv/bin/python experiments/walk_v9/v9/v9_train.py --branch B --run-dir /tmp/x --max-steps 60000 --no-monitor   # benchmark

RESUMABLE: DONE.json -> skipped; checkpoints without DONE.json -> continue from the latest checkpoint (model, reward normaliser,
monitor state); otherwise fresh. The run uses the config frozen at first launch (--config, default runs/config_used.json).

INIT (identical for all branches): the exact V8-C 8.5M checkpoint (actor, critic, learned log_std), i.e. V8's full controller
(frozen V05-A base + V06-A2 startup correction + e) and observation handling. Step-zero parity with frozen V8-C is checked by
v9_preflight (check 1). A fresh reward normaliser (V9's reward scale differs from V8's) and a critic warm-up (actor frozen) let the
value function adapt before the policy moves. PPO = V8's / V06-A2's settings (config9 train.ppo). Same seed, same friction bands,
same budget; ONLY the reward settings differ (config9 branches).

MONITOR (every train.monitor_every steps, V9_DEV seeds x {v7_shell, v7_cad} x grips low / medium / normal, never V9_FINAL): the
checkpoint vs frozen V8-C on the same episodes. ELIGIBLE = walking-stop rate <= V8-C's + select.max_stop_increase in every grip.
best.json = the eligible checkpoint with the highest mean walk_score9 (checkpoint_0k = V8-C itself is the fallback). The return to
crouch is reported, never a criterion. SEVERE (stops > V8-C + 0.5 in any grip) or PPO health (approx-KL > kl_stop) stops the branch.
"""
import argparse
import csv
import json
import os
import re
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common9 as C9  # noqa: E402
import v9_eval as VE  # noqa: E402
from stable_baselines3.common.callbacks import BaseCallback  # noqa: E402

SEVERE = 0.5


def build(branch, cfg, run_dir, n_envs, vec_cls, seed=0, resume_stem=None):
    import pickle
    from stable_baselines3 import PPO
    from stable_baselines3.common.vec_env import VecNormalize
    from env_v9 import make_env
    P = cfg['train']['ppo']
    cfg_d = C9.v9_cfg_d(branch, cfg)
    venv = VecNormalize(vec_cls([make_env(cfg_d, i, seed) for i in range(n_envs)]), norm_obs=False, norm_reward=True, gamma=P['gamma'])
    ppo = {'learning_rate': P['lr'], 'clip_range': P['clip'], 'target_kl': P['kl'], 'n_epochs': P['epochs'], 'n_steps': max(1, P['rollout'] // n_envs),
           'batch_size': P['batch'], 'gamma': P['gamma'], 'gae_lambda': P['lambda'], 'ent_coef': 0.0, 'vf_coef': 0.5, 'max_grad_norm': 1.0}
    src = (str(resume_stem) + '.zip') if resume_stem else str(C9.V8C) + '.zip'
    if not resume_stem and C9.sha(src) != C9.V8C_SHA256:
        raise SystemExit(f'{src} is not the Pi V8-C checkpoint (sha256 mismatch)')
    model = PPO.load(src, env=venv, device='cpu', tensorboard_log=str(run_dir) if run_dir else None, custom_objects=ppo)
    if resume_stem:
        with open(str(resume_stem) + '_vecnormalize.pkl', 'rb') as f:
            venv.ret_rms = pickle.load(f).ret_rms
    else:
        model.num_timesteps = 0                     # PPO.load restores V8-C's 8.75M counter
        model._num_timesteps_at_start = 0
    venv.clip_reward = 10.0
    model.set_random_seed(seed)
    C9.push_state(venv)
    info = {'experiment': 'BlueBot Walk V9', 'branch': branch, 'label': cfg['branches'][branch]['label'], 'init': src,
            'init_sha256': C9.sha(src), 'resumed': bool(resume_stem), 'ppo': ppo, 'critic_warmup': P['critic_warmup'],
            'branch_diff_vs_A': C9.branch_diff(branch, cfg), 'shares': cfg_d['robust']['v9']['shares'], 'simulation_only': True}
    return model, venv, cfg_d, info


class Schedule(BaseCallback):
    def __init__(self, run_dir, cfg, cfg_d, max_steps, workers, every, n_seeds, state=None):
        super().__init__()
        self.dir, self.cfg, self.cfg_d, self.max_steps, self.workers = Path(run_dir), cfg, cfg_d, int(max_steps), workers
        self.every, self.n_seeds = int(every), int(n_seeds)
        self.pool, self.base_rows, self.health, self.stop, self.stop_kind = None, None, None, None, None
        self.state = state or {'checkpoints': [], 'best': None, 'resumes': []}
        self.next_ck, self.ep_f = None, None

    def _on_training_start(self):
        (self.dir / 'checkpoints').mkdir(parents=True, exist_ok=True)
        n = int(self.num_timesteps)
        self.next_ck = (n // self.every + 1) * self.every
        new = not (self.dir / 'episodes_train.csv').exists()
        self.ep_f = open(self.dir / 'episodes_train.csv', 'a', newline='')
        self.ep_w = csv.writer(self.ep_f)
        self.cols = ['band', 'mu', 'stopped', 'stop', 'travel_m', 'steps', 'credit', 'r_total', 'r_walk', 'r9_progress', 'r9_grip', 'r9_straight',
                     'r9_steps', 'r9_startup', 'r_stop', 'r_ret', 'hw_factor_mean', 'inh_total', 'slide9_mm', 'head_max_deg', 'ret_success']
        if new:
            self.ep_w.writerow(['steps'] + self.cols)
        if self.every >= 10 ** 12:
            return                                                       # benchmark: no monitor
        if not self.state['checkpoints']:
            self._record(self.evaluate_checkpoint(None))                  # checkpoint_0k = V8-C itself (the fallback)
        seen = {c['checkpoint'] for c in self.state['checkpoints']}
        for z in sorted(self.dir.glob('checkpoints/checkpoint_*k.zip'), key=lambda p: int(re.findall(r'(\d+)k', p.name)[-1])):
            k = int(re.findall(r'(\d+)k', z.name)[-1]) * 1000
            if z.stem not in seen and k <= n + 1000:
                print(f'[V9 {self.dir.name}] evaluating unevaluated checkpoint {z.stem} (interrupted before its monitor run)', flush=True)
                rec = self.evaluate_checkpoint(str(z)[:-4])
                rec['steps'] = k
                self._record(rec)
        self._write()

    def evaluate_checkpoint(self, stem):
        if self.pool is None:
            self.pool = VE.pool(self.workers)
        s = VE.seeds('V9_DEV', self.n_seeds)
        if self.base_rows is None:
            self.base_rows = {g: VE.evaluate(['V8C'], g, s, self.pool) for g in VE.GRIPS}
        cand = 'V8C' if stem is None else f'V9:{stem}.zip'
        rec = {'checkpoint': 'checkpoint_0k' if stem is None else Path(stem).name, 'steps': 0 if stem is None else int(self.num_timesteps)}
        eligible, severe, why, scores = True, False, [], []
        for g in VE.GRIPS:
            rows = self.base_rows[g] if stem is None else VE.evaluate([cand], g, s, self.pool) + self.base_rows[g]
            c, b = VE.summarize(rows, cand), VE.summarize(rows, 'V8C')
            rec[g] = {'cand': c, 'base': b, 'paired_score': VE.paired(rows, cand, 'V8C', 'walk_score9') if stem else None}
            scores.append(c['walk_score9'])
            if c['stopped'] > b['stopped'] + self.cfg['select']['max_stop_increase'] + 1e-9:
                eligible = False
                why.append(f"{g} stops {c['stopped']:.2f} > V8-C {b['stopped']:.2f} + {self.cfg['select']['max_stop_increase']}")
            if c['stopped'] > b['stopped'] + SEVERE:
                severe = True
        rec['score'] = float(np.mean(scores))
        rec['score_base'] = float(np.mean([rec[g]['base']['walk_score9'] for g in VE.GRIPS]))
        rec['verdict'] = 'SEVERE' if severe else 'ELIGIBLE' if eligible else 'NOT_ELIGIBLE'
        rec['why'] = why
        return rec

    def _save(self):
        n = int(self.num_timesteps)
        stem = self.dir / 'checkpoints' / f'checkpoint_{n // 1000}k'
        self.model.save(str(stem) + '.zip', exclude=['train'])
        self.training_env.save(str(stem) + '_vecnormalize.pkl')
        Path(str(stem) + '_config.json').write_text(json.dumps(self.cfg_d, indent=1))
        return stem

    def _record(self, rec):
        self.state['checkpoints'].append(rec)

        def f(g, k, fmt='{:.2f}'):
            return f"{fmt.format(rec[g]['cand'][k])} ({fmt.format(rec[g]['base'][k])})"
        print(f"[V9 {self.dir.name} {rec['checkpoint']} {time.strftime('%H:%M:%S')}] {rec['verdict']} | score {rec['score']:.3f} (V8-C {rec['score_base']:.3f}) | "
              + ' | '.join(f"{g}: travel {f(g, 'travel_m', '{:.3f}')} cleanB {f(g, 'clean_B', '{:.1f}')} slide {f(g, 'slide_rate', '{:.0f}')} "
                           f"loops {f(g, 'loop_frac')} first2 {f(g, 'first_two')} stops {f(g, 'stopped')} ret {f(g, 'ret_success')}" for g in VE.GRIPS)
              + (f" | {'; '.join(rec['why'])}" if rec['why'] else ''), flush=True)
        if rec['verdict'] == 'SEVERE':
            self.stop, self.stop_kind = 'severe: ' + '; '.join(rec['why']), 'severe'
            return
        if rec['verdict'] == 'ELIGIBLE':
            best = self.state['best']
            if best is None or rec['score'] > best['score']:
                self.state['best'] = {'checkpoint': rec['checkpoint'], 'score': rec['score'], 'steps': rec['steps']}
                (self.dir / 'best.json').write_text(json.dumps(self.state['best'], indent=1) + '\n')

    def _write(self):
        self.state.update({'stopped': self.stop, 'stop_kind': self.stop_kind, 'steps': int(self.num_timesteps), 'updated': time.time()})
        (self.dir / 'v9_state.json').write_text(json.dumps(self.state, indent=1, default=float) + '\n')
        with open(self.dir / 'monitor.csv', 'w', newline='') as fh:
            w = csv.writer(fh)
            sub = ['walk_score9', 'stopped', 'travel_m', 'clean_A', 'clean_B', 'slide_rate', 'drag_share', 'loop_frac', 'rev_per_swing', 'first_two',
                   'head_max_deg', 'ret_success']
            w.writerow(['checkpoint', 'steps', 'verdict', 'score', 'score_base'] + [f'{g}_{who}_{k}' for g in VE.GRIPS for who in ('cand', 'base') for k in sub])
            for r in self.state['checkpoints']:
                w.writerow([r['checkpoint'], r['steps'], r['verdict'], r['score'], r['score_base']] + [r[g][who][k] for g in VE.GRIPS for who in ('cand', 'base') for k in sub])

    def _on_step(self):
        if self.health is not None and self.health.reason and not self.stop:
            self.stop, self.stop_kind = self.health.reason, 'ppo'
        for info in self.locals.get('infos', []):
            v = info.get('v9')
            if v:
                self.ep_w.writerow([int(self.num_timesteps)] + [(round(v[k], 4) if isinstance(v[k], float) else v[k]) for k in self.cols])
                for k in ('stopped', 'travel_m', 'credit', 'r_total', 'r9_progress', 'r9_grip', 'r9_straight', 'r9_steps', 'r9_startup', 'hw_factor_mean', 'ret_success'):
                    x = v.get(k, float('nan'))
                    if np.isfinite(x):
                        self.logger.record_mean(f'v9_ep/{k}', float(x))
        if not self.stop and self.num_timesteps >= self.next_ck:
            self.next_ck += self.every
            self.ep_f.flush()
            self._record(self.evaluate_checkpoint(self._save()))
            self._write()
        if not self.stop and self.num_timesteps >= self.max_steps:
            last = max([c['steps'] for c in self.state['checkpoints']] or [0])
            if self.every < 10 ** 12 and int(self.num_timesteps) - last > 4096:          # the end of the budget is always evaluated
                self.ep_f.flush()
                self._record(self.evaluate_checkpoint(self._save()))
            self.stop, self.stop_kind = f'budget {self.max_steps // 1000}k reached', 'budget'
        if self.stop:
            print(f'[V9 {self.dir.name}] STOPPING ({self.stop_kind}): {self.stop}', flush=True)
            self._write()
            return False
        return True

    def _on_training_end(self):
        self._write()
        if self.ep_f:
            self.ep_f.close()
        if self.pool is not None:
            self.pool.close()
            self.pool.join()
            self.pool = None


class Warmup(BaseCallback):
    """critic warm-up: actor (policy net, action net, log_std) frozen for the first `steps` steps of the branch; not repeated on resume."""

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


def latest_checkpoint(run_dir):
    cks = sorted((run_dir / 'checkpoints').glob('checkpoint_*k.zip'), key=lambda p: int(re.findall(r'(\d+)k', p.name)[-1]))
    return Path(str(cks[-1])[:-4]) if cks else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--branch', required=True, choices=C9.BRANCHES)
    ap.add_argument('--run-dir', required=True)
    ap.add_argument('--max-steps', type=int, required=True)
    ap.add_argument('--config', default=None, help='frozen config (default: <run-dir>/../config_used.json, else config9.json)')
    ap.add_argument('--no-monitor', action='store_true', help='benchmark only: no checkpoint evaluation, no DONE.json')
    a = ap.parse_args()
    run_dir = Path(a.run_dir).resolve()
    if C9.PKG.resolve() / 'repo' in run_dir.parents:
        raise SystemExit('run dir inside repo/ (protected)')
    if not 20_000 <= a.max_steps <= 12_000_000:
        raise SystemExit('V9 budget limited to 20k .. 12M steps per branch')
    if (run_dir / 'DONE.json').exists():
        print(f'[V9 {run_dir.name}] DONE.json present - branch complete, skipped', flush=True)
        return
    cfg_path = Path(a.config) if a.config else (run_dir.parent / 'config_used.json')
    cfg = C9.load_config(cfg_path if cfg_path.exists() else None)
    T = cfg['train']
    resume = latest_checkpoint(run_dir) if run_dir.exists() else None
    import importlib.util
    from stable_baselines3.common.vec_env import SubprocVecEnv
    run_dir.mkdir(parents=True, exist_ok=True)
    stamp = time.strftime('%Y%m%d_%H%M%S')
    model, venv, cfg_d, info = build(a.branch, cfg, run_dir, T['n_envs'], SubprocVecEnv, T['seed'], resume_stem=resume)
    state = None
    if resume:
        n_ck = int(model.num_timesteps)
        state = json.loads((run_dir / 'v9_state.json').read_text()) if (run_dir / 'v9_state.json').exists() else None
        if state:
            state['checkpoints'] = [c for c in state['checkpoints'] if c['steps'] <= n_ck]
            if state.get('best') and state['best']['steps'] > n_ck:
                state['best'] = None
            state.setdefault('resumes', []).append({'from': resume.name, 'steps': n_ck, 'at': stamp})
    (run_dir / 'config_v2.json').write_text(json.dumps(cfg_d, indent=1))
    (run_dir / f'run_info_{stamp}.json').write_text(json.dumps({**info, 'argv': sys.argv, 'pid': os.getpid(), 'started': stamp, 'config': str(cfg_path)},
                                                               indent=1, default=str) + '\n')
    spec = importlib.util.spec_from_file_location('v4_train', C9.PKG / 'repo' / 'scripts' / 'v4_train.py')
    v4 = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(v4)
    every = 10 ** 12 if a.no_monitor else T['monitor_every']
    sched = Schedule(run_dir, cfg, cfg_d, a.max_steps, T['workers'], every, T['monitor_seeds'], state=state)
    if a.no_monitor:
        sched._write = lambda: None
    sched.health = v4.PPOHealth(model, run_dir, kl_max=T['ppo']['kl_stop'])
    n0 = int(model.num_timesteps)
    print(f"[V9 {run_dir.name}] {time.strftime('%Y-%m-%d %H:%M:%S')} branch {a.branch} ({info['label']}) | "
          f"{'RESUME from ' + resume.name if resume else 'fresh from V8-C 8.5M'} | steps {n0:,} -> {a.max_steps:,} | diff vs A: {info['branch_diff_vs_A']}", flush=True)
    t0 = time.time()
    try:
        model.learn(total_timesteps=max(1, a.max_steps - n0), callback=[Warmup(T['ppo']['critic_warmup']), sched], reset_num_timesteps=False)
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
        print(f'[V9 {run_dir.name}] {int(model.num_timesteps):,} steps, {hours:.2f} h this session, {rate:.0f} steps/s', flush=True)
        finished = sched.stop_kind in ('budget', 'severe', 'ppo') or int(model.num_timesteps) >= a.max_steps
        if a.no_monitor:
            (run_dir / 'BENCH.json').write_text(json.dumps({'steps': int(model.num_timesteps) - n0, 'seconds': time.time() - t0, 'steps_per_s': rate}) + '\n')
        elif finished:
            done = {'branch': a.branch, 'stopped': sched.stop, 'stop_kind': sched.stop_kind, 'steps': int(model.num_timesteps), 'hours_last_session': hours,
                    'steps_per_s_last_session': rate, 'best': sched.state['best'], 'finished': time.strftime('%Y-%m-%dT%H:%M:%S')}
            (run_dir / 'DONE.json').write_text(json.dumps(done, indent=1, default=float) + '\n')
            print(f'[V9 {run_dir.name}] DONE {json.dumps(done, default=float)}', flush=True)


if __name__ == '__main__':
    main()
