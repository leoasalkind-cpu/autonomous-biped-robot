#!/usr/bin/env python3
"""BlueBot Walk V21 training (SIMULATION ONLY): human-like gait from V13 CL clearance checkpoint_3500k (the Pi walker v13_cl_clr_3500k).

HANDOFF: actor + critic + log-std from the parent zip; the parent's fixed in-env observation scaling (VecNormalize norm_obs False); fresh
Adam; fresh reward normaliser; critic warm-up (actor frozen) for the first 150k steps.
CURRICULUM (env_v21): level L starts at 0 (= the V13 reference). Every 100k steps over the recent episodes at the current level:
  completed share >= 0.65 AND median toe apex >= 0.8 x the level's target -> L += 0.05; completed share < 0.3 -> L -= 0.05 (never below 0).
CHECKPOINTS every 250k steps (zip + reward normaliser + level). best/ = the checkpoint with the highest level whose recent completed share
>= 0.65 (ties -> higher apex); final/ = the last. At the deadline: evaluation (parent vs best vs final at the best level and at L=0) and
side-view videos.
    PYTHONDONTWRITEBYTECODE=1 nohup caffeinate -i .venv/bin/python experiments/walk_v21/v21/train21.py --run v21_20261206 --hours 9
"""
import argparse
import json
import os
import shutil
import sys
import time
from collections import deque
from pathlib import Path

HERE = Path(__file__).resolve().parent
EXP = HERE.parent
PKG = EXP.parents[1]
V13 = PKG / 'experiments' / 'walk_v13' / 'v13'
for p in (str(HERE), str(V13)):
    if p not in sys.path:
        sys.path.insert(0, p)
import numpy as np  # noqa: E402

import common13 as C13  # noqa: E402

PARENT = C13.RUNS / 'v13_20261203' / 'CL_clearance' / 'checkpoints' / 'checkpoint_3500k'
PARENT_SHA = None
PPO_CFG = {'lr': 5e-5, 'clip': 0.15, 'kl': 0.02, 'epochs': 10, 'rollout': 4608, 'batch': 512, 'gamma': 0.99, 'lambda': 0.95}
CUR = {'every': 100_000, 'up_complete': 0.65, 'up_apex_frac': 0.8, 'down_complete': 0.3, 'step': 0.05, 'min_eps': 40}
WARMUP = 150_000
CKPT_EVERY = 250_000


def cfg_d():
    root = C13.RUNS / 'v13_20261203'
    cfg = C13.load_config(root / 'config_used.json')
    cal = json.loads((root / 'calibration.json').read_text())
    return C13.cfg_d_for(cfg, 'CL', 'clearance', cal)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--run', required=True)
    ap.add_argument('--hours', type=float, default=9.0)
    ap.add_argument('--n-envs', type=int, default=9)
    ap.add_argument('--eval-reserve-min', type=float, default=25.0)
    ap.add_argument('--eval-seeds', type=int, default=6)
    ap.add_argument('--eval-videos', type=int, default=2)
    ap.add_argument('--ckpt-every', type=int, default=250_000)
    ap.add_argument('--ankle-dir', default=None, help='apply the measured ankle intervals (two ankle_clearance_*.json files) to the final ankle targets')
    a = ap.parse_args()
    import torch as th
    from stable_baselines3 import PPO
    from stable_baselines3.common.callbacks import BaseCallback
    from stable_baselines3.common.vec_env import SubprocVecEnv, VecNormalize
    from env_v21 import make_env, level_params, TARGET, RELAX, HUMAN
    th.set_num_threads(1)
    run = EXP / 'runs' / a.run
    (run / 'checkpoints').mkdir(parents=True, exist_ok=True)
    t_start = time.time()
    deadline = t_start + 3600 * a.hours
    train_end = deadline - 60 * a.eval_reserve_min
    status = run / 'status.json'
    st = {'run': a.run, 'pid': os.getpid(), 'started': time.strftime('%Y-%m-%d %H:%M:%S'), 'deadline': time.strftime('%Y-%m-%d %H:%M:%S', time.localtime(deadline)),
          'train_end': time.strftime('%Y-%m-%d %H:%M:%S', time.localtime(train_end)), 'parent': str(PARENT) + '.zip', 'parent_sha256': C13.sha(str(PARENT) + '.zip'),
          'target': TARGET, 'relaxed': RELAX, 'human': HUMAN, 'ppo': PPO_CFG, 'curriculum': CUR, 'level': 0.0, 'history': [], 'checkpoints': [], 'best': None,
          'phase': 'training', 'simulation_only': True, 'eval_seeds': a.eval_seeds, 'eval_videos': a.eval_videos}

    def save():
        st['updated'] = time.strftime('%Y-%m-%d %H:%M:%S')
        status.write_text(json.dumps(st, indent=1, default=float))
    save()
    d = cfg_d()
    venv = VecNormalize(SubprocVecEnv([make_env(d, i, 21000) for i in range(a.n_envs)], start_method='spawn'), norm_obs=False, norm_reward=True,
                        gamma=PPO_CFG['gamma'])
    venv.clip_reward = 10.0
    P = PPO_CFG
    custom = {'learning_rate': P['lr'], 'clip_range': P['clip'], 'target_kl': P['kl'], 'n_epochs': P['epochs'], 'n_steps': P['rollout'] // a.n_envs,
              'batch_size': P['batch'], 'gamma': P['gamma'], 'gae_lambda': P['lambda'], 'ent_coef': 0.0, 'vf_coef': 0.5, 'max_grad_norm': 1.0}
    model = PPO.load(str(PARENT) + '.zip', env=venv, device='cpu', custom_objects=custom)
    pol = model.policy
    pol.optimizer = pol.optimizer_class(pol.parameters(), lr=P['lr'], **pol.optimizer_kwargs)
    model.num_timesteps = 0
    model._num_timesteps_at_start = 0
    model.set_random_seed(21)
    venv.env_method('set_level', 0.0)
    if a.ankle_dir:
        import ankle21
        lf, rf = ankle21.latest_files(a.ankle_dir)
        if lf is None:
            raise SystemExit(f'no measured ankle files in {a.ankle_dir}')
        iv = ankle21.load_intervals(lf, rf)
        venv.env_method('set_ankle_intervals', iv)
        st['ankle_intervals'] = {'left_file': str(lf), 'right_file': str(rf), 'rad': {str(k): v for k, v in iv.items()}}

    class CB(BaseCallback):
        def __init__(self):
            super().__init__()
            self.eps = deque(maxlen=400)
            self.next_cur, self.next_ck = CUR['every'], a.ckpt_every
            self.level = 0.0
            self.frozen = []
            self.t0 = time.time()

        def _on_training_start(self):
            p = self.model.policy
            self.frozen = [q for q in list(p.mlp_extractor.policy_net.parameters()) + list(p.action_net.parameters()) + [p.log_std] if q.requires_grad]
            for q in self.frozen:
                q.requires_grad_(False)

        def _recent(self):
            X = [e for e in self.eps if abs(e['L'] - self.level) < 1e-6]
            if len(X) < CUR['min_eps']:
                return None
            comp = float(np.mean([e['completed'] for e in X]))
            apex = float(np.median([e['apex_med_mm'] for e in X]))
            tgt = 1000 * (HUMAN['h_base_m'] + HUMAN['h_gain_m'] * self.level)
            return {'n': len(X), 'completed': comp, 'apex_med_mm': apex, 'apex_target_mm': tgt,
                    'step_len_med_mm': float(np.median([e['step_len_med_mm'] for e in X])), 'pitch_max_med_deg': float(np.median([e['pitch_abs_max_deg'] for e in X])),
                    'stops': {s: sum(1 for e in X if e['stop'] == s) for s in {e['stop'] for e in X if e['stop']}}}

        def _on_step(self):
            n = int(self.num_timesteps)
            if self.frozen and n >= WARMUP:
                for q in self.frozen:
                    q.requires_grad_(True)
                self.frozen = []
            for inf in self.locals.get('infos', []):
                if 'v21' in inf:
                    self.eps.append(inf['v21'])
            if n >= self.next_cur:
                self.next_cur += CUR['every']
                R = self._recent()
                old = self.level
                if R is not None and n >= WARMUP:
                    if R['completed'] >= CUR['up_complete'] and R['apex_med_mm'] >= CUR['up_apex_frac'] * R['apex_target_mm'] and self.level < 1.0:
                        self.level = round(min(1.0, self.level + CUR['step']), 4)
                    elif R['completed'] < CUR['down_complete'] and self.level > 0.0:
                        self.level = round(max(0.0, self.level - CUR['step']), 4)
                if self.level != old:
                    self.training_env.env_method('set_level', self.level)
                st['level'] = self.level
                st['history'].append({'steps': n, 'elapsed_h': round((time.time() - t_start) / 3600, 2), 'level': self.level, 'level_before': old, 'recent': R,
                                      'rate_sps': round(n / max(time.time() - self.t0, 1), 1), 'at': time.strftime('%H:%M:%S')})
                st['history'] = st['history'][-400:]
                save()
            if n >= self.next_ck:
                self.next_ck += a.ckpt_every
                stem = run / 'checkpoints' / f'v21_{n // 1000}k'
                self.model.save(str(stem) + '.zip')
                venv.save(str(stem) + '_vecnormalize.pkl')
                R = self._recent()
                rec = {'steps': n, 'stem': str(stem), 'level': self.level, 'recent': R, 'at': time.strftime('%H:%M:%S')}
                st['checkpoints'].append(rec)
                if R and R['completed'] >= CUR['up_complete']:
                    b = st['best']
                    if b is None or (rec['level'], R['apex_med_mm']) > (b['level'], (b['recent'] or {}).get('apex_med_mm', 0)):
                        st['best'] = rec
                        (run / 'best').mkdir(exist_ok=True)
                        for f in (run / 'best').glob('*'):
                            f.unlink()
                        shutil.copy2(str(stem) + '.zip', run / 'best' / (stem.name + '.zip'))
                        shutil.copy2(str(stem) + '_vecnormalize.pkl', run / 'best' / (stem.name + '_vecnormalize.pkl'))
                save()
            return time.time() < train_end

    try:
        model.learn(total_timesteps=10 ** 10, callback=CB(), reset_num_timesteps=False)
    finally:
        stem = run / 'final' / f'v21_final_{int(model.num_timesteps) // 1000}k'
        stem.parent.mkdir(exist_ok=True)
        model.save(str(stem) + '.zip')
        venv.save(str(stem) + '_vecnormalize.pkl')
        st['final'] = {'steps': int(model.num_timesteps), 'stem': str(stem), 'level': st['level']}
        st['phase'] = 'evaluating'
        save()
        try:
            venv.close()
        except Exception:                                      # noqa: BLE001
            pass
    import eval21
    st['eval'] = eval21.run_all(run, st)
    st['phase'] = 'done'
    save()


if __name__ == '__main__':
    main()
