#!/usr/bin/env python3
"""2026-12-09 SURFACE trainer (SIMULATION ONLY), branches surfenv.BRANCHES; derived from campaign_20261209/train_c3.py.
Original: 2026-12-09 campaign trainer (SIMULATION ONLY), both branches (c3.BRANCHES): child of the branch parent checkpoint (+ its normaliser
file), env_c3 (1.839 kg with jittered converter, stress randomization, direction-neutral shaping; see c3.py). Derived from train132.py.
Handoff exactly as V13 did for its children: V13 PPO settings (lr 3e-5, clip 0.1, target KL 0.01, 10 epochs, rollout 4096, batch 512),
VecNormalize norm_obs False (the parent's fixed in-env observation scaling), fresh Adam, fresh reward normaliser, critic warm-up 102,400
steps with the actor frozen, C13.push_state. Checkpoints (weights + Adam + normaliser file) every --ckpt-every steps; resumable from the
newest checkpoint; stops at --steps or the wall-clock deadline written at the first start."""
import argparse
import json
import os
import pickle
import sys
import time
from collections import deque
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import surf  # noqa: E402,F401  (paths)
import surfenv as C  # noqa: E402

PPO_CFG = {'lr': 3e-5, 'clip': 0.1, 'kl': 0.01, 'epochs': 10, 'rollout': 4096, 'batch': 512, 'gamma': 0.99, 'lambda': 0.95}
WARMUP = 102_400


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--branch', required=True, choices=list(C.BRANCHES))
    ap.add_argument('--run', required=True)
    ap.add_argument('--steps', type=int, default=6_000_000)
    ap.add_argument('--hours', type=float, default=3.0)
    ap.add_argument('--n-envs', type=int, default=9)
    ap.add_argument('--ckpt-every', type=int, default=500_000)
    a = ap.parse_args()
    import torch as th
    from stable_baselines3 import PPO
    from stable_baselines3.common.callbacks import BaseCallback
    from stable_baselines3.common.vec_env import SubprocVecEnv, VecNormalize
    from surfenv import make_env, cfg_for
    B = C.BRANCHES[a.branch]
    if B['family'] == 'v13':
        import common132  # noqa: F401  (adds the walk_v13 stack paths, as train132 did)
        import common13 as C13
    else:
        import common16 as C13
    PARENT = B['parent']
    th.set_num_threads(1)
    run = Path(a.run)
    ck = run / 'checkpoints'
    ck.mkdir(parents=True, exist_ok=True)
    sf = run / 'train_state.json'
    st = json.loads(sf.read_text()) if sf.exists() else None
    if st is None:
        st = {'branch': a.branch, 'family': B['family'], 'parent': str(PARENT), 'parent_sha256': C.sha(str(PARENT) + '.zip'),
              'parent_vecnormalize_sha256': C.sha(str(PARENT) + '_vecnormalize.pkl'), 'shape': B['shape'], 'stress_p': C.STRESS_P,
              'conv_jitter_m': C.CONV_JITTER_M, 'training_mass': '1.839 kg (1.76 V7 placement x0.98-1.02 + 79 g converter, position ESTIMATED, jittered)', 'train_mix': C.ranges()['train_mix'][a.branch],
              'ppo': PPO_CFG, 'started': time.strftime('%Y-%m-%d %H:%M:%S'),
              'deadline_unix': time.time() + 3600 * a.hours, 'budget_steps': a.steps, 'checkpoints': [], 'history': [], 'resumes': []}

    def save():
        st['updated'] = time.strftime('%Y-%m-%d %H:%M:%S')
        st['pid'] = os.getpid()
        sf.write_text(C.dumps(st))
    cd, _cfg = cfg_for(a.branch)
    P = PPO_CFG
    stems = sorted(ck.glob('c3_*k.zip'), key=lambda p: int(p.stem.split('_')[1][:-1]))
    resume = stems[-1] if stems else None
    seed = B['seed'] + (int(resume.stem.split('_')[1][:-1]) if resume else 0)
    venv = VecNormalize(SubprocVecEnv([make_env(a.branch, cd, i, seed) for i in range(a.n_envs)], start_method='spawn'), norm_obs=False, norm_reward=True, gamma=P['gamma'])
    venv.clip_reward = 10.0
    custom = {'learning_rate': P['lr'], 'clip_range': P['clip'], 'target_kl': P['kl'], 'n_epochs': P['epochs'], 'n_steps': max(1, P['rollout'] // a.n_envs),
              'batch_size': P['batch'], 'gamma': P['gamma'], 'gae_lambda': P['lambda'], 'ent_coef': 0.0, 'vf_coef': 0.5, 'max_grad_norm': 1.0}
    if resume:
        model = PPO.load(str(resume), env=venv, device='cpu', custom_objects=custom)
        with open(str(resume)[:-4] + '_vecnormalize.pkl', 'rb') as f:
            venv.ret_rms = pickle.load(f).ret_rms
        st['resumes'].append({'from': resume.name, 'at': time.strftime('%Y-%m-%d %H:%M:%S')})
    else:
        model = PPO.load(str(PARENT) + '.zip', env=venv, device='cpu', custom_objects=custom)
        pol = model.policy
        pol.optimizer = pol.optimizer_class(pol.parameters(), lr=P['lr'], **pol.optimizer_kwargs)
        model.num_timesteps = 0
        model._num_timesteps_at_start = 0
    model.set_random_seed(seed)
    C13.push_state(venv)
    save()

    class CB(BaseCallback):
        def __init__(self):
            super().__init__()
            self.eps = deque(maxlen=300)
            self.next_ck = (int(model.num_timesteps) // a.ckpt_every + 1) * a.ckpt_every
            self.next_log = int(model.num_timesteps) + 100_000
            self.frozen = []
            self.t0, self.n0 = time.time(), int(model.num_timesteps)

        def _on_training_start(self):
            if int(self.num_timesteps) < WARMUP:
                p = self.model.policy
                self.frozen = [q for q in list(p.mlp_extractor.policy_net.parameters()) + list(p.action_net.parameters()) + [p.log_std] if q.requires_grad]
                for q in self.frozen:
                    q.requires_grad_(False)

        def _on_step(self):
            n = int(self.num_timesteps)
            if self.frozen and n >= WARMUP:
                for q in self.frozen:
                    q.requires_grad_(True)
                self.frozen = []
            for info, done in zip(self.locals['infos'], self.locals['dones']):
                if done and 'c3' in info:
                    v9 = info.get('v9') or {}
                    c = info['c3']
                    self.eps.append({'stop': v9.get('stop'), 'completed': not v9.get('stop'), 'stress': c['stress'], 'dist_m': c['dist_m'],
                                     'lat_m': c['lat_m'], 'head_deg': c['head_deg'], 'above_s': c['above_adj'], 'rule_fault': c['rule_fault'],
                                     'cost': c['cost'], 'stall': c.get('stall'), 'R': (info.get('episode') or {}).get('r')})
            if n >= self.next_log and self.eps:
                self.next_log += 100_000
                E = list(self.eps)
                fl = lambda k: float(np.mean([e[k] for e in E if e.get(k) is not None])) if any(e.get(k) is not None for e in E) else None  # noqa: E731
                stops = {}
                for e in E:
                    if e['stop']:
                        stops[e['stop']] = stops.get(e['stop'], 0) + 1
                rec = {'steps': n, 'at': time.strftime('%H:%M:%S'), 'sps': (n - self.n0) / max(time.time() - self.t0, 1e-6), 'episodes': len(E),
                       'completed': float(np.mean([e['completed'] for e in E])), 'stops': stops,
                       'stall_rate': float(np.mean([e.get('stall', False) for e in E])), 'completed_parquet': float(np.mean([e['completed'] for e in E if e['stress'] == 'parquet'] or [float('nan')])),
                       'completed_other_surfaces': float(np.mean([e['completed'] for e in E if e['stress'] != 'parquet'] or [float('nan')])),
                       'pi_rule_fault_rate': float(np.mean([e['rule_fault'] for e in E])),
                       'above_adj': {k: float(np.mean([e['above_s'][k] for e in E])) for k in E[0]['above_s']},
                       'dist_m_mean': fl('dist_m'), 'lat_signed_mean': fl('lat_m'), 'lat_abs_mean': float(np.mean([abs(e['lat_m']) for e in E])),
                       'head_abs_mean': float(np.mean([abs(e['head_deg'] or 0) for e in E])),
                       'cost_mean': {k: float(np.mean([e['cost'][k] for e in E])) for k in E[0]['cost']}, 'R_mean': fl('R'), 'warmup': bool(self.frozen)}
                st['history'].append(rec)
                save()
                print(json.dumps(rec, default=float), flush=True)
            if n >= self.next_ck:
                self.next_ck += a.ckpt_every
                stem = ck / f'c3_{n // 1000}k'
                self.model.save(str(stem) + '.zip')
                venv.save(str(stem) + '_vecnormalize.pkl')
                st['checkpoints'].append({'steps': n, 'stem': str(stem), 'at': time.strftime('%H:%M:%S'), 'recent': st['history'][-1] if st['history'] else None})
                save()
            return time.time() < st['deadline_unix'] and n < st['budget_steps']

    try:
        model.learn(total_timesteps=10 ** 10, callback=CB(), reset_num_timesteps=False)
    finally:
        fin = run / 'final'
        fin.mkdir(exist_ok=True)
        stem = fin / f'c3_final_{int(model.num_timesteps) // 1000}k'
        model.save(str(stem) + '.zip')
        venv.save(str(stem) + '_vecnormalize.pkl')
        st['final'] = {'steps': int(model.num_timesteps), 'stem': str(stem)}
        st['done'] = time.time() >= st['deadline_unix'] or int(model.num_timesteps) >= st['budget_steps']
        save()
        try:
            venv.close()
        except Exception:                                       # noqa: BLE001
            pass


if __name__ == '__main__':
    main()
