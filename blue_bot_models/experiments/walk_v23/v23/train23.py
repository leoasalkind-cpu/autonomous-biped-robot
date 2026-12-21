#!/usr/bin/env python3
"""BlueBot Walk V23 training (one arm; derived from train22.py) -- V22 training (SIMULATION ONLY, resumable): parent V21 best 48750k on a fixed, Pi-feasible stepping pattern with every Pi
protection active (env_v22). Handoff: actor + critic + log-std from the parent, the parent's fixed in-env observation scaling (norm_obs False),
fresh Adam, fresh reward normaliser, critic warm-up 200k steps (actor frozen). Checkpoints (zip + reward normaliser) every --ckpt-every steps;
a rerun resumes from the newest checkpoint and trains until the same wall-clock deadline (written in train_state.json at the first start).
    PYTHONDONTWRITEBYTECODE=1 .venv/bin/python experiments/walk_v22/v22/train22.py --run <dir> --pattern R3 --hours 8"""
import argparse
import json
import os
import pickle
import sys
import time
from collections import deque
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np  # noqa: E402

import common23 as C3  # noqa: E402
C = C3.C22

PPO_CFG = {'lr': 5e-5, 'clip': 0.15, 'kl': 0.02, 'epochs': 10, 'rollout': 4608, 'batch': 512, 'gamma': 0.99, 'lambda': 0.95}
WARMUP = 200_000
# gentle curriculum (env_v22.CUR): every 100k steps, over recent episodes AT the current level c:
#   completed >= 0.6 AND median toe apex (worse foot) >= the pre-registered retention floor -> c += 0.05;  completed < 0.25 -> c -= 0.05
CURRIC = {'step': 0.05, 'up_complete': 0.6, 'down_complete': 0.25, 'min_eps': 60}   # up_complete / floor per arm (common23.ARMS)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--run', required=True)
    ap.add_argument('--arm', required=True)
    ap.add_argument('--hours', type=float, default=8.0)
    ap.add_argument('--n-envs', type=int, default=3)
    ap.add_argument('--ckpt-every', type=int, default=500_000)
    a = ap.parse_args()
    import torch as th
    from stable_baselines3 import PPO
    from stable_baselines3.common.callbacks import BaseCallback
    from stable_baselines3.common.vec_env import SubprocVecEnv, VecNormalize
    import train21
    from env_v22 import RW
    from env_v23 import make_env
    ARM = C3.ARMS[a.arm]
    CURRIC.update({'up_complete': ARM['up_complete']})
    floor_mm = ARM['floor_mm']
    th.set_num_threads(1)
    run = Path(a.run)
    ck = run / 'checkpoints'
    ck.mkdir(parents=True, exist_ok=True)
    sf = run / 'train_state.json'
    st = json.loads(sf.read_text()) if sf.exists() else None
    if st is None:
        parent, cur0 = C3.resolve(a.arm)
        if a.arm != 'A' and C.sha(parent) != C.PARENT_SHA256:
            raise SystemExit('parent checkpoint hash mismatch')
        st = {'parent': parent, 'parent_sha256': C.sha(parent), 'pattern': ARM['target'], 'pattern_name': a.arm, 'arm': ARM, 'ppo': PPO_CFG,
              'reward_v22': RW, 'started': time.strftime('%Y-%m-%d %H:%M:%S'), 'deadline_unix': time.time() + 3600 * a.hours, 'hours': a.hours,
              'checkpoints': [], 'history': [], 'resumes': [], 'cur': cur0, 'curriculum': CURRIC}
    elif st['pattern_name'] != a.arm:
        raise SystemExit(f"resume refused: run was started for arm {st['pattern_name']}")

    def save():
        st['updated'] = time.strftime('%Y-%m-%d %H:%M:%S')
        st['pid'] = os.getpid()
        sf.write_text(json.dumps(st, indent=1, default=float))
    d = train21.cfg_d()
    P = PPO_CFG
    stems = sorted(ck.glob(f'v23{a.arm}_*k.zip'), key=lambda p: int(p.stem.split('_')[1][:-1]))
    resume = stems[-1] if stems else None
    seed = C3.SEEDS['TRAIN'] + 1_000_000 * 'ABC'.index(a.arm) + (int(resume.stem.split('_')[1][:-1]) if resume else 0)
    venv = VecNormalize(SubprocVecEnv([make_env(d, i, seed, a.arm) for i in range(a.n_envs)], start_method='spawn'), norm_obs=False, norm_reward=True, gamma=P['gamma'])
    venv.clip_reward = 10.0
    custom = {'learning_rate': P['lr'], 'clip_range': P['clip'], 'target_kl': P['kl'], 'n_epochs': P['epochs'], 'n_steps': P['rollout'] // a.n_envs,
              'batch_size': P['batch'], 'gamma': P['gamma'], 'gae_lambda': P['lambda'], 'ent_coef': 0.0, 'vf_coef': 0.5, 'max_grad_norm': 1.0}
    if resume:
        model = PPO.load(str(resume), env=venv, device='cpu', custom_objects=custom)
        with open(str(resume)[:-4] + '_vecnormalize.pkl', 'rb') as f:
            venv.ret_rms = pickle.load(f).ret_rms
        st['resumes'].append({'from': resume.name, 'at': time.strftime('%Y-%m-%d %H:%M:%S')})
    else:
        model = PPO.load(str(st['parent']), env=venv, device='cpu', custom_objects=custom)
        pol = model.policy
        pol.optimizer = pol.optimizer_class(pol.parameters(), lr=P['lr'], **pol.optimizer_kwargs)
        model.num_timesteps = 0
        model._num_timesteps_at_start = 0
    model.set_random_seed(seed)
    venv.env_method('set_cur', st.get('cur', 0.0))
    save()

    class CB(BaseCallback):
        def __init__(self):
            super().__init__()
            self.eps = deque(maxlen=400)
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
            for inf in self.locals.get('infos', []):
                if 'v22' in inf:                                   # (V23 envs report under the same key)
                    self.eps.append(inf['v22'])
            if n >= self.next_log:
                self.next_log += 100_000
                E = list(self.eps)
                med = lambda xs: float(np.median(xs)) if xs else None   # noqa: E731
                rec = {'steps': n, 'at': time.strftime('%H:%M:%S'), 'sps': round((n - self.n0) / max(time.time() - self.t0, 1), 1), 'episodes': len(E),
                       'cur': st['cur']}
                X = [e for e in E if abs(e.get('c', 1.0) - st['cur']) < 1e-6]
                if len(X) >= CURRIC['min_eps']:
                    comp = float(np.mean([e['completed'] for e in X]))
                    ap = [min(v for v in e['toe_apex_mm'].values() if v is not None) for e in X if all(v is not None for v in e['toe_apex_mm'].values())]
                    apm = float(np.median(ap)) if ap else 0.0
                    old = st['cur']
                    if comp >= CURRIC['up_complete'] and apm >= floor_mm and st['cur'] < 1.0:
                        st['cur'] = round(min(1.0, st['cur'] + CURRIC['step']), 4)
                    elif comp < CURRIC['down_complete'] and st['cur'] > 0.0:
                        st['cur'] = round(max(0.0, st['cur'] - CURRIC['step']), 4)
                    rec.update({'at_level_n': len(X), 'at_level_completed': comp, 'at_level_apex_worse_foot_mm': apm, 'cur_next': st['cur']})
                    if st['cur'] != old:
                        self.training_env.env_method('set_cur', st['cur'])
                        self.eps.clear()
                if E:
                    rec.update({'completed': float(np.mean([e['completed'] for e in E])),
                                'stops': {s: sum(1 for e in E if e['stop'] == s) for s in {e['stop'] for e in E if e['stop']}},
                                'launch_stops': sum(1 for e in E if e['stop_phase'] == 'launch 0-3 s'),
                                'lat_cm_per_m_med': med([e['lat_cm_per_m'] for e in E if e['lat_cm_per_m'] is not None]),
                                'dist_m_med': med([e['dist_m'] for e in E]),
                                'toe_L': med([e['toe_apex_mm']['phys_left'] for e in E if e['toe_apex_mm']['phys_left'] is not None]),
                                'toe_R': med([e['toe_apex_mm']['phys_right'] for e in E if e['toe_apex_mm']['phys_right'] is not None]),
                                'step_L': med([e['step_mm']['phys_left'] for e in E if e['step_mm']['phys_left'] is not None]),
                                'step_R': med([e['step_mm']['phys_right'] for e in E if e['step_mm']['phys_right'] is not None]),
                                'jump_attempts': sum(1 for e in E if e['jumps_over_0p12'])})
                st['history'].append(rec)
                st['history'] = st['history'][-500:]
                save()
            if n >= self.next_ck:
                self.next_ck += a.ckpt_every
                stem = ck / f'v23{a.arm}_{n // 1000}k'
                self.model.save(str(stem) + '.zip')
                venv.save(str(stem) + '_vecnormalize.pkl')
                st['checkpoints'].append({'steps': n, 'stem': str(stem), 'at': time.strftime('%H:%M:%S'), 'cur': st['cur'], 'recent': st['history'][-1] if st['history'] else None})
                save()
            return time.time() < st['deadline_unix']

    try:
        model.learn(total_timesteps=10 ** 10, callback=CB(), reset_num_timesteps=False)
    finally:
        fin = run / 'final'
        fin.mkdir(exist_ok=True)
        stem = fin / f'v23{a.arm}_final_{int(model.num_timesteps) // 1000}k'
        model.save(str(stem) + '.zip')
        venv.save(str(stem) + '_vecnormalize.pkl')
        st['final'] = {'steps': int(model.num_timesteps), 'stem': str(stem)}
        st['done'] = time.time() >= st['deadline_unix']
        save()
        try:
            venv.close()
        except Exception:                                       # noqa: BLE001
            pass


if __name__ == '__main__':
    main()
