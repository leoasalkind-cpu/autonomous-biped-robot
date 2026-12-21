#!/usr/bin/env python3
"""V120 RUN IMITATION trainer (SIMULATION ONLY), 12-17. One model, trained alone overnight from RANDOM weights (v2's PPO setup:
asymmetric mirror-symmetric actor-critic, symmetric observation normalisation) on imit120.RunImitEnv (copy expert B of the Muybridge
photo + speed). Nothing touches the Pi.
Curriculum (every 400k steps, on the last 400k steps' episodes):
  * gyro stop 6.0 -> 3.0 rad/s (the Pi's limit) in 0.5 steps while >= 40 % of episodes run the full 10 s;
  * once at 3.0: speed target x 1.08 (cap 0.60 m/s) while >= 40 % complete and the mean speed >= 0.95 x target.
Checkpoints every 2M steps (+ VecNormalize + state), log line every ~100k steps (logs/train_v120.log), stops at the deadline.
    train_v120.py --hours 8 [--envs 9] [--test]"""
import argparse
import collections
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--hours', type=float, default=8.0)
    ap.add_argument('--envs', type=int, default=9)
    ap.add_argument('--test', action='store_true')
    ap.add_argument('--run', default='v120')
    a = ap.parse_args()
    import torch
    import imit120 as I
    import speed  # noqa: F401  (repo paths)
    import common132  # noqa: F401
    import common13  # noqa: F401
    from stable_baselines3 import PPO
    from stable_baselines3.common.callbacks import BaseCallback
    from stable_baselines3.common.vec_env import SubprocVecEnv, DummyVecEnv, VecNormalize
    from blue_bot_rl.policy import AsymmetricActorCritic
    from blue_bot_rl.symmetry import SymmetricRunningMeanStd
    from blue_bot_rl.v2.env_v2 import mirror_maps_v2
    torch.set_num_threads(1)
    run = HERE / 'runs' / a.run
    ck = run / 'checkpoints'
    ck.mkdir(parents=True, exist_ok=True)
    logf = HERE / 'logs' / f'train_{a.run}.log'
    t_start = time.time()
    deadline = t_start + a.hours * 3600.0
    n_env = 2 if a.test else a.envs
    fns = [I.make_env(i, 1_200_000 + 7919 * i) for i in range(n_env)]
    venv = DummyVecEnv(fns) if a.test else SubprocVecEnv(fns, start_method='spawn')
    probe = I.make_env(99, 5)().env
    mirror = mirror_maps_v2(probe)
    gamma = 0.98
    venv = VecNormalize(venv, norm_obs=True, norm_reward=True, clip_obs=10.0, gamma=gamma)
    venv.obs_rms = SymmetricRunningMeanStd(mirror[0], mirror[1], shape=venv.observation_space.shape)
    n_steps = 256 if a.test else 1024
    model = PPO(AsymmetricActorCritic, venv, n_steps=n_steps, batch_size=min(2304, n_steps * n_env), n_epochs=5, learning_rate=3e-4,
                gamma=gamma, gae_lambda=0.95, clip_range=0.2, ent_coef=0.0, max_grad_norm=1.0, target_kl=0.03, device='cpu', seed=120,
                verbose=0, policy_kwargs={'actor_obs_dim': probe.actor_obs_dim, 'mirror': mirror,
                                          'net_arch': {'pi': [256, 128, 64], 'vf': [512, 256, 128]}, 'log_std_init': -1.6,
                                          'activation_fn': torch.nn.ELU})
    state = {'gyro': I.GYRO_START, 'v_tgt': float(probe.X['speed_mps']), 'events': []}
    venv.env_method('set_limits', state['gyro'], state['v_tgt'])
    meta = {'started': time.strftime('%Y-%m-%d %H:%M:%S'), 'deadline': time.strftime('%Y-%m-%d %H:%M', time.localtime(deadline)),
            'envs': n_env, 'n_steps': n_steps, 'gamma': gamma, 'expert': str(I.EXPERT), 'expert_speed': state['v_tgt'],
            'expert_period_s': probe.T, 'weights': I.W, 'lead_s': I.REF_LEAD_S, 'pid': os.getpid(), 'knee_hi_deg': I.KNEE_HI_DEG,
            'j_soft_deg': I.J_SOFT_DEG}
    (run / 'meta.json').write_text(json.dumps(meta, indent=1))

    def log(d):
        with open(logf, 'a') as f:
            f.write(json.dumps(d, default=float) + '\n')

    log({'event': 'start', **meta})

    class CB(BaseCallback):
        def __init__(self):
            super().__init__()
            self.eps = collections.deque(maxlen=4000)
            self.win = []
            self.last_log = 0
            self.last_cur = 0
            self.last_ck = 0
            self.t_last = time.time()
            self.s_last = 0

        def _on_step(self):
            for info in self.locals['infos']:
                im = info.get('imit')
                if im:
                    self.win.append(im)
            n = self.num_timesteps
            if n - self.last_log >= (20_000 if a.test else 100_000):
                W = self.win
                self.win = []
                self.eps.extend(W)
                if W:
                    mean = lambda k: float(np.mean([w[k] for w in W if w.get(k) is not None])) if any(w.get(k) is not None for w in W) else None
                    stops = collections.Counter(w['stop'] for w in W if w['stop'])
                    dt = time.time() - self.t_last
                    log({'steps': n, 'at': time.strftime('%H:%M:%S'), 'sps': (n - self.s_last) / max(dt, 1e-6), 'episodes': len(W),
                         'completed': float(np.mean([w['completed'] for w in W])), 'len_s': mean('len_s'), 'v': mean('v'),
                         'dist_m': mean('dist_m'), 'flight_match': mean('flight_match'), 'both_off_share': mean('both_off_share'),
                         'contact': mean('contact'), 'pose_rms_deg': mean('pose_rms_deg'), 'step_over_share': mean('step_over_share'),
                         'jcost': mean('jcost'), **{k: mean(k) for k in W[0] if k.startswith('r_')},
                         'stops': dict(stops), 'v_tgt': state['v_tgt'], 'gyro_stop': state['gyro'],
                         'log_std': float(self.model.policy.log_std.mean().detach())})
                self.t_last, self.s_last = time.time(), n
                self.last_log = n
            if n - self.last_cur >= (40_000 if a.test else 400_000):
                self.last_cur = n
                E = list(self.eps)[-1500:]
                if len(E) >= 30:
                    comp = float(np.mean([w['completed'] for w in E]))
                    vs = [w['v'] for w in E if w.get('v') is not None and w['completed']]
                    vm = float(np.mean(vs)) if vs else 0.0
                    ev = None
                    if state['gyro'] > I.PI_GYRO + 1e-9 and comp >= 0.40:
                        state['gyro'] = max(I.PI_GYRO, state['gyro'] - 0.5)
                        ev = f"gyro stop -> {state['gyro']:.1f} rad/s (completion {comp:.2f})"
                    elif state['gyro'] <= I.PI_GYRO + 1e-9 and comp >= 0.40 and vm >= 0.95 * state['v_tgt'] and state['v_tgt'] < 0.60:
                        state['v_tgt'] = min(0.60, state['v_tgt'] * 1.08)
                        ev = f"speed target -> {state['v_tgt']:.3f} m/s (completion {comp:.2f}, completed-walk speed {vm:.3f})"
                    if ev:
                        venv.env_method('set_limits', state['gyro'], state['v_tgt'])
                        state['events'].append({'steps': n, 'at': time.strftime('%H:%M:%S'), 'what': ev})
                        log({'event': 'curriculum', 'steps': n, 'what': ev})
                        self.eps.clear()
            if n - self.last_ck >= (100_000 if a.test else 2_000_000):
                self.last_ck = n
                save(n)
            return time.time() < deadline

    def save(n, tag=None):
        stem = ck / (tag or f'{a.run}_{n // 1000}k')
        model.save(str(stem) + '.zip')
        venv.save(str(stem) + '_vecnormalize.pkl')
        (Path(str(stem) + '_state.json')).write_text(json.dumps({'steps': n, **state}, default=float))
        log({'event': 'checkpoint', 'steps': n, 'stem': str(stem)})

    cb = CB()
    try:
        model.learn(total_timesteps=10 ** 10 if not a.test else 60_000, callback=cb, progress_bar=False)
    finally:
        save(model.num_timesteps, f'{a.run}_final_{model.num_timesteps // 1000}k')
        log({'event': 'end', 'steps': model.num_timesteps, 'hours': (time.time() - t_start) / 3600})
        (HERE / 'results' / f'{a.run}_train.done').write_text(time.strftime('%Y-%m-%d %H:%M:%S') + '\n')
        venv.close()


if __name__ == '__main__':
    main()
