#!/usr/bin/env python3
"""turn_90_v3 training (SIMULATION ONLY, Mac): PPO from V17 T_signed checkpoint_2500k at the profile selected by frozen3.py on DEV seeds.

Environment: env3.Turn3Env (V17 walking stack, 1.76 kg with both covers, 50 Hz Pi profile, Pi-available observations and delays, the physical plan
watchdog, K3 closed-loop finish) with ONE signed policy acting throughout: walk -> turn -> finish -> brake -> stand (stop 'turn_handoff': the same
fixed 0.8 s handoff to k_post 0.15 as the Pi). Training turns: +-90 deg only, left / right alternating, command at a uniform walking time
2.5-10 s (any gait phase), hold 3-6 s; 10 % plain walks.
Reward = V17 turn reward + V15 stop reward with the observed failures emphasised (fixed before training, config in the run's config.json):
  heading after braking  w_head_hold 0.1 -> 0.4, free 2 -> 1 deg, full 10 -> 5 deg
  sole creep in the hold V15 stop terms as the V17 S_hybrid arms: w_slip 0.4 -> 0.8 (free 3 -> 1 mm/s, full 30 -> 15), w_speed 0.3 -> 1.0 (full 0.05 -> 0.015)
  success bonus          paid only for a STRICT success (heading within +-5 deg for the whole hold AND the strict quiet hold); an incomplete
                         turn, a heading miss or a failed hold earns none
PPO: V17's settings (lr 3e-5, clip 0.1, target KL 0.01, 10 epochs, 4096-step rollouts, batch 512, gamma 0.99, lambda 0.95), reward normalisation
from the parent's statistics; critic warm-up 102,400 steps (policy frozen) because the reward changed.
Budget: --hours of ACTIVE training counted from the first optimizer update (resumes add to the elapsed time in state.json). Checkpoints (zip +
vecnormalize) at least every --ckpt-min minutes and at the end; the supervisor evaluates each on the DEV seeds.
"""
import argparse
import json
import os
import pickle
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common3 as C3  # noqa: E402

TRAIN_OVERRIDES = {'reward': {'w_head_hold': 0.4, 'head_free_deg': 1.0, 'head_full_deg': 5.0},
                   'train': {'p_90': 1.0, 'p_noturn': 0.10, 'angle_deg': [90.0, 90.0]}}
STOP_REWARD = {'w_slip': 0.8, 'slip_free_mmps': 1.0, 'slip_full_mmps': 15.0, 'w_speed': 1.0, 'speed_full': 0.015}
PPO = {'lr': 3e-05, 'clip': 0.1, 'kl': 0.01, 'epochs': 10, 'rollout': 4096, 'batch': 512, 'gamma': 0.99, 'lambda': 0.95}
WARMUP = 102400


def cfg_d(scale):
    cfg = C3.C17.load_config(C3.CFG17)
    d = C3.C17.cfg_d_turn(cfg)
    d['robust']['v10']['s15']['reward'].update(STOP_REWARD)
    return d


def make_env_fn(scale, rank, seed):
    def _init():
        import copy
        import torch as th
        th.set_num_threads(1)
        sys.path.insert(0, str(Path(__file__).resolve().parent))
        import common3 as C3_  # noqa: F401
        from env3 import Turn3Env
        from stable_baselines3.common.monitor import Monitor

        class TrainEnv(Turn3Env):
            def _judge17(self, stop):
                res = super()._judge17(stop)
                return dict(res, success=bool(res['success'] and res['strict_hold_success']))    # bonus only for a strict success
        e = TrainEnv(cfg_d(scale), C3_.K3['fin'], C3_.K1_STOP, rate_scale=scale, plan_watchdog=True, train_overrides=copy.deepcopy(TRAIN_OVERRIDES))
        e.rank = rank
        C3_.C17.push_state(e)
        env = Monitor(e)
        env.reset(seed=seed + rank)
        return env
    return _init


def latest_ckpt(run):
    ck = sorted((run / 'checkpoints').glob('ckpt_*.zip'), key=lambda p: p.stat().st_mtime)
    ck = [c for c in ck if Path(str(c)[:-4] + '_vecnormalize.pkl').exists()]
    return ck[-1] if ck else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--run', required=True)
    ap.add_argument('--n-envs', type=int, default=8)
    ap.add_argument('--hours', type=float, default=3.0)
    ap.add_argument('--ckpt-min', type=float, default=25.0)
    a = ap.parse_args()
    run = C3.RUNS / a.run
    cfgf = json.loads((run / 'config.json').read_text())
    scale = float(cfgf['profile_scale'])
    (run / 'checkpoints').mkdir(parents=True, exist_ok=True)
    sf = run / 'state.json'
    state = json.loads(sf.read_text()) if sf.exists() else {'active_s': 0.0, 'checkpoints': [], 'first_update_wall': None, 'resumes': []}
    if state['active_s'] >= a.hours * 3600 - 1:
        print('[V3] budget already used - nothing to do', flush=True)
        return
    from stable_baselines3 import PPO as SB_PPO
    from stable_baselines3.common.callbacks import BaseCallback
    from stable_baselines3.common.vec_env import SubprocVecEnv, VecNormalize
    seed = 3300 + len(state['resumes']) * 100
    venv = VecNormalize(SubprocVecEnv([make_env_fn(scale, i, seed) for i in range(a.n_envs)]), norm_obs=False, norm_reward=True, gamma=PPO['gamma'])
    kw = {'learning_rate': PPO['lr'], 'clip_range': PPO['clip'], 'target_kl': PPO['kl'], 'n_epochs': PPO['epochs'], 'n_steps': PPO['rollout'] // a.n_envs,
          'batch_size': PPO['batch'], 'gamma': PPO['gamma'], 'gae_lambda': PPO['lambda'], 'ent_coef': 0.0, 'vf_coef': 0.5, 'max_grad_norm': 1.0}
    resume = latest_ckpt(run)
    src = str(resume) if resume else C3.T_ZIP
    model = SB_PPO.load(src, env=venv, device='cpu', custom_objects=kw)
    with open(src[:-4] + '_vecnormalize.pkl', 'rb') as f:
        venv.ret_rms = pickle.load(f).ret_rms
    venv.clip_reward = 10.0
    if not resume:
        model.num_timesteps = 0
    model.set_random_seed(seed)
    C3.C17.push_state(venv)
    state['resumes'].append({'from': src, 'steps': int(model.num_timesteps), 'at': time.strftime('%Y-%m-%d %H:%M:%S'), 'pid': os.getpid()})
    sf.write_text(json.dumps(state, indent=1) + '\n')
    budget_s = a.hours * 3600

    class Cb(BaseCallback):
        def __init__(self):
            super().__init__()
            self.t_upd = None            # wall time this process's training started counting (first optimizer update)
            self.base = float(state['active_s'])
            self.last_ck = time.time()
            self.frozen = []

        def active(self):
            return self.base + (time.time() - self.t_upd if self.t_upd else 0.0)

        def _on_training_start(self):
            if int(self.model.num_timesteps) < WARMUP:
                p = self.model.policy
                self.frozen = [q for q in list(p.mlp_extractor.policy_net.parameters()) + list(p.action_net.parameters()) + [p.log_std] if q.requires_grad]
                for q in self.frozen:
                    q.requires_grad_(False)

        def _on_rollout_end(self):
            if self.t_upd is None:       # the first optimizer update of this process starts right after this rollout
                self.t_upd = time.time()
                if state['first_update_wall'] is None:
                    state['first_update_wall'] = time.strftime('%Y-%m-%d %H:%M:%S')
                    state['first_update_epoch'] = self.t_upd
                self.last_ck = time.time()
                print(f"[V3] first optimizer update at {time.strftime('%H:%M:%S')} (active so far {self.base / 60:.1f} min)", flush=True)

        def save(self, tag):
            stem = run / 'checkpoints' / f'ckpt_{int(self.model.num_timesteps) // 1000}k'
            self.model.save(str(stem) + '.zip')
            venv.save(str(stem) + '_vecnormalize.pkl')
            state['active_s'] = self.active()
            state['checkpoints'].append({'stem': stem.name, 'steps': int(self.model.num_timesteps), 'active_min': round(self.active() / 60, 1),
                                         'wall': time.strftime('%Y-%m-%d %H:%M:%S'), 'tag': tag})
            sf.write_text(json.dumps(state, indent=1) + '\n')
            print(f"[V3] checkpoint {stem.name} ({tag}) steps {int(self.model.num_timesteps):,} active {self.active() / 60:.1f} min", flush=True)
            self.last_ck = time.time()

        def _on_step(self):
            if self.frozen and int(self.model.num_timesteps) >= WARMUP:
                for q in self.frozen:
                    q.requires_grad_(True)
                self.frozen = []
                print(f'[V3] critic warm-up done at {int(self.model.num_timesteps):,} steps', flush=True)
            if self.n_calls % 2048 == 0:
                (run / 'progress.json').write_text(json.dumps({'steps': int(self.model.num_timesteps), 'active_min': round(self.active() / 60, 2),
                                                               'budget_min': budget_s / 60, 'wall': time.strftime('%Y-%m-%d %H:%M:%S'), 'pid': os.getpid()}) + '\n')
            if self.t_upd and time.time() - self.last_ck >= a.ckpt_min * 60:
                self.save('periodic')
            if self.t_upd and self.active() >= budget_s:
                self.save('final')
                (run / 'TRAINING_DONE.json').write_text(json.dumps({'steps': int(self.model.num_timesteps), 'active_min': round(self.active() / 60, 1),
                                                                    'finished': time.strftime('%Y-%m-%d %H:%M:%S')}, indent=1) + '\n')
                return False
            return True

    cb = Cb()
    print(f"[V3] {time.strftime('%Y-%m-%d %H:%M:%S')} {'RESUME ' + Path(src).name if resume else 'START from V17 T_signed 2500k'} | profile x{scale} | "
          f"n_envs {a.n_envs} | active so far {state['active_s'] / 60:.1f} / {budget_s / 60:.0f} min", flush=True)
    try:
        model.learn(total_timesteps=10 ** 9, callback=cb, reset_num_timesteps=False)
    finally:
        try:
            venv.close()
        except Exception:                                    # noqa: BLE001
            pass


if __name__ == '__main__':
    main()
