#!/usr/bin/env python3
"""turn_90_v4 training (SIMULATION ONLY, Mac): PPO from turn_90_v3 best ckpt_15418k, one signed policy for left and right.

Environment env4.Pres4Env (training mode): frozen PREFIX inside reset = the presentation walker (V13 CL clearance 3500k) walking 3-7 s at
0.025 m/s, Stop_and_Stand() at a random time (any gait phase) through V17 S_hybrid_res with the 0.8 s handoff, hold to the V15 end; then the
LEARNER acts. Episode mix (train_spec in the run's config.json):
  rest_turn 50 %   turn +-90 deg FROM REST (the actual post-stop stance; command 0-0.5 s after the soft restart), K3 finish, the learner's own stop
                   (0.8 s handoff), hold 2-4 s; with p 0.5 then a walk-away on the commanded new heading (3-5 s) + stop + hold
  walk_turn 20 %   V3's turn while walking (command 2.5-10 s after the start), hold 3-6 s
  walkaway 20 %    after the frozen prefix: restart from the stance, walk 2.6-5 s, the learner's stop, hold 2-4 s (first steps, braking, settling)
  plain 10 %       walk from the crouch start + the learner's stop
Left / right strictly alternate. Profile and radius = frozen4.py's DEV selection.
Reward: V3's (heading after braking, sole creep, strict-success bonus only) + env4.REW4: plan tracking (independent clock-anchored plan),
overshoot and continued rotation near the finish, one-shot reached-under-control bonus, partial-turn penalty at the brake, +-5 deg hold credit.
PPO: V3's settings; critic warm-up 102,400 steps (reward changed). Budget: --hours of ACTIVE training from the first optimizer update
(resumes add up; the supervisor extends in 60-minute blocks). Checkpoints at least every --ckpt-min minutes.
"""
import argparse
import copy
import json
import os
import pickle
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common4 as C4  # noqa: E402

TRAIN_OVERRIDES = {'reward': {'w_head_hold': 0.4, 'head_free_deg': 1.0, 'head_full_deg': 5.0},
                   'train': {'p_90': 1.0, 'p_noturn': 0.0, 'angle_deg': [90.0, 90.0]}}
STOP_REWARD = {'w_slip': 0.8, 'slip_free_mmps': 1.0, 'slip_full_mmps': 15.0, 'w_speed': 1.0, 'speed_full': 0.015}
TRAIN_SPEC = {'p': {'rest_turn': 0.5, 'walk_turn': 0.2, 'walkaway': 0.2, 'plain': 0.1}, 'p_away_after_turn': 0.5}
PPO = {'lr': 3e-05, 'clip': 0.1, 'kl': 0.01, 'epochs': 10, 'rollout': 4096, 'batch': 512, 'gamma': 0.99, 'lambda': 0.95}
WARMUP = 102400


def cfg_d(stop_reward=None):
    cfg = C4.C17.load_config(C4.CFG17)
    d = C4.C17.cfg_d_turn(cfg)
    d['robust']['v10']['s15']['reward'].update(stop_reward or STOP_REWARD)
    return d


def make_env_fn(conf, rank, seed):
    def _init():
        import torch as th
        th.set_num_threads(1)
        sys.path.insert(0, str(Path(__file__).resolve().parent))
        import common4 as C4_
        from env4 import Pres4Env
        from stable_baselines3.common.monitor import Monitor

        class TrainEnv(Pres4Env):
            def _judge17(self, stop):
                res = super()._judge17(stop)
                return dict(res, success=bool(res['success'] and res['strict_hold_success']))
        e = TrainEnv(cfg_d(conf.get('stop_reward')), C4_.K3['fin'], C4_.K1_STOP, profile=conf['profile'], v_turn=conf['v_turn'], plan_watchdog=True,
                     train_overrides=copy.deepcopy(conf['train_overrides']), rew4=dict(conf['rew4']), train_spec=copy.deepcopy(conf['train_spec']))
        e.rank = rank
        C4_.C17.push_state(e)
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
    ap.add_argument('--n-envs', type=int, default=6)
    ap.add_argument('--hours', type=float, required=True, help='cumulative active-training budget (h)')
    ap.add_argument('--ckpt-min', type=float, default=30.0)
    a = ap.parse_args()
    run = C4.RUNS / a.run
    conf = json.loads((run / 'config.json').read_text())
    (run / 'checkpoints').mkdir(parents=True, exist_ok=True)
    sf = run / 'state.json'
    state = json.loads(sf.read_text()) if sf.exists() else {'active_s': 0.0, 'checkpoints': [], 'first_update_wall': None, 'resumes': []}
    if state['active_s'] >= a.hours * 3600 - 1:
        print('[V4] budget already used - nothing to do', flush=True)
        return
    from stable_baselines3 import PPO as SB_PPO
    from stable_baselines3.common.callbacks import BaseCallback
    from stable_baselines3.common.vec_env import SubprocVecEnv, VecNormalize
    seed = int(conf.get('seed', 4400)) + len(state['resumes']) * 100
    venv = VecNormalize(SubprocVecEnv([make_env_fn(conf, i, seed) for i in range(a.n_envs)]), norm_obs=False, norm_reward=True, gamma=PPO['gamma'])
    n_steps = max(64, int(round(PPO['rollout'] / a.n_envs / 8)) * 8)
    kw = {'learning_rate': PPO['lr'], 'clip_range': PPO['clip'], 'target_kl': PPO['kl'], 'n_epochs': PPO['epochs'], 'n_steps': n_steps,
          'batch_size': PPO['batch'], 'gamma': PPO['gamma'], 'gae_lambda': PPO['lambda'], 'ent_coef': 0.0, 'vf_coef': 0.5, 'max_grad_norm': 1.0}
    resume = latest_ckpt(run)
    src = str(resume) if resume else conf['parent_zip']
    model = SB_PPO.load(src, env=venv, device='cpu', custom_objects=kw)
    with open(src[:-4] + '_vecnormalize.pkl', 'rb') as f:
        venv.ret_rms = pickle.load(f).ret_rms
    venv.clip_reward = 10.0
    if not resume:
        model.num_timesteps = 0
    model.set_random_seed(seed)
    C4.C17.push_state(venv)
    state['resumes'].append({'from': src, 'steps': int(model.num_timesteps), 'at': time.strftime('%Y-%m-%d %H:%M:%S'), 'pid': os.getpid(), 'budget_h': a.hours})
    sf.write_text(json.dumps(state, indent=1) + '\n')
    budget_s = a.hours * 3600
    tag = conf.get('tag', 'V4')

    class Cb(BaseCallback):
        def __init__(self):
            super().__init__()
            self.t_upd = None
            self.base = float(state['active_s'])
            self.last_ck = time.time()
            self.frozen = []
            self.ep = {'n': 0, 'r': []}

        def active(self):
            return self.base + (time.time() - self.t_upd if self.t_upd else 0.0)

        def _on_training_start(self):
            if int(self.model.num_timesteps) < WARMUP:
                p = self.model.policy
                self.frozen = [q for q in list(p.mlp_extractor.policy_net.parameters()) + list(p.action_net.parameters()) + [p.log_std] if q.requires_grad]
                for q in self.frozen:
                    q.requires_grad_(False)

        def _on_rollout_end(self):
            if self.t_upd is None:
                self.t_upd = time.time()
                if state['first_update_wall'] is None:
                    state['first_update_wall'] = time.strftime('%Y-%m-%d %H:%M:%S')
                    state['first_update_epoch'] = self.t_upd
                self.last_ck = time.time()
                print(f"[{tag}] first optimizer update at {time.strftime('%H:%M:%S')} (active so far {self.base / 60:.1f} min)", flush=True)

        def save(self, why):
            stem = run / 'checkpoints' / f'ckpt_{int(self.model.num_timesteps) // 1000}k'
            self.model.save(str(stem) + '.zip')
            venv.save(str(stem) + '_vecnormalize.pkl')
            state['active_s'] = self.active()
            state['checkpoints'].append({'stem': stem.name, 'steps': int(self.model.num_timesteps), 'active_min': round(self.active() / 60, 1),
                                         'wall': time.strftime('%Y-%m-%d %H:%M:%S'), 'tag': why})
            sf.write_text(json.dumps(state, indent=1) + '\n')
            print(f"[{tag}] checkpoint {stem.name} ({why}) steps {int(self.model.num_timesteps):,} active {self.active() / 60:.1f} min", flush=True)
            self.last_ck = time.time()

        def _on_step(self):
            if self.frozen and int(self.model.num_timesteps) >= WARMUP:
                for q in self.frozen:
                    q.requires_grad_(True)
                self.frozen = []
                print(f'[{tag}] critic warm-up done at {int(self.model.num_timesteps):,} steps', flush=True)
            for inf in self.locals.get('infos', []):
                if 'episode' in inf:
                    self.ep['n'] += 1
                    self.ep['r'] = (self.ep['r'] + [float(inf['episode']['r'])])[-200:]
            if self.n_calls % 1024 == 0:
                import numpy as np
                (run / 'progress.json').write_text(json.dumps({'steps': int(self.model.num_timesteps), 'active_min': round(self.active() / 60, 2),
                                                               'budget_min': budget_s / 60, 'wall': time.strftime('%Y-%m-%d %H:%M:%S'), 'pid': os.getpid(),
                                                               'episodes': self.ep['n'], 'ep_return_mean200': float(np.mean(self.ep['r'])) if self.ep['r'] else None}) + '\n')
            if self.t_upd and time.time() - self.last_ck >= a.ckpt_min * 60:
                self.save('periodic')
            if self.t_upd and self.active() >= budget_s:
                self.save('block_end')
                (run / 'BLOCK_DONE.json').write_text(json.dumps({'steps': int(self.model.num_timesteps), 'active_min': round(self.active() / 60, 1),
                                                                 'budget_h': a.hours, 'finished': time.strftime('%Y-%m-%d %H:%M:%S')}, indent=1) + '\n')
                return False
            if (run / 'CHECKPOINT_NOW').exists():                      # the supervisor's training cutoff
                (run / 'CHECKPOINT_NOW').unlink()
                self.save('cutoff')
                (run / 'BLOCK_DONE.json').write_text(json.dumps({'steps': int(self.model.num_timesteps), 'active_min': round(self.active() / 60, 1),
                                                                 'budget_h': a.hours, 'finished': time.strftime('%Y-%m-%d %H:%M:%S'), 'cutoff': True}, indent=1) + '\n')
                return False
            return True

    cb = Cb()
    print(f"[{tag}] {time.strftime('%Y-%m-%d %H:%M:%S')} {'RESUME ' + Path(src).name if resume else 'START from ' + Path(src).name} | {conf['profile']} "
          f"v_turn {conf['v_turn']} | n_envs {a.n_envs} | active so far {state['active_s'] / 60:.1f} / {budget_s / 60:.0f} min", flush=True)
    try:
        model.learn(total_timesteps=10 ** 10, callback=cb, reset_num_timesteps=False)
    finally:
        try:
            venv.close()
        except Exception:                                    # noqa: BLE001
            pass


if __name__ == '__main__':
    main()
