#!/usr/bin/env python3
"""V67 trainer (copy of the V65 trainer, env = v67.make_env).
V65 trainer (SIMULATION ONLY, Mac): one 1-hour block of PPO for a V65 turn or stop run (copy of turn_90_v4/t4/train4.py: same PPO
settings, active-hour budget, critic warm-up, periodic checkpoints) with v65.make_env (Pres4Env from rest, 1.839 kg, V60.2 prefix walker,
rug / friction / V3 grips, Pi bus A, extra pitch-band and foot-drag terms). The run directory (absolute) holds config.json:
kind (turn | stop), direction (+1 left / -1 right), parent_zip, profile, v_turn, train_overrides, rew4, train_spec, stop_spec, extra, w_extra.
Every 25 learner episodes: success share of the learner segments (seq4.seg_ok) per surface class -> progress.json / history.jsonl."""
import argparse
import json
import os
import pickle
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import v67 as V  # noqa: E402
import common4 as C4  # noqa: E402
import seq4 as SQ  # noqa: E402

TRAIN_OVERRIDES = {'reward': {'w_head_hold': 0.4, 'head_free_deg': 1.0, 'head_full_deg': 5.0},
                   'train': {'p_90': 1.0, 'p_noturn': 0.0, 'angle_deg': [90.0, 90.0]}}
STOP_REWARD = {'w_slip': 0.8, 'slip_free_mmps': 1.0, 'slip_full_mmps': 15.0, 'w_speed': 1.0, 'speed_full': 0.015}
TRAIN_SPEC = {'p': {'rest_turn': 0.5, 'walk_turn': 0.2, 'walkaway': 0.2, 'plain': 0.1}, 'p_away_after_turn': 0.5}
PPO = {'lr': 3e-05, 'clip': 0.1, 'kl': 0.01, 'epochs': 10, 'rollout': 4096, 'batch': 512, 'gamma': 0.99, 'lambda': 0.95}
WARMUP = 102400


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
    run = Path(a.run)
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
    venv = VecNormalize(SubprocVecEnv([V.make_env(conf, i, seed) for i in range(a.n_envs)], start_method='spawn'), norm_obs=False, norm_reward=True, gamma=PPO['gamma'])
    n_steps = max(64, int(round(PPO['rollout'] / a.n_envs / 8)) * 8)
    kw = {'learning_rate': float(conf.get('lr') or PPO['lr']), 'clip_range': float(conf.get('clip') or PPO['clip']), 'target_kl': float(conf.get('kl') or PPO['kl']), 'n_epochs': PPO['epochs'], 'n_steps': n_steps,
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
    tag = conf.get('tag', 'V65')

    class Cb(BaseCallback):
        def __init__(self):
            super().__init__()
            self.t_upd = None
            self.base = float(state['active_s'])
            self.last_ck = time.time()
            self.frozen = []
            self.ep = {'n': 0, 'r': []}
            self.hist = []

        def active(self):
            return self.base + (time.time() - self.t_upd if self.t_upd else 0.0)

        def _on_training_start(self):
            if int(self.model.num_timesteps) < int(conf.get('warmup', WARMUP)):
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
            if self.frozen and int(self.model.num_timesteps) >= int(conf.get('warmup', WARMUP)):
                for q in self.frozen:
                    q.requires_grad_(True)
                self.frozen = []
                print(f'[{tag}] critic warm-up done at {int(self.model.num_timesteps):,} steps', flush=True)
            for inf in self.locals.get('infos', []):
                if 'episode' in inf:
                    self.ep['n'] += 1
                    self.ep['r'] = (self.ep['r'] + [float(inf['episode']['r'])])[-200:]
                    q = inf.get('seq4') or {}
                    v = inf.get("v67") or {}
                    segs = [sg for sg in (q.get('segs') or []) if sg.get('kind') == ('walkstop' if conf['kind'] == 'stop' else 'turn')]
                    if conf['kind'] == 'turn':
                        segs = segs[-1:]
                    elif q.get('segs'):
                        segs = q['segs']
                    for sg in segs:
                        try:
                            ok = bool(SQ.seg_ok(sg))
                        except Exception:                            # noqa: BLE001
                            ok = False
                        self.hist.append({'surface': v.get('surface'), 'ok': ok, 'stop': sg.get('stop'), 'p_max': v.get('p_max'), 'p_min': v.get('p_min'),
                                          'drag_mm': v.get('drag_mm'), 'in_band': v.get('in_band'), 'stand_in': v.get('stand_in'), 'ready': v.get('ready'), 'c_out': v.get('c_out')})
                    if self.ep['n'] % 25 == 0 and self.hist:
                        H = self.hist[-200:]
                        def sh(sel):
                            X = [h['ok'] for h in H if sel(h)]
                            return (round(float(np.mean(X)), 3), len(X)) if X else (None, 0)
                        row = {'steps': int(self.model.num_timesteps), 'wall': time.strftime('%H:%M:%S'), 'episodes': self.ep['n'], 'ok_all': sh(lambda h: True),
                               'ok_rug': sh(lambda h: h['surface'] == 'rug'), 'ok_level': sh(lambda h: h['surface'] not in ('rug', 'orig')),
                               'ok_orig': sh(lambda h: h['surface'] == 'orig'), 'stops': {k: sum(1 for h in H if h['stop'] == k) for k in {h['stop'] for h in H if h['stop']}},
                               'p_max_med': float(np.median([h['p_max'] for h in H if h['p_max'] is not None] or [np.nan])),
                               'p_min_med': float(np.median([h['p_min'] for h in H if h['p_min'] is not None] or [np.nan])),
                               'drag_mm_med': float(np.median([h['drag_mm'] for h in H if h['drag_mm'] is not None] or [np.nan])),
                               'in_band_mean': float(np.mean([h['in_band'] for h in H if h.get('in_band') is not None] or [np.nan])),
                               'stand_in_mean': float(np.mean([h['stand_in'] for h in H if h.get('stand_in') is not None] or [np.nan])),
                               'ready_mean': float(np.mean([h['ready'] for h in H if h.get('ready') is not None] or [np.nan])),
                               'c_out_med': float(np.median([h['c_out'] for h in H if h.get('c_out') is not None] or [np.nan])),
                               'ret_mean': float(np.mean(self.ep['r'][-50:]))}
                        with open(run / 'history.jsonl', 'a') as fh:
                            fh.write(json.dumps(row) + '\n')
            if self.n_calls % 1024 == 0:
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
