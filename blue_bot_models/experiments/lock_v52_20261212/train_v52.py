#!/usr/bin/env python3
"""V52 trainer (SIMULATION ONLY), one arm of v52.ARMS. Copy of lock_v51_20261212/train_v51.py (V13 hand-off PPO, AnchoredPPO with the
arm's FIXED anchor beta vs the original v13_CL_clearance_3500k, friction per episode, gait bands per arm) with:
  * the V41.2 straightness stack in the env (v52.make_env / v52.line_W: VLine mode 'foot', weak hip-roll robots)
  * its weight tuner (= v13_line_20261209/train_line.py): wd in <run>/dir_weight.json, read by the workers at every reset; every 200k
    steps after the warm-up: back off x0.8 if completed walks < the run's first window - 0.12 or speed < 90 %, else
    x clip(exp(0.5 (footprint line deg - 0.5) / 0.5), 0.7, 1.5); bounds 0.05..5.0; starts at 0.5
  * gen start = the arm's V51 checkpoint (v52.ARMS[arm]['start']), FRESH reward normaliser, 102,400-step critic warm-up (actor frozen)
Checkpoints g<gen>_<steps>k (+ _vecnormalize.pkl + _anchor.json); --resume-from <stem> for rollbacks; stops at --deadline / SIGTERM."""
import argparse
import json
import os
import pickle
import signal
import sys
import time
from collections import deque
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import v52 as V  # noqa: E402

PPO_CFG = {'lr': 3e-5, 'clip': 0.1, 'kl': 0.01, 'epochs': 10, 'rollout': 4096, 'batch': 512, 'gamma': 0.99, 'lambda': 0.95}
WARMUP = 4096 if os.environ.get('V52_SMOKE') else 102_400                # V52_SMOKE: quick plumbing test only


def make_anchored(PPO, th, F, spaces, explained_variance):
    class AnchoredPPO(PPO):
        def setup_anchor(self, parent_policy, st):
            self.parent_policy = parent_policy
            for q in parent_policy.parameters():
                q.requires_grad_(False)
            self.sig_p = th.exp(parent_policy.log_std.detach())
            self.anc = st                                              # dict with beta, history (saved in train_state / checkpoints)

        def _mu(self, pol, obs):
            return pol.get_distribution(obs).distribution.mean

        def train(self) -> None:                                       # SB3 2.9.2 PPO.train + the anchor term
            self.policy.set_training_mode(True)
            self._update_learning_rate(self.policy.optimizer)
            clip_range = self.clip_range(self._current_progress_remaining)
            entropy_losses, pg_losses, value_losses, clip_fractions, anc_losses, dev0 = [], [], [], [], [], []
            beta = float(self.anc['beta'])
            continue_training = True
            approx_kl_divs = []
            for epoch in range(self.n_epochs):
                approx_kl_divs = []
                for rollout_data in self.rollout_buffer.get(self.batch_size):
                    actions = rollout_data.actions
                    if isinstance(self.action_space, spaces.Discrete):
                        actions = rollout_data.actions.long().flatten()
                    values, log_prob, entropy = self.policy.evaluate_actions(rollout_data.observations, actions)
                    values = values.flatten()
                    advantages = rollout_data.advantages
                    if self.normalize_advantage and len(advantages) > 1:
                        advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)
                    ratio = th.exp(log_prob - rollout_data.old_log_prob)
                    policy_loss_1 = advantages * ratio
                    policy_loss_2 = advantages * th.clamp(ratio, 1 - clip_range, 1 + clip_range)
                    policy_loss = -th.min(policy_loss_1, policy_loss_2).mean()
                    pg_losses.append(policy_loss.item())
                    clip_fractions.append(th.mean((th.abs(ratio - 1) > clip_range).float()).item())
                    value_loss = F.mse_loss(rollout_data.returns, values)
                    value_losses.append(value_loss.item())
                    entropy_loss = -th.mean(-log_prob) if entropy is None else -th.mean(entropy)
                    entropy_losses.append(entropy_loss.item())
                    mu = self._mu(self.policy, rollout_data.observations)
                    with th.no_grad():
                        mu_p = self._mu(self.parent_policy, rollout_data.observations)
                    dmu = mu - mu_p
                    anchor = 0.5 * ((dmu / self.sig_p) ** 2).sum(dim=1).mean()
                    if epoch == 0:
                        dev0.append(float(th.sqrt((dmu.detach() ** 2).mean())))
                    anc_losses.append(anchor.item())
                    loss = policy_loss + self.ent_coef * entropy_loss + self.vf_coef * value_loss + beta * anchor
                    with th.no_grad():
                        log_ratio = log_prob - rollout_data.old_log_prob
                        approx_kl_div = th.mean((th.exp(log_ratio) - 1) - log_ratio).cpu().numpy()
                        approx_kl_divs.append(approx_kl_div)
                    if self.target_kl is not None and approx_kl_div > 1.5 * self.target_kl:
                        continue_training = False
                        break
                    self.policy.optimizer.zero_grad()
                    loss.backward()
                    th.nn.utils.clip_grad_norm_(self.policy.parameters(), self.max_grad_norm)
                    self.policy.optimizer.step()
                self._n_updates += 1
                if not continue_training:
                    break
            # adapt beta from the deviation measured on this rollout BEFORE the update (degrees of joint command, RMS over joints and ticks)
            A = V.ANCHOR
            dev_deg = float(np.degrees(A['rad_per_unit'] * np.mean(dev0))) if dev0 else 0.0
            b_old = beta
            if A.get('fixed') or not self.policy.log_std.requires_grad:  # V51: fixed beta per arm
                pass
            elif dev_deg > 1.5 * A['budget_deg']:
                beta = min(A['beta_max'], beta * A['up'])
            elif dev_deg < A['budget_deg'] / 1.5:
                beta = max(A['beta_min'], beta / A['down'])
            self.anc['beta'] = beta
            self.anc['last'] = {'steps': int(self.num_timesteps), 'dev_deg': dev_deg, 'beta_old': b_old, 'beta': beta,
                                'anchor_loss': float(np.mean(anc_losses)) if anc_losses else None,
                                'pg_loss': float(np.mean(pg_losses)) if pg_losses else None,
                                'approx_kl': float(np.mean(approx_kl_divs)) if approx_kl_divs else None}
            self.anc.setdefault('trace', []).append([int(self.num_timesteps), round(dev_deg, 4), round(beta, 5)])
            self.anc['trace'] = self.anc['trace'][-400:]
            ev = explained_variance(self.rollout_buffer.values.flatten(), self.rollout_buffer.returns.flatten())
            self.logger.record('train/explained_variance', ev)
    return AnchoredPPO


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--arm', required=True, choices=list(V.ARMS))
    ap.add_argument('--n-envs', type=int, default=5)
    ap.add_argument('--ckpt-every', type=int, default=200_000)
    ap.add_argument('--deadline', type=float, required=True, help='unix time')
    ap.add_argument('--resume-from', default=None, help='checkpoint stem (no .zip); default = the parent')
    ap.add_argument('--gen', type=int, default=0)
    a = ap.parse_args()

    def _stop(*_):
        raise KeyboardInterrupt
    signal.signal(signal.SIGTERM, _stop)
    signal.signal(signal.SIGINT, _stop)
    import torch as th
    import torch.nn.functional as F
    from gymnasium import spaces
    from stable_baselines3 import PPO
    from stable_baselines3.common.callbacks import BaseCallback
    from stable_baselines3.common.utils import explained_variance
    from stable_baselines3.common.vec_env import SubprocVecEnv, VecNormalize
    import common132  # noqa: F401
    import common13 as C13
    AnchoredPPO = make_anchored(PPO, th, F, spaces, explained_variance)
    th.set_num_threads(1)
    B = V.ARMS[a.arm]
    run = V.RUNS / a.arm
    ck = run / 'checkpoints'
    ck.mkdir(parents=True, exist_ok=True)
    ref = V.gait_ref()
    assert ref is not None, 'results/gait_ref.json missing (run smoke_v50.py ref first)'
    sf = run / 'train_state.json'
    st = json.loads(sf.read_text()) if sf.exists() else {'arm': a.arm, 'arm_cfg': B, 'levels': V.LEVELS, 'start': B['start'], 'parent': str(V.PARENT),
                                                          'line_W': V.line_W(run), 'hw': V.HW, 'strait_arm': V.STRAIT_ARM,
                                                          'tilt': V.TILT, 'anchor_cfg': V.ANCHOR, 'gait_ref': ref, 'ppo': PPO_CFG,
                                                          'walk_s': V.WALK_S, 'warmup': WARMUP, 'segments': [], 'history': []}
    seg = {'gen': a.gen, 'from': a.resume_from or 'start', 'n_envs': a.n_envs, 'started': time.strftime('%Y-%m-%d %H:%M:%S'), 'pid': os.getpid(),
           'deadline': time.strftime('%Y-%m-%d %H:%M', time.localtime(a.deadline))}
    st['segments'].append(seg)

    def save():
        st['updated'] = time.strftime('%Y-%m-%d %H:%M:%S')
        tmp = run / 'train_state.tmp'
        tmp.write_text(json.dumps(st, indent=1, default=float))
        tmp.replace(sf)
    P = PPO_CFG
    start_steps = 0
    if a.resume_from:
        start_steps = int(json.loads(Path(a.resume_from + '_anchor.json').read_text())['steps'])
    seed = B['seed'] + 1000 * a.gen + start_steps // 1000
    cd = V.cfg_d()
    T = V.TUNER
    if os.environ.get('V52_SMOKE'):
        T = dict(T, update_steps=8192, min_walks=2)
    if 'dir' not in st:                                                # wd tuner state (persists across generations)
        st['dir'] = {'cfg': T, 'wd': T['w0'], 'ref': None, 'updates': [], 'next_update': T['update_steps'] + WARMUP}
    (run / 'dir_weight.json').write_text(json.dumps({'wd': st['dir']['wd']}))
    venv = VecNormalize(SubprocVecEnv([V.make_env(cd, a.arm, i, seed, ref, run) for i in range(a.n_envs)], start_method='spawn'),
                        norm_obs=False, norm_reward=True, gamma=P['gamma'])
    venv.clip_reward = 10.0
    custom = {'learning_rate': P['lr'], 'clip_range': P['clip'], 'target_kl': P['kl'], 'n_epochs': P['epochs'], 'n_steps': max(1, P['rollout'] // a.n_envs),
              'batch_size': P['batch'], 'gamma': P['gamma'], 'gae_lambda': P['lambda'], 'ent_coef': 0.0, 'vf_coef': 0.5, 'max_grad_norm': 1.0}
    parent = PPO.load(str(V.PARENT) + '.zip', device='cpu')
    if a.resume_from:
        model = PPO.load(a.resume_from + '.zip', env=venv, device='cpu', custom_objects=custom)
        with open(a.resume_from + '_vecnormalize.pkl', 'rb') as f:
            venv.ret_rms = pickle.load(f).ret_rms
        anc = json.loads(Path(a.resume_from + '_anchor.json').read_text())['anchor']
        model.num_timesteps = start_steps
    else:                                                              # V52 start: the arm's V51 checkpoint, FRESH reward normaliser
        assert B.get('start'), 'fork.json missing: no V51 start checkpoint for this arm'
        model = PPO.load(B['start'] + '.zip', env=venv, device='cpu', custom_objects=custom)
        model.num_timesteps = 0
        anc = {}
    anc['beta'] = float(B['beta'])                                     # fixed per arm
    model._num_timesteps_at_start = model.num_timesteps
    model.__class__ = AnchoredPPO
    model.setup_anchor(parent.policy, anc)
    model.set_random_seed(seed)
    C13.push_state(venv)
    save()
    warm = (not a.resume_from)
    if not a.resume_from:
        st['dir']['next_update'] = T['update_steps'] + WARMUP

    def ckpt(tag=None):
        n = int(model.num_timesteps)
        stem = ck / (tag or f'g{a.gen}_{n // 1000}k')
        model.save(str(stem) + '.zip')
        venv.save(str(stem) + '_vecnormalize.pkl')
        Path(str(stem) + '_anchor.json').write_text(json.dumps({'steps': n, 'gen': a.gen, 'anchor': {k: v for k, v in model.anc.items() if k != 'trace'}}, default=float))
        seg['last_ckpt'] = stem.name
        seg['steps'] = n
        save()
        return stem

    class CB(BaseCallback):
        def __init__(self):
            super().__init__()
            self.eps = deque(maxlen=300)
            self.win = []
            self.next_ck = (int(model.num_timesteps) // a.ckpt_every + 1) * a.ckpt_every
            self.next_log = int(model.num_timesteps) + 50_000
            self.frozen = []
            self.t0, self.n0 = time.time(), int(model.num_timesteps)

        def _on_training_start(self):
            if warm:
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
                if done and 'line' in info and 'v50' in info['line']:   # (the V50 env's stats key)
                    ln = info['line']
                    ep = {'stop': ln.get('stop'), 't': ln.get('t'), 'dist_m': ln.get('dist_m'), 'lat_m': ln.get('lat_m'), **ln['v50'],
                          'foot_line_deg': ln.get('foot_line_deg'), 'foot_dev_cm': ln.get('foot_dev_mean_cm'), 'foot_yaw_deg': ln.get('foot_yaw_abs_deg'),
                          'head_deg': ln.get('cyc_head_deg_mean'), 'line_cost': float(sum((ln.get('cost') or {}).values())), 'hr_kp': ln.get('hr_kp')}
                    ep['completed'] = (not ep['stop']) or ep['stop'] == 'ended'
                    self.eps.append(ep)
                    self.win.append(ep)
            Dd = st['dir']
            if n >= Dd['next_update'] and len(self.win) >= T['min_walks']:   # wd tuner (train_line.py rule)
                Wn, self.win = self.win, []
                Dd['next_update'] = n + T['update_steps']
                sl = [e['foot_line_deg'] for e in Wn if e.get('foot_line_deg') is not None]
                comp = float(np.mean([e['completed'] for e in Wn]))
                spd = float(np.mean([(e['dist_m'] or 0.0) / max(e['t'] or 1e-6, 1e-6) for e in Wn if e['completed']] or [float('nan')]))
                s_mean = float(np.mean(sl)) if sl else float('nan')
                w_old = Dd['wd']
                if Dd['ref'] is None:
                    Dd['ref'] = {'completed': comp, 'speed': spd, 'steps': n}
                if comp < Dd['ref']['completed'] - T['compl_drop'] or (spd == spd and spd < T['speed_frac'] * Dd['ref']['speed']):
                    f, why = T['backoff'], 'back off (walking got worse)'
                elif s_mean == s_mean:
                    f, why = float(np.clip(np.exp(T['gain'] * (s_mean - T['target_deg']) / T['target_deg']), T['step_lo'], T['step_hi'])), 'footprint line vs target'
                else:
                    f, why = 1.0, 'no footprint data'
                Dd['wd'] = float(np.clip(w_old * f, T['w_min'], T['w_max']))
                (run / 'dir_weight.json.tmp').write_text(json.dumps({'wd': Dd['wd']}))
                (run / 'dir_weight.json.tmp').replace(run / 'dir_weight.json')
                Dd['updates'].append({'steps': n, 'at': time.strftime('%H:%M:%S'), 'walks': len(Wn), 'foot_line_mean': s_mean, 'completed': comp,
                                      'speed': spd, 'wd_old': w_old, 'factor': f, 'wd': Dd['wd'], 'why': why})
                Dd['updates'] = Dd['updates'][-300:]
                save()
                print(json.dumps({'wd_update': Dd['updates'][-1]}, default=float), flush=True)
            if n >= self.next_log and self.eps:
                E = list(self.eps)[-100:]
                comp = [e for e in E if not e['stop'] or e['stop'] == 'ended']
                stops = {}
                for e in E:
                    if e['stop'] and e['stop'] != 'ended':
                        stops[e['stop']] = stops.get(e['stop'], 0) + 1
                lift = [e['lift_m'][f] for e in E for f in (0, 1) if e.get('lift_m') and e['lift_m'][f] is not None]
                h = {'steps': n, 'at': time.strftime('%H:%M:%S'), 'sps': (n - self.n0) / max(time.time() - self.t0, 1e-6), 'walks': len(E),
                     'completed': len(comp) / len(E), 'tilt13': float(np.mean([bool(e['tilt13']) for e in E])), 'stops': stops,
                     'dist_m': float(np.mean([e['dist_m'] or 0.0 for e in E])),
                     'drift_cm_per_m': float(np.median([100 * abs(e['lat_m'] or 0) / max(e['dist_m'] or 0, 0.1) for e in comp])) if comp else None,
                     'tilt_max_med': float(np.median([e['tilt_max'] for e in E])),
                     'step_mm': 1000 * float(np.median([e['step_m'] for e in E if e.get('step_m') is not None] or [np.nan])),
                     'lift_mm': 1000 * float(np.median(lift)) if lift else None,
                     'cost_gait': float(np.mean([e['cost_gait'] for e in E])), 'cost_barrier': float(np.mean([e['cost_barrier'] for e in E])),
                     'cost_stop': float(np.mean([e['cost_stop'] for e in E])), 'anchor': {k: v for k, v in model.anc.get('last', {}).items()},
                     'foot_line_deg': float(np.median([e['foot_line_deg'] for e in E if e.get('foot_line_deg') is not None] or [np.nan])),
                     'foot_dev_cm': float(np.median([e['foot_dev_cm'] for e in E if e.get('foot_dev_cm') is not None] or [np.nan])),
                     'foot_yaw_deg': float(np.median([e['foot_yaw_deg'] for e in E if e.get('foot_yaw_deg') is not None] or [np.nan])),
                     'head_deg': float(np.median([e['head_deg'] for e in E if e.get('head_deg') is not None] or [np.nan])),
                     'cost_line': float(np.mean([e['line_cost'] for e in E])), 'wd': st['dir']['wd']}
                st['history'].append(h)
                st['history'] = st['history'][-600:]
                print(json.dumps(h, default=float), flush=True)
                self.next_log = n + 50_000
                save()
            if n >= self.next_ck:
                ckpt()
                self.next_ck += a.ckpt_every
            if time.time() > a.deadline:
                return False
            return True
    try:
        model.learn(total_timesteps=10 ** 9, callback=CB(), reset_num_timesteps=False)
    except KeyboardInterrupt:
        pass
    finally:
        s = ckpt()
        seg['ended'] = time.strftime('%Y-%m-%d %H:%M:%S')
        save()
        print(json.dumps({'final': s.name}), flush=True)
        try:                                                           # 01:07 dry run: venv.close() can hang after a SIGTERM mid-recv
            for pr in venv.venv.processes:
                pr.terminate()
        except Exception:                                              # noqa: BLE001
            pass
        sys.stdout.flush()
        os._exit(0)


if __name__ == '__main__':
    main()
