#!/usr/bin/env python3
"""SPEEDSTERS trainer (SIMULATION ONLY), one arm of speed.ARMS (v80 precise fast walker / v100 runner). Copy of
experiments/pitch_v66_20261213/train_v66.py (AnchoredPPO) with the speedster env (speed.make_env). Gen-0 start = V60.2 g1_2162k weights +
Adam state, a FRESH reward normaliser (the reward scale changed completely: V80 penalties ~100x the walking reward, V100 a new reward) and a
critic warm-up (actor frozen) of PPO['warmup'] steps. V100: KL anchor weight 0, exploration std x exp(log_std_bump) at the start, larger
learning rate / clip. PPO settings per arm (PPO_CFG) can be overridden with --ppo JSON (the controller passes the reviewed values).
Logs speed, pitch, clearance, reward-term sizes and PPO health every 50k steps."""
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
import speed as V  # noqa: E402

PPO_CFG = {
    'v80': {'lr': 3e-5, 'clip': 0.1, 'kl': 0.01, 'epochs': 10, 'rollout': 4096, 'batch': 512, 'gamma': 0.99, 'lambda': 0.95,
            'warmup': 102_400, 'log_std_bump': 0.0},
    'v100': {'lr': 1e-4, 'clip': 0.2, 'kl': 0.02, 'epochs': 10, 'rollout': 8192, 'batch': 1024, 'gamma': 0.99, 'lambda': 0.95,
             'warmup': 153_600, 'log_std_bump': 0.4},
    # 12-14 round 2. V80's KL anchor (0.01 to V60.2) was ~3-10x its policy-gradient loss all night (anchor_loss 2.2-3.4 x 0.01 vs
    # |pg_loss| 0.003-0.013; mean action within 1.3-1.6 deg of V60.2) and approx_kl ~0.025 kept tripping the 1.5 x 0.01 early stop:
    # V81 = anchor 0.002 to V80 final (ARMS beta), lr 3e-5 -> 5e-5, clip 0.1 -> 0.15, target_kl 0.01 -> 0.02, exploration std x exp(0.15)
    'v81': {'lr': 5e-5, 'clip': 0.15, 'kl': 0.02, 'epochs': 10, 'rollout': 4096, 'batch': 512, 'gamma': 0.99, 'lambda': 0.95,
            'warmup': 0, 'log_std_bump': 0.15, 'bump_on_resume': True},
    'v101': {'lr': 7e-5, 'clip': 0.15, 'kl': 0.02, 'epochs': 10, 'rollout': 8192, 'batch': 1024, 'gamma': 0.99, 'lambda': 0.95,
             'warmup': 0, 'log_std_bump': 0.0},
}
# 12-14 night 2: V82a / V82b continue V81 w2 (anchor 0.0002 in ARMS: the pitch target moves 2.5-4.5 deg), V102 / V103 continue the runners
for _n in ('v82a', 'v82b'):
    PPO_CFG[_n] = dict(PPO_CFG['v81'], log_std_bump=0.0, bump_on_resume=False)
for _n in ('v102', 'v103'):
    PPO_CFG[_n] = dict(PPO_CFG['v101'])
# 12-15 exact angle: the same settings as the night-2 parents
for _n in ('v83a', 'v83b'):
    PPO_CFG[_n] = dict(PPO_CFG['v82a'])
for _n in ('v104', 'v105'):
    PPO_CFG[_n] = dict(PPO_CFG['v102'])
# 12-15 real -> sim imitation: a new reward on a resumed policy -> critic warm-up with the actor frozen for the first 150k steps
for _n in ('v106', 'v107'):
    PPO_CFG[_n] = dict(PPO_CFG['v102'], warmup_resume=150_000)
PPO_CFG['v108'] = dict(PPO_CFG['v102'], lr=1e-4, clip=0.2, warmup_resume=100_000)   # 12-15 sprint: 2 h alone, faster steps, critic re-fit
for _n in ('v109s', 'v109r', 'v110s', 'v110r'):                   # 12-16 GAIT25: new gait terms on resumed V107 -> critic re-fit
    PPO_CFG[_n] = dict(PPO_CFG['v102'], lr=1e-4, clip=0.2, warmup_resume=100_000)
for _n in ('v111', 'v112', 'v113'):                               # 12-16 V111-V113 from V109R w1: new terms -> critic re-fit
    PPO_CFG[_n] = dict(PPO_CFG['v102'], lr=1e-4, clip=0.2, warmup_resume=100_000)
PPO_CFG['v121'] = dict(PPO_CFG['v102'], lr=1e-4, clip=0.2, warmup=100_000, log_std_bump=0.3)
PPO_CFG['v123'] = dict(PPO_CFG['v121'])   # 12-17 V123: V113 w1 + imitation of teacher A7   # 12-17 V121: V113 w1 + imitation of expert B (new reward -> critic warm-up, a little more exploration)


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
            dev_deg = float(np.degrees(0.25 * np.mean(dev0))) if dev0 else 0.0   # residual 0.25 rad per action unit
            b_old = beta                                                   # fixed beta per arm (v80 0.01 as V60.2, v100 0)
            self.anc['beta'] = beta
            self.anc['last'] = {'steps': int(self.num_timesteps), 'dev_deg': dev_deg, 'beta_old': b_old, 'beta': beta,
                                'anchor_loss': float(np.mean(anc_losses)) if anc_losses else None,
                                'pg_loss': float(np.mean(pg_losses)) if pg_losses else None,
                                'approx_kl': float(np.mean(approx_kl_divs)) if approx_kl_divs else None,
                                'entropy': -float(np.mean(entropy_losses)) if entropy_losses else None,
                                'value_loss': float(np.mean(value_losses)) if value_losses else None,
                                'clip_fraction': float(np.mean(clip_fractions)) if clip_fractions else None,
                                'log_std_mean': float(self.policy.log_std.detach().mean())}
            self.anc.setdefault('trace', []).append([int(self.num_timesteps), round(dev_deg, 4), round(beta, 5)])
            self.anc['trace'] = self.anc['trace'][-400:]
            ev = explained_variance(self.rollout_buffer.values.flatten(), self.rollout_buffer.returns.flatten())
            self.logger.record('train/explained_variance', ev)
            self.anc['last']['explained_variance'] = float(ev)
    return AnchoredPPO


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--arm', required=True, choices=list(V.ARMS))
    ap.add_argument('--n-envs', type=int, default=5)
    ap.add_argument('--ckpt-every', type=int, default=200_000)
    ap.add_argument('--deadline', type=float, required=True, help='unix time')
    ap.add_argument('--resume-from', default=None, help='checkpoint stem (no .zip); default = the parent')
    ap.add_argument('--gen', type=int, default=0)
    ap.add_argument('--ppo', default=None, help='JSON overrides of PPO_CFG[arm]')
    ap.add_argument('--log-every', type=int, default=50_000)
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
    ref = V.gait_ref(a.arm)
    assert ref is not None, 'results/gait_ref.json missing (run smoke_v50.py ref first)'
    sf = run / 'train_state.json'
    P = dict(PPO_CFG[a.arm])
    if a.ppo:
        P.update(json.loads(a.ppo))
    st = json.loads(sf.read_text()) if sf.exists() else {'arm': a.arm, 'arm_cfg': B, 'start': B['start'], 'parent': B['anchor_ref'], 'family': B['family'],
                                                          'gait_ref': ref, 'walk_s': V.WALK_S, 'segments': [], 'history': []}
    seg = {'gen': a.gen, 'from': a.resume_from or 'start', 'n_envs': a.n_envs, 'started': time.strftime('%Y-%m-%d %H:%M:%S'), 'pid': os.getpid(),
           'deadline': time.strftime('%Y-%m-%d %H:%M', time.localtime(a.deadline)), 'ppo': P}
    st['segments'].append(seg)

    def save():
        st['updated'] = time.strftime('%Y-%m-%d %H:%M:%S')
        tmp = run / 'train_state.tmp'
        tmp.write_text(json.dumps(st, indent=1, default=float))
        tmp.replace(sf)
    start_steps = 0
    if a.resume_from:
        start_steps = int(json.loads(Path(a.resume_from + '_anchor.json').read_text())['steps'])
    seed = B['seed'] + 1000 * a.gen + start_steps // 1000
    cd = V.cfg_d(a.arm)
    venv = VecNormalize(SubprocVecEnv([V.make_env(cd, a.arm, i, seed, ref) for i in range(a.n_envs)], start_method='spawn'),
                        norm_obs=False, norm_reward=True, gamma=P['gamma'])
    venv.clip_reward = 10.0
    custom = {'learning_rate': P['lr'], 'clip_range': P['clip'], 'target_kl': P['kl'], 'n_epochs': P['epochs'], 'n_steps': max(1, P['rollout'] // a.n_envs),
              'batch_size': P['batch'], 'gamma': P['gamma'], 'gae_lambda': P['lambda'], 'ent_coef': 0.0, 'vf_coef': 0.5, 'max_grad_norm': 1.0}
    parent = PPO.load(B['anchor_ref'] + '.zip', device='cpu')                 # KL anchor = the arm's own parent
    if a.resume_from:
        model = PPO.load(a.resume_from + '.zip', env=venv, device='cpu', custom_objects=custom)
        with open(a.resume_from + '_vecnormalize.pkl', 'rb') as f:
            venv.ret_rms = pickle.load(f).ret_rms
        anc = json.loads(Path(a.resume_from + '_anchor.json').read_text())['anchor']
        model.num_timesteps = start_steps
        if ((a.gen == 0 and P.get('bump_on_resume')) or (P.get('bump_gen') is not None and a.gen == int(P['bump_gen']))) \
                and P.get('log_std_bump'):                       # 12-16 03:00: bump_gen = one exploration bump at that gen only   # 12-14 round 2: gen 0 continues a parent's final
            with th.no_grad():
                model.policy.log_std.add_(float(P['log_std_bump']))
    else:                                                              # gen 0: V60.2 weights + Adam, FRESH reward normaliser
        model = PPO.load(B['start'] + '.zip', env=venv, device='cpu', custom_objects=custom)
        model.num_timesteps = 0
        anc = {}
        if P.get('log_std_bump'):
            with th.no_grad():
                model.policy.log_std.add_(float(P['log_std_bump']))
    anc['beta'] = float(P.get('beta', B['beta']))                      # fixed per arm; 12-14 16:50: --ppo '{"beta": x}' overrides (V81 window 1)
    model._num_timesteps_at_start = model.num_timesteps
    model.__class__ = AnchoredPPO
    model.setup_anchor(parent.policy, anc)
    model.set_random_seed(seed)
    C13.push_state(venv)
    save()
    warm = (not a.resume_from) or ((a.gen == 0 or (P.get('warm_gen') is not None and a.gen == int(P['warm_gen'])))
                                    and bool(P.get('warmup_resume')))   # 12-16 03:00: warm_gen = critic warm-up after a reward change   # 12-15: imitation arms warm the critic on resume
    WARMUP = int(P['warmup']) if not a.resume_from else start_steps + int(P.get('warmup_resume', 0))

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
            self.next_ck = (int(model.num_timesteps) // a.ckpt_every + 1) * a.ckpt_every
            self.next_log = int(model.num_timesteps) + a.log_every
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
                if done and 'line' in info and 'speed' in info['line']:
                    ln = info['line']
                    self.eps.append({'stop': ln.get('stop'), 't': ln.get('t'), 'dist_m': ln.get('dist_m'), 'lat_m': ln.get('lat_m'),
                                     **(ln.get('v50') or {}), **{('s_' + k): v for k, v in ln['speed'].items()},
                                     'p_stab': (ln.get('v60') or {}).get('stab')})
            if n >= self.next_log and self.eps:
                E = list(self.eps)[-100:]
                comp = [e for e in E if not e['stop'] or e['stop'] == 'ended']
                stops = {}
                for e in E:
                    if e['stop'] and e['stop'] != 'ended':
                        stops[e['stop']] = stops.get(e['stop'], 0) + 1

                def md(key, X=None, f=np.median):
                    v = [e[key] for e in (E if X is None else X) if e.get(key) is not None]
                    return float(f(v)) if v else None

                def ft(leg, key):
                    v = [e[key][leg] for e in E if e.get(key) and e[key][leg] is not None]
                    return float(np.median(v)) if v else None
                costs = {}
                tk = sum(max(e.get('s_ticks') or 1, 1) for e in E)
                for e in E:
                    for k, v in (e.get('s_costs') or {}).items():
                        costs[k] = costs.get(k, 0.0) + v
                rug = [e for e in E if e.get('s_surface') == 'rug']
                hard = [e for e in E if e.get('s_surface') == 'hard']
                h = {'steps': n, 'at': time.strftime('%H:%M:%S'), 'sps': (n - self.n0) / max(time.time() - self.t0, 1e-6), 'walks': len(E),
                     'completed': len(comp) / len(E), 'stops': stops, 'fail_share': 1.0 - len(comp) / len(E),
                     'dist_m': float(np.mean([e['dist_m'] or 0.0 for e in E])),
                     'v_ss': md('s_v_ss', comp), 'v_ss_rug': md('s_v_ss', [e for e in comp if e.get('s_surface') == 'rug']),
                     'v_ss_hard': md('s_v_ss', [e for e in comp if e.get('s_surface') == 'hard']), 'v_tgt': md('s_v_tgt'),
                     'pitch_mean': md('s_pitch_mean'), 'pitch_std': md('s_pitch_std'), 'in_band': md('s_in_band', f=np.mean),
                     'pitch_between_sd': md('s_pitch_mean', f=np.std), 'pitch_mean_imu': md('s_pitch_mean_imu'),
                     'in_band_imu': md('s_in_band_imu', f=np.mean), 'pitch_between_sd_imu': md('s_pitch_mean_imu', f=np.std),
                     'T_used': md('s_T_used'), 'px_dev': md('s_px_dev'), 'px_dev_signed': md('s_px_dev_signed'), 'ma_sd': md('s_ma_sd'),
                     'in_tgt_imu': md('s_in_tgt_imu', f=np.mean),
                     'im_q_rms': md('s_im_q_rms'), 'im_c_rms': md('s_im_c_rms'), 'im_p_abs': md('s_im_p_abs'), 'assist_n': md('s_assist_n'),
                     'completed_par': (lambda P_: (sum(1 for e in P_ if not e['stop'] or e['stop'] == 'ended') / len(P_)) if P_ else None)(
                         [e for e in E if e.get('s_level') == '0']),
                     'v_ss_par': md('s_v_ss', [e for e in comp if e.get('s_level') == '0']),
                     'completed_low': (lambda P_: (sum(1 for e in P_ if not e['stop'] or e['stop'] == 'ended') / len(P_)) if P_ else None)(
                         [e for e in E if e.get('s_level') in ('0', '1', '2', '3')]),
                     'n_low': sum(1 for e in E if e.get('s_level') in ('0', '1', '2', '3')),
                     'abs_err': md('s_abs_err'), 'pitch_min_med': md('s_pitch_min'), 'pitch_max_med': md('s_pitch_max'),
                     'pitch_start_max': md('s_pitch_start_max'),
                     'lift_L': ft(0, 's_lift_mean'), 'lift_R': ft(1, 's_lift_mean'), 'apex_L': ft(0, 's_apex_mean'), 'apex_R': ft(1, 's_apex_mean'),
                     'lift_L_rug': float(np.median([e['s_lift_mean'][0] for e in rug if e.get('s_lift_mean') and e['s_lift_mean'][0] is not None] or [np.nan])),
                     'lift_R_rug': float(np.median([e['s_lift_mean'][1] for e in rug if e.get('s_lift_mean') and e['s_lift_mean'][1] is not None] or [np.nan])),
                     'lift_L_hard': float(np.median([e['s_lift_mean'][0] for e in hard if e.get('s_lift_mean') and e['s_lift_mean'][0] is not None] or [np.nan])),
                     'lift_R_hard': float(np.median([e['s_lift_mean'][1] for e in hard if e.get('s_lift_mean') and e['s_lift_mean'][1] is not None] or [np.nan])),
                     'low_share': md('s_low_share', f=np.mean), 'steps_per_s': float(np.median([e['s_n_steps'] / max(e['s_t'] - 3.0, 1.0) for e in E if e.get('s_n_steps')] or [np.nan])),
                     'flight_share': float(np.mean([e.get('s_flight_ticks', 0) / max(e.get('s_ticks') or 1, 1) for e in E])),
                     'cost_per_tick': {k: v / tk for k, v in costs.items()}, 'pos_per_tick': md('s_pos_per_tick'),
                     'tilt_max_med': md('tilt_max'), 'step_m_cyc': md('step_m'), 'stage': md('s_stage'),
                     'adv_mm': md('s_adv_mm'), 'adv_mm_rug': md('s_adv_mm', [e for e in comp if e.get('s_surface') == 'rug']),
                     'run_share': float(np.mean([e.get('s_run_ticks', 0) / max(e.get('s_ticks') or 1, 1) for e in E])),
                     'run_steps_per_s': float(np.median([e.get('s_run_steps', 0) / max((e.get('s_t') or 0) - 1.0, 1.0) for e in E])),
                     'bounce': md('s_bounce'), 'S_T': md('s_S_T'), 'pushes_per_walk': md('s_pushes', f=np.mean),
                     'ds_med': md('s_ds_med'), 'ho_min_med': md('s_ho_min_med'),
                     'ln_med_cm': md('s_ln_med_cm'), 'ln_p90_cm': md('s_ln_p90_cm'), 'kn_med_deg': md('s_kn_med_deg'), 'cmd_v': md('s_cmd_v'),
                     'lat_abs_med': float(np.median([abs(e['lat_m']) for e in comp if e.get('lat_m') is not None] or [np.nan])),
                     'drift_cm_per_m': float(np.median([100 * abs(e['lat_m']) / max(e['dist_m'], 0.1) for e in comp
                                                        if e.get('lat_m') is not None and e.get('dist_m')] or [np.nan])),
                     'anchor': {k: v for k, v in model.anc.get('last', {}).items()}}
                st['history'].append(h)
                st['history'] = st['history'][-600:]
                print(json.dumps(h, default=float), flush=True)
                self.next_log = n + a.log_every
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
