#!/usr/bin/env python3
"""V131 trainer (SIMULATION ONLY), 12-19 21:10. = speedsters/v130_20261219/train_v130.py on imit131 (V130 env + soft-floor band + the three
V131 strategies: steps / calm / smooth); ppo_ent_coef and ppo_log_std_max in a reward_cfg.json written before the start are now applied AT
THE START (V130 only read them on a reload). Log adds rug / capture-point / edge / smoothness fields.
V130 docstring follows. = speedsters/v127_20261218/train_v127.py on imit130 (V127 env + the back-to-walk reward),
plus EXPLORATION (V127 finding: log_std -2.52 = std 0.08 and ent_coef 0 after many fine-tunes; no new recovery reaction was found):
  --resume-bump B   log_std + B even with --resume (V127 forced 0)
  --ent-coef E      PPO entropy bonus (V127: 0)
  hot reload (runs/<run>/reward_cfg.json) also reads ppo_ent_coef (sets model.ent_coef) and ppo_log_std_max (log_std clamped to it at
  every 100k log), so exploration can be steered while training runs.
Log adds back_ok_share (share of back-to-walk checks passed).
Everything else as V125: resume from a checkpoint (its top speed and log_std), hot reload of runs/<run>/reward_cfg.json every 100k
steps (a file written before the start is applied at the start), checkpoints every 2M, log every 100k (logs/train_<run>.log), deadline.
    train_v130.py --resume --init <stem> --run <name> --hours H [--envs 4] [--v-top-cap 0.53] [--resume-bump 0.4] [--ent-coef 0.001] [--test]"""
import argparse
import collections
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
V120 = HERE.parent / 'v120_20261217'
V125 = HERE.parent / 'v125_20261217'
V127 = HERE.parent / 'v127_20261218'
V130 = HERE.parent / 'v130_20261219'
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(V120))
sys.path.insert(0, str(V125))
sys.path.insert(0, str(V127))
sys.path.insert(0, str(V130))
sys.path.insert(0, str(HERE))
INIT = V120 / 'runs' / 'v122' / 'checkpoints' / 'v122_52000k'
CMD_OBS = 90


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--hours', type=float, default=8.0)
    ap.add_argument('--envs', type=int, default=9)
    ap.add_argument('--test', action='store_true')
    ap.add_argument('--run', default='v124')
    ap.add_argument('--init', default=str(INIT))
    ap.add_argument('--lr', type=float, default=1.5e-4)
    ap.add_argument('--log-std-bump', type=float, default=0.3)
    ap.add_argument('--v-top', type=float, default=0.45)
    ap.add_argument('--resume', action='store_true', help='--init is a V124 checkpoint: keep its command statistics and log_std (no bump); v_top from its state')
    ap.add_argument('--v-top-set', type=float, default=None)
    ap.add_argument('--v-top-cap', type=float, default=0.70)
    ap.add_argument('--n-steps', type=int, default=None)
    ap.add_argument('--resume-bump', type=float, default=0.0, help='log_std bump applied WITH --resume (V130 exploration)')
    ap.add_argument('--ent-coef', type=float, default=0.0)
    a = ap.parse_args()
    import torch
    import imit131 as J
    import speed  # noqa: F401
    import common132  # noqa: F401
    import common13  # noqa: F401
    from stable_baselines3 import PPO
    from stable_baselines3.common.callbacks import BaseCallback
    from stable_baselines3.common.vec_env import SubprocVecEnv, DummyVecEnv, VecNormalize
    torch.set_num_threads(1)
    run = HERE / 'runs' / a.run
    ck = run / 'checkpoints'
    ck.mkdir(parents=True, exist_ok=True)
    logf = HERE / 'logs' / f'train_{a.run}.log'
    cfg_path = run / 'reward_cfg.json'
    t_start = time.time()
    deadline = t_start + a.hours * 3600.0
    n_env = 2 if a.test else a.envs
    fns = [J.make_env(i, 2_400_000 + 7919 * i, v_top=a.v_top) for i in range(n_env)]
    raw = DummyVecEnv(fns) if a.test else SubprocVecEnv(fns, start_method='spawn')
    venv = VecNormalize.load(a.init + '_vecnormalize.pkl', raw)
    venv.training, venv.norm_reward = True, True
    old = (float(venv.obs_rms.mean[CMD_OBS]), float(venv.obs_rms.var[CMD_OBS]))
    if not a.resume:
        venv.obs_rms.mean[CMD_OBS] = 0.025
        venv.obs_rms.var[CMD_OBS] = 2.5e-4
    else:
        st0 = json.loads(Path(a.init + '_state.json').read_text())
        a.v_top = float(st0.get('v_top', a.v_top))
        a.log_std_bump = float(a.resume_bump)
    if a.v_top_set is not None:
        a.v_top = float(a.v_top_set)
    lr = a.lr
    n_steps = 256 if a.test else (a.n_steps or int(round(9216 / n_env)))
    model = PPO.load(a.init + '.zip', env=venv, device='cpu',
                     custom_objects={'learning_rate': lr, 'lr_schedule': lambda _: lr, 'clip_range': lambda _: 0.2,
                                     'n_steps': n_steps, 'batch_size': 2304, 'n_epochs': 5, 'target_kl': 0.03, 'ent_coef': float(a.ent_coef)})
    with torch.no_grad():
        ls0 = float(model.policy.log_std.mean())
        model.policy.log_std.add_(a.log_std_bump)
    probe = J.make_env(99, 5)().env
    state = {'v_top': a.v_top, 'events': [], 'cfg': dict(probe.c), 'cfg_mtime': None, 'ls_max': None}
    venv.env_method('set_vtop', state['v_top'])
    if not cfg_path.exists():
        cfg_path.write_text(json.dumps(probe.c, indent=1))
    else:                                            # 13:55: a reward_cfg.json written before the start is applied at the start
        d0 = json.loads(cfg_path.read_text())
        d0.pop('v_top', None)
        venv.env_method('set_cfg', d0)
        probe.set_cfg(d0)
        if 'ppo_ent_coef' in d0:                       # V131: exploration settings applied at the start
            model.ent_coef = float(d0['ppo_ent_coef'])
        if d0.get('ppo_log_std_max') is not None:
            state['ls_max'] = float(d0['ppo_log_std_max'])
            with torch.no_grad():
                model.policy.log_std.clamp_(max=state['ls_max'])
    state['cfg_mtime'] = cfg_path.stat().st_mtime
    meta = {'started': time.strftime('%Y-%m-%d %H:%M:%S'), 'deadline': time.strftime('%Y-%m-%d %H:%M', time.localtime(deadline)), 'envs': n_env,
            'n_steps': n_steps, 'v_top_start': a.v_top, 'v_top_cap': a.v_top_cap, 'ent_coef': float(a.ent_coef), 'resume_bump': float(a.resume_bump),
            'init': a.init, 'lr': lr, 'log_std_before': ls0, 'log_std_after': ls0 + a.log_std_bump, 'cmd_obs_rms_before': old,
            'family': str(J.FAMILY), 'family_speeds': probe.fam.v.tolist(), 'cfg': probe.c, 'pid': os.getpid()}
    (run / 'meta.json').write_text(json.dumps(meta, indent=1, default=float))

    def log(d):
        with open(logf, 'a') as f:
            f.write(json.dumps(d, default=float) + '\n')

    log({'event': 'start', **meta})

    class CB(BaseCallback):
        def __init__(self):
            super().__init__()
            self.eps = collections.deque(maxlen=6000)
            self.win = []
            self.last_log = self.last_cur = self.last_ck = 0
            self.t_last, self.s_last = time.time(), 0

        def _on_step(self):
            for info in self.locals['infos']:
                im = info.get('imit')
                if im:
                    if im.get('y_end_cm') is not None:
                        im['y_end_abs_cm'] = abs(im['y_end_cm'])
                        im['drift_abs'] = abs(im['drift_cm_per_m'])
                    self.win.append(im)
            n = self.num_timesteps
            if n - self.last_log >= (20_000 if a.test else 100_000):
                W = self.win
                self.win = []
                self.eps.extend(W)
                if W:
                    def mean(k, ws=W):
                        xs = [w[k] for w in ws if w.get(k) is not None]
                        return float(np.mean(xs)) if xs else None
                    R_ = [w for w in W if w.get('mode') == 'ramp']
                    S_ = [w for w in W if w.get('mode') == 'rsi']
                    dt = time.time() - self.t_last
                    log({'steps': n, 'at': time.strftime('%H:%M:%S'), 'sps': (n - self.s_last) / max(dt, 1e-6), 'episodes': len(W),
                         'completed': float(np.mean([w['completed'] for w in W])),
                         'completed_ramp': float(np.mean([w['completed'] for w in R_])) if R_ else None,
                         'completed_rsi': float(np.mean([w['completed'] for w in S_])) if S_ else None,
                         'len_ramp_s': mean('len_s', R_), 'v_end_ramp': mean('v_end', R_), 'v_peak_ramp': mean('v_peak', R_),
                         'v_sched_end_ramp': mean('v_sched_end', R_), 'v_end_rsi': mean('v_end', S_), 'v': mean('v'),
                         'dist_m': mean('dist_m'), 'pose_rms_deg': mean('pose_rms_deg'), 'contact': mean('contact'), 'flight_match': mean('flight_match'),
                         'both_off_share': mean('both_off_share'), 'pitch_rms_deg': mean('pitch_rms_deg'), 'roll_rms_deg': mean('roll_rms_deg'),
                         'w_rms': mean('w_rms'), 'bal_cost': mean('bal_cost'), 'step_over_share': mean('step_over_share'), 'jcost': mean('jcost'),
                         **{k: mean(k) for k in W[0] if k.startswith('r_')},
                         'stops': dict(collections.Counter(w['stop'] for w in W if w['stop'])),
                         'stops_ramp_first_s': float(np.mean([w['len_s'] < 1.5 for w in R_])) if R_ else None,
                         'y_end_abs_cm': mean('y_end_abs_cm'), 'drift_abs_cm_per_m': mean('drift_abs'), 'head_rms_deg': mean('head_rms_deg'),
                         'vlat_rms': mean('vlat_rms'), 'st_cost': mean('st_cost'),
                         't_reach_ramp_s': mean('t_reach_s', R_), 'est_err_rms': mean('est_err_rms'),
                         'completed_ramp_self': (lambda X_: float(np.mean([w['completed'] for w in X_])) if X_ else None)([w for w in R_ if w.get('pace') == 'self']),
                         'completed_ramp_time': (lambda X_: float(np.mean([w['completed'] for w in X_])) if X_ else None)([w for w in R_ if w.get('pace') == 'time']),
                         'imp_max_bw': mean('imp_max_bw'), 'imp_p99_bw': mean('imp_p99_bw'), 'imp_hi_ticks': mean('imp_hi_ticks'),
                         'flight_hit_share': mean('flight_hit_share'), 'fric_mu': mean('fric_mu'), 'imp_cost': mean('imp_cost'),
                         'fl_rew': mean('fl_rew'), 'fall_cost': mean('fall_cost'), 'psr_max': mean('psr_max'), 'psr_p99': mean('psr_p99'),
                         'psr_hi_ticks': mean('psr_hi_ticks'), 'ovs_cost': mean('ovs_cost'),
                         'completed_weak': (lambda X_: float(np.mean([w['completed'] for w in X_])) if X_ else None)([w for w in R_ if w.get('weak_r')]),
                         'completed_healthy': (lambda X_: float(np.mean([w['completed'] for w in X_])) if X_ else None)([w for w in R_ if not w.get('weak_r')]),
                         'v_top': state['v_top'], 'log_std': float(self.model.policy.log_std.mean().detach()),
                         'pert_lvl': mean('pert_lvl'), 'mu_ep': mean('mu_ep'),
                         'pert_ok_share': (lambda n_: sum(w.get('pert_ok', 0) for w in W) / n_ if n_ else None)(sum(w.get('pert_n', 0) for w in W)),
                         **{f'pert_ok_{k}': (lambda n_, k=k: sum(w.get(f'pert_{k}_ok', 0) for w in W) / n_ if n_ else None)(sum(w.get(f'pert_{k}_n', 0) for w in W))
                            for k in ('push', 'trip', 'slip', 'sag')},
                         'completed_ramp_pert': (lambda X_: float(np.mean([w['completed'] for w in X_])) if X_ else None)([w for w in R_ if w.get('pert_on')]),
                         'completed_ramp_clean': (lambda X_: float(np.mean([w['completed'] for w in X_])) if X_ else None)([w for w in R_ if not w.get('pert_on')]),
                         'back_ok_share': (lambda n_: sum(w.get('back_ok', 0) for w in W) / n_ if n_ else None)(sum(w.get('back_n', 0) for w in W)),
                         'ent_coef': float(self.model.ent_coef),
                         'rug_lvl': mean('rug_lvl'), 'rug_s_on': mean('rug_s', [w for w in W if w.get('rug_on')]), 'rug_share': mean('rug_on'),
                         'completed_rug_clean': (lambda X_: float(np.mean([w['completed'] for w in X_])) if X_ else None)([w for w in R_ if w.get('rug_on') and not w.get('pert_on')]),
                         'completed_hard_clean': (lambda X_: float(np.mean([w['completed'] for w in X_])) if X_ else None)([w for w in R_ if not w.get('rug_on') and not w.get('pert_on')]),
                         'cap_out_share': mean('cap_out_share'), 'cap_cost': mean('cap_cost'), 'edge_cost': mean('edge_cost'), 'warn_n': mean('warn_n'),
                         'rate_rms': mean('rate_rms'), 'acc_rms': mean('acc_rms'), 'smooth_cost': mean('smooth_cost')})
                self.t_last, self.s_last = time.time(), n
                self.last_log = n
                if state.get('ls_max') is not None:
                    import torch as _th
                    with _th.no_grad():
                        self.model.policy.log_std.clamp_(max=state['ls_max'])
                try:
                    mt = cfg_path.stat().st_mtime
                    if mt != state['cfg_mtime']:
                        d = json.loads(cfg_path.read_text())
                        d.pop('v_top', None)
                        if 'ppo_ent_coef' in d:
                            self.model.ent_coef = float(d['ppo_ent_coef'])
                        if 'ppo_log_std_max' in d:
                            state['ls_max'] = None if d['ppo_log_std_max'] is None else float(d['ppo_log_std_max'])
                        venv.env_method('set_cfg', d)
                        state['cfg_mtime'] = mt
                        state['cfg'].update(d)
                        log({'event': 'cfg_reload', 'steps': n, 'cfg': d})
                except (OSError, ValueError) as e:
                    log({'event': 'cfg_reload_failed', 'steps': n, 'error': str(e)})
            if n - self.last_cur >= (40_000 if a.test else 400_000):
                self.last_cur = n
                E = [w for w in list(self.eps)[-2000:] if w.get('mode') == 'ramp']
                if len(E) >= 30:
                    comp = float(np.mean([w['completed'] for w in E]))
                    ve = [w['v_end'] for w in E if w['completed'] and w.get('v_end') is not None]
                    vm = float(np.mean(ve)) if ve else 0.0
                    if comp >= 0.50 and vm >= 0.9 * state['v_top'] and state['v_top'] < a.v_top_cap - 1e-9:
                        state['v_top'] = round(min(a.v_top_cap, state['v_top'] + 0.04), 3)
                        venv.env_method('set_vtop', state['v_top'])
                        ev = f"top speed -> {state['v_top']:.2f} m/s (ramp completion {comp:.2f}, end speed {vm:.3f})"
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
        Path(str(stem) + '_state.json').write_text(json.dumps({'steps': n, **state}, default=float))
        log({'event': 'checkpoint', 'steps': n, 'stem': str(stem)})

    cb = CB()
    model.num_timesteps = 0
    try:
        model.learn(total_timesteps=10 ** 10 if not a.test else 50_000, callback=cb, progress_bar=False, reset_num_timesteps=True)
    finally:
        save(model.num_timesteps, f'{a.run}_final_{model.num_timesteps // 1000}k')
        log({'event': 'end', 'steps': model.num_timesteps, 'hours': (time.time() - t_start) / 3600})
        (HERE / 'results' / f'{a.run}_train.done').write_text(time.strftime('%Y-%m-%d %H:%M:%S') + '\n')
        venv.close()


if __name__ == '__main__':
    main()
