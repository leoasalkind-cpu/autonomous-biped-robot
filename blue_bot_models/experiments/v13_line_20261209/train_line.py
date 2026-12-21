#!/usr/bin/env python3
"""V13 line-keeping trainer (SIMULATION ONLY), one arm of line.ARMS: child of v13_cl_str_4000k (+ its normaliser file) in line.VLine
(the parent's own V13Env + 1.839 kg + surface mix + the arm's line term; see line.py). Derived from campaign_20261209/train_c3.py.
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
import line as L  # noqa: E402

PPO_CFG = {'lr': 3e-5, 'clip': 0.1, 'kl': 0.01, 'epochs': 10, 'rollout': 4096, 'batch': 512, 'gamma': 0.99, 'lambda': 0.95}
WARMUP = 102_400


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--arm', required=True, choices=list(L.ARMS))
    ap.add_argument('--run', required=True)
    ap.add_argument('--steps', type=int, default=6_000_000)
    ap.add_argument('--hours', type=float, default=2.0)
    ap.add_argument('--n-envs', type=int, default=5)
    ap.add_argument('--ckpt-every', type=int, default=400_000)
    ap.add_argument('--hours-from-now', type=float, default=None, help='(re)set the wall-clock deadline to now + this (resumable chunks)')
    a = ap.parse_args()
    import signal

    def _stop(*_):
        raise KeyboardInterrupt                                 # SIGTERM / SIGINT -> the finally block saves a final checkpoint
    signal.signal(signal.SIGTERM, _stop)
    signal.signal(signal.SIGINT, _stop)
    import torch as th
    from stable_baselines3 import PPO
    from stable_baselines3.common.callbacks import BaseCallback
    from stable_baselines3.common.vec_env import SubprocVecEnv, VecNormalize
    B = dict(L.ARMS[a.arm])
    run = Path(a.run)
    ovf = run / 'arm_override.json'                             # 12-10 overnight orchestrator: init / hw / speed / w0 per stage
    if ovf.exists():
        B.update(json.loads(ovf.read_text()))
    CT = {'dir': L.DIR, 'foot': L.FOOT}.get(B['mode'])       # auto-tuned modes: line.DIR (torso path) / line.FOOT (footprint lines)
    if CT is not None:                                          # strength tuned during training, shared with the workers by file
        CT = dict(CT, w0=float(B.get('w0', CT['w0'])), w_max=float(B.get('w_max', CT['w_max'])), compl_drop=float(B.get('compl_drop', CT['compl_drop'])),
                  target_deg=float(B.get('target_deg', CT['target_deg'])))
        W = dict(CT, wd_file=str(run / 'dir_weight.json'), pitch_file=str(run / 'pitch.json'))
        if B.get('pos_w'):
            W['pos_w'] = float(B['pos_w'])
        if B.get('footline_k'):
            W['footline_k'] = float(B['footline_k'])
        for kk in ('fl_lin', 'fl_sq', 'to_lin', 'to_sq'):        # v41: zero is a valid value (keep it)
            if kk in B:
                W[kk] = float(B[kk])
        for kk in ('leg_k', 'leg_asym_k', 'fyaw_k', 'fsh_k', 'tyaw_k', 'tsh_k', 'new_wd', 'dist_lin', 'dist_sq', 'fl_min_dx', 'tyaw_lin', 'stop_charge', 'launch_m', 'launch_tilt_k',
                   'launch_tilt_deg', 'launch_gyro_k', 'launch_gyro_rad', 'launch_head_k', 'launch_head_deg', 'twist_k', 'twist_rad', 'stop_cap', 'tilt_lin', 'tilt_sq', 'tilt_free',
                   'cmd_v', 'cmd_accel', 'spd_target', 'spd_w', 'spd_band'):   # v34 hip roll; v35 / v32.2 foot + torso vectors
            if B.get(kk):
                W[kk] = float(B[kk])
        if B.get('speed'):
            W['spd_file'] = str(run / 'spd.json')
    else:
        W = L.weights()[B['mode']]
    import common132  # noqa: F401  (adds the walk_v13 stack paths, as train132 did)
    import common13 as C13
    PARENT = Path(B['init']) if B.get('init') else L.PARENT    # 22:20: the dir arms start from the picks of the 30 s slope run
    th.set_num_threads(1)
    ck = run / 'checkpoints'
    ck.mkdir(parents=True, exist_ok=True)
    sf = run / 'train_state.json'
    st = json.loads(sf.read_text()) if sf.exists() else None
    if st is None:
        st = {'arm': a.arm, 'family': 'v13', 'mode': B['mode'], 'weights': W, 'walk_seconds': B.get('seconds', 15.0), 'pitch': L.PITCH if B.get('pitch') else None, 'cap_cm': L.CAP_CM, 'near_cm': L.NEAR_CM, 'mix': L.MIX,
              'parent': str(PARENT), 'parent_sha256': L.sha(str(PARENT) + '.zip'), 'root_parent': str(L.PARENT),
              'parent_vecnormalize_sha256': L.sha(str(PARENT) + '_vecnormalize.pkl'),
              'training_mass': '1.839 kg (1.76 V7 placement x0.98-1.02 + 79 g converter, position ESTIMATED, jittered)',
              'ppo': PPO_CFG, 'started': time.strftime('%Y-%m-%d %H:%M:%S'),
              'deadline_unix': time.time() + 3600 * a.hours, 'budget_steps': a.steps, 'checkpoints': [], 'history': [], 'resumes': []}

    def save():
        st['updated'] = time.strftime('%Y-%m-%d %H:%M:%S')
        st['pid'] = os.getpid()
        sf.write_text(L.dumps(st))
    cd = L.cfg_d(B.get('seconds', 15.0))
    if B.get('straight_b'):
        cd['robust']['v10']['v11']['straight_b'].update(B['straight_b'])
        st['straight_b'] = dict(cd['robust']['v10']['v11']['straight_b'])
    if CT is not None:
        wf = run / 'dir_weight.json'
        if 'dir' not in st:
            st['dir'] = {'cfg': CT, 'wd': CT['w0'], 'ref': None, 'updates': [], 'next_update': CT['update_steps'] + WARMUP}
        st['hw'] = B.get('hw')
        wf.write_text(json.dumps({'wd': st['dir']['wd']}))
        if 'pk' not in st:
            st['pk'] = {'k': float(B.get('pitch_k0', L.PITCH['k'])), 'updates': []}
        (run / 'pitch.json').write_text(json.dumps({'k': st['pk']['k']}))
        if B.get('speed') and 'spd' not in st:
            sp = B['speed']
            st['spd'] = {'cfg': L.SPD, 'v': float(sp['v0']), 'target': float(sp['target']), 'accel': float(sp.get('accel0', L.SPD['accel0'])),
                         'v0': float(sp['v0']), 'updates': []}
        if B.get('speed'):
            (run / 'spd.json').write_text(json.dumps({'v': st['spd']['v'], 'accel': st['spd']['accel']}))
    if a.hours_from_now is not None:
        st['deadline_unix'] = time.time() + 3600 * a.hours_from_now
        st['budget_steps'] = max(int(st.get('budget_steps', 0)), a.steps)
    P = PPO_CFG
    stems = sorted(ck.glob('ln_*k.zip'), key=lambda p: int(p.stem.split('_')[1][:-1]))
    resume = stems[-1] if stems else None
    seed = B['seed'] + (int(resume.stem.split('_')[1][:-1]) if resume else 0)
    venv = VecNormalize(SubprocVecEnv([L.make_env(cd, B['mode'], W, i, seed, B.get('pitch', False), B.get('hw')) for i in range(a.n_envs)], start_method='spawn'), norm_obs=False, norm_reward=True, gamma=P['gamma'])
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
            self.win = []                                        # dir arms: training walks since the last weight update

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
                if done and 'line' in info:
                    self.eps.append(dict(info['line'], completed=not info['line']['stop']))
                    self.win.append(self.eps[-1])
            if CT is not None and n >= st['dir']['next_update'] and len(self.win) >= CT['min_walks']:
                Wsp = list(self.win)
                comp_w = float(np.mean([e['completed'] for e in Wsp]))
                early_w = float(np.mean([bool(e.get('early_stop')) for e in Wsp]))
                a13_w = float(np.mean([e.get('above13_s', 0.0) for e in Wsp]))
                PK = st['pk']                                     # pitch tuner: stronger 13 deg cost when the lean comes back
                if a13_w > L.SPD['pitch_hi_s'] and PK['k'] < L.SPD['pitch_k_max']:
                    PK['k'] = min(L.SPD['pitch_k_max'], PK['k'] * 1.3)
                    (run / 'pitch.json').write_text(json.dumps({'k': PK['k']}))
                    PK['updates'].append({'steps': n, 'above13_s': a13_w, 'k': PK['k']})
                if st.get('spd'):                                 # speed curriculum
                    Sd, C2 = st['spd'], L.SPD
                    v_old, a_old = Sd['v'], Sd['accel']
                    if comp_w >= C2['adv_compl'] and early_w <= C2['early_frac_max']:
                        Sd['v'] = min(Sd['target'], round(Sd['v'] + C2['step'], 4))
                        why = 'advance'
                    elif comp_w < C2['ret_compl']:
                        Sd['v'] = max(Sd['v0'], round(Sd['v'] - C2['step'], 4))
                        why = 'retreat'
                    else:
                        why = 'hold'
                    if early_w > C2['early_frac_max']:
                        Sd['accel'] = max(C2['accel_min'], Sd['accel'] * 0.8)
                    else:
                        Sd['accel'] = min(C2['accel0'], Sd['accel'] * 1.1)
                    (run / 'spd.tmp').write_text(json.dumps({'v': Sd['v'], 'accel': Sd['accel']}))
                    (run / 'spd.tmp').replace(run / 'spd.json')
                    vs = [e['v_ss'] for e in Wsp if e.get('v_ss') is not None and e['completed']]
                    Sd['updates'].append({'steps': n, 'at': time.strftime('%H:%M:%S'), 'completed': comp_w, 'early_frac': early_w, 'above13_s': a13_w,
                                          'v_ss_median': float(np.median(vs)) if vs else None, 'v_old': v_old, 'v': Sd['v'], 'accel_old': a_old,
                                          'accel': Sd['accel'], 'why': why})
                    print(json.dumps({'spd_update': Sd['updates'][-1]}, default=float), flush=True)
                Dd = st['dir']
                Dd['next_update'] = n + CT['update_steps']
                Wn = self.win
                self.win = []
                sl = [e[CT['stat_key']] for e in Wn if e.get(CT['stat_key']) is not None]
                comp = float(np.mean([e['completed'] for e in Wn]))
                spd = float(np.mean([e['dist_m'] / e['t'] for e in Wn if e['completed']] or [float('nan')]))
                s_mean = float(np.mean(sl)) if sl else float('nan')
                C = CT
                w_old = Dd['wd']
                if Dd['ref'] is None:
                    Dd['ref'] = {'completed': comp, 'speed': spd, 'steps': n}
                if comp < Dd['ref']['completed'] - C['compl_drop'] or (spd == spd and spd < C['speed_frac'] * Dd['ref']['speed']):
                    f, why = C['backoff'], 'back off (walking got worse)'
                elif s_mean == s_mean:
                    f, why = float(np.clip(np.exp(C['gain'] * (s_mean - C['target_deg']) / C['target_deg']), C['step_lo'], C['step_hi'])), 'slope vs target'
                else:
                    f, why = 1.0, 'no slope data'
                Dd['wd'] = float(np.clip(w_old * f, C['w_min'], C['w_max']))
                (run / 'dir_weight.json.tmp').write_text(json.dumps({'wd': Dd['wd']}))
                (run / 'dir_weight.json.tmp').replace(run / 'dir_weight.json')
                Dd['updates'].append({'steps': n, 'at': time.strftime('%H:%M:%S'), 'walks': len(Wn), 'walk_slope_mean': s_mean, 'completed': comp,
                                      'speed': spd, 'wd_old': w_old, 'factor': f, 'wd': Dd['wd'], 'why': why})
                save()
                print(json.dumps({'dir_update': Dd['updates'][-1]}, default=float), flush=True)
            if n >= self.next_log and self.eps:
                self.next_log += 100_000
                E = list(self.eps)
                stops = {}
                for e in E:
                    if e['stop']:
                        stops[e['stop']] = stops.get(e['stop'], 0) + 1
                surf = sorted(set(e['surface'] for e in E))
                D = [e['cyc_cm_mean'] for e in E if e['cyc_cm_mean'] is not None]
                rec = {'steps': n, 'at': time.strftime('%H:%M:%S'), 'sps': (n - self.n0) / max(time.time() - self.t0, 1e-6), 'episodes': len(E),
                       'completed': float(np.mean([e['completed'] for e in E])), 'stops': stops,
                       'completed_by_surface': {k: float(np.mean([e['completed'] for e in E if e['surface'] == k])) for k in surf},
                       'cyc_cm_mean': float(np.mean(D)) if D else None, 'cyc_cm_median': float(np.median(D)) if D else None,
                       'lat_end_abs_cm': 100 * float(np.mean([abs(e['lat_m']) for e in E])), 'head_abs_deg': float(np.mean([abs(e['head_deg']) for e in E])),
                       'dist_m_mean': float(np.mean([e['dist_m'] for e in E])),
                       'above13_s_mean': float(np.mean([e.get('above13_s', 0.0) for e in E])),
                       'walks_above13_frac': float(np.mean([e.get('above13_s', 0.0) > 0 for e in E])),
                       'pitch_est_max_mean': float(np.mean([e.get('pitch_est_max', 0.0) for e in E])),
                       'pitch_cost_mean': float(np.mean([e.get('pitch_cost', 0.0) for e in E])),
                       'slope_deg_mean': float(np.mean([e['slope_deg_mean'] for e in E if e.get('slope_deg_mean') is not None] or [float('nan')])),
                       'head_cyc_deg_mean': float(np.mean([e['cyc_head_deg_mean'] for e in E if e.get('cyc_head_deg_mean') is not None] or [float('nan')])),
                       'speed_mps_completed': float(np.mean([e['dist_m'] / e['t'] for e in E if e['completed']] or [float('nan')])),
                       'walk_slope_deg_mean': float(np.mean([e['walk_slope_deg'] for e in E if e.get('walk_slope_deg') is not None] or [float('nan')])),
                       'dir_deg_mean': float(np.mean([e['dir_deg_mean'] for e in E if e.get('dir_deg_mean') is not None] or [float('nan')])),
                       'wd': st.get('dir', {}).get('wd'),
                       'cmd_v': (st.get('spd') or {}).get('v'), 'cmd_accel': (st.get('spd') or {}).get('accel'), 'pitch_k': (st.get('pk') or {}).get('k'),
                       'v_ss_median': float(np.median([e['v_ss'] for e in E if e.get('v_ss') is not None and e['completed']] or [float('nan')])),
                       'early_frac': float(np.mean([bool(e.get('early_stop')) for e in E])),
                       'foot_line_deg_mean': float(np.mean([e['foot_line_deg'] for e in E if e.get('foot_line_deg') is not None] or [float('nan')])),
                       'foot_dev_end_cm_mean': float(np.mean([e['foot_dev_end_cm'] for e in E if e.get('foot_dev_end_cm') is not None] or [float('nan')])),
                       'foot_yaw_abs_mean': float(np.mean([e['foot_yaw_abs_deg'] for e in E if e.get('foot_yaw_abs_deg') is not None] or [float('nan')])),
                       'leg_dev_L_mean': float(np.mean([e['leg_dev_L_deg'] for e in E if e.get('leg_dev_L_deg') is not None] or [float('nan')])),
                       'leg_dev_R_mean': float(np.mean([e['leg_dev_R_deg'] for e in E if e.get('leg_dev_R_deg') is not None] or [float('nan')])),
                       'foot_line_signed_mean': float(np.mean([e['foot_line_signed'] for e in E if e.get('foot_line_signed') is not None] or [float('nan')])),
                       'line_cost_mean': {k: float(np.mean([e['cost'][k] for e in E])) for k in E[0]['cost']},
                       'R_mean': float(np.mean([e['R'] for e in E])), 'warmup': bool(self.frozen)}
                st['history'].append(rec)
                save()
                print(json.dumps(rec, default=float), flush=True)
            if n >= self.next_ck:
                self.next_ck += a.ckpt_every
                stem = ck / f'ln_{n // 1000}k'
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
        stem = fin / f'ln_final_{int(model.num_timesteps) // 1000}k'
        model.save(str(stem) + '.zip')
        venv.save(str(stem) + '_vecnormalize.pkl')
        cks = ck / f'ln_{int(model.num_timesteps) // 1000}k'          # 12-10: also a resumable checkpoint (chunked stages resume from it)
        if not Path(str(cks) + '.zip').exists():
            model.save(str(cks) + '.zip')
            venv.save(str(cks) + '_vecnormalize.pkl')
            st['checkpoints'].append({'steps': int(model.num_timesteps), 'stem': str(cks), 'at': time.strftime('%H:%M:%S'), 'kind': 'stop'})
        st['final'] = {'steps': int(model.num_timesteps), 'stem': str(stem)}
        st['done'] = time.time() >= st['deadline_unix'] or int(model.num_timesteps) >= st['budget_steps']
        save()
        try:
            venv.close()
        except Exception:                                       # noqa: BLE001
            pass


if __name__ == '__main__':
    main()
