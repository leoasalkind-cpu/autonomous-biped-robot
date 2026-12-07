#!/usr/bin/env python3
"""BlueBot Walk V16 training, one lane = one V14 parent checkpoint + one mean-ankle-lift target (SIMULATION ONLY).

    .venv/bin/python experiments/walk_v16/v16/train16.py --run <RUN_ID> --name B_4cm --until 5000000

HANDOFF (as V13 / V14): actor + critic + log-std from the lane's V14 parent checkpoint; observation scaling = the parent's fixed in-env scaling (VecNormalize
norm_obs False); fresh Adam; constant lr; fresh reward normaliser; critic warm-up (actor frozen); step counter 0. Before any optimisation: fork parity (weights
identical; closed-loop rollout reproduces the parent's actions exactly). BLOCKS: --until N trains to N steps, saving a resumable checkpoint (weights + Adam +
reward normaliser + step counter) every 500k; rerunning continues from the latest complete checkpoint; the supervisor decides extensions (config16 train).
MONITOR at every 500k checkpoint on DEV seeds: NOMINAL (8 seeds x 2 cover placements x low / normal grips, 15 s, 1.76 kg) + ROBUST (8 seeds, v7_cad, normal grip,
forward kick M1 at 4 gait phases) for the candidate and (once, cached) the unchanged parent on the same episodes: eligibility + score (config16 select);
best.json = highest score among eligible checkpoints; the final checkpoint is kept separately.
"""
import argparse
import csv
import json
import os
import re
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common16 as C16  # noqa: E402
import eval16 as E16  # noqa: E402
from stable_baselines3.common.callbacks import BaseCallback  # noqa: E402

COLS = ['mu', 'stopped', 'stop', 'travel_m', 'r_total', 'r14_bal_stop', 'r14_pen_pitch', 'r14_pen_sustain', 'r14_pen_rate', 'r13_pen_abs_xt', 'r13_pen_still', 'r11_pen_clear',
        'pitch_max_deg', 'abs_xt_mean_m', 'n_kicks']
V16COLS = ['n_swings', 'n_completed', 'lift_L', 'lift_R', 'pay_target', 'pay_weak', 'pay_pair', 'pay_recover', 'pen_incomplete', 'pen_scrape', 'pen_impact', 'pen_dur',
           'pen_slip', 'pen_still', 'recovered', 'kicks_fwd']


def build(cfg, cal, lane, run_dir, n_envs, vec_cls, seed, resume_stem=None):
    import pickle
    from stable_baselines3 import PPO
    from stable_baselines3.common.vec_env import VecNormalize
    from env_v16 import make_env
    P = cfg['train']['ppo']
    cfg_d = C16.cfg_d_for(cfg, lane, cal, training=True, scorer_lane=lane)
    venv = VecNormalize(vec_cls([make_env(cfg_d, i, seed) for i in range(n_envs)]), norm_obs=False, norm_reward=True, gamma=P['gamma'])
    ppo = {'learning_rate': P['lr'], 'clip_range': P['clip'], 'target_kl': P['kl'], 'n_epochs': P['epochs'], 'n_steps': max(1, P['rollout'] // n_envs),
           'batch_size': P['batch'], 'gamma': P['gamma'], 'gae_lambda': P['lambda'], 'ent_coef': 0.0, 'vf_coef': 0.5, 'max_grad_norm': 1.0}
    src = (str(resume_stem) + '.zip') if resume_stem else str(C16.parent_stem(cfg, lane)) + '.zip'
    model = PPO.load(src, env=venv, device='cpu', tensorboard_log=str(run_dir), custom_objects=ppo)
    if resume_stem:
        with open(str(resume_stem) + '_vecnormalize.pkl', 'rb') as f:
            venv.ret_rms = pickle.load(f).ret_rms
    else:
        pol = model.policy
        pol.optimizer = pol.optimizer_class(pol.parameters(), lr=P['lr'], **pol.optimizer_kwargs)
        model.num_timesteps = 0
        model._num_timesteps_at_start = 0
    venv.clip_reward = 10.0
    model.set_random_seed(seed)
    C16.push_state(venv)
    return model, venv, cfg_d, ppo, src


def fork_parity(model, cfg, cal, lane, ticks=300):
    import torch as th
    from stable_baselines3 import PPO
    from env_v16 import V16Env
    ref = PPO.load(str(C16.parent_stem(cfg, lane)) + '.zip', device='cpu')
    a, b = ref.policy.state_dict(), model.policy.state_dict()
    w_diff = max(float((a[k].float() - b[k].float()).abs().max()) if a[k].numel() else 0.0 for k in a)
    env = V16Env(C16.cfg_d_for(cfg, lane, cal, training=False, scorer_lane=lane))
    C16.push_state(env)
    env.set_eval('v7_cad', C16.eval_kg(cfg), 'pi', 0.62)
    env.set_cmd(0.025)
    obs, _ = env.reset(seed=cfg['eval']['seeds']['CHECK'])
    da, n = 0.0, 0
    with th.no_grad():
        for _ in range(ticks):
            x = ref.predict(obs[None], deterministic=True)[0][0]
            y = model.predict(obs[None], deterministic=True)[0][0]
            da = max(da, float(np.abs(x - y).max()))
            obs, _, term, trunc, _ = env.step(x)
            n += 1
            if term or trunc:
                break
    return {'weights_max_abs_diff': w_diff, 'same_tensors': sorted(a) == sorted(b), 'ticks': n, 'max_action_diff': da,
            'ok': bool(sorted(a) == sorted(b) and w_diff == 0.0 and da == 0.0)}


def lift_q(L, H):
    lo = L['lift_lower']
    if not np.isfinite(lo):
        return 0.0
    mt = min(L['meet_at'].get(str(int(round(1000 * H))), {'L': 0.0, 'R': 0.0}).values())
    return 0.5 * min(1.0, lo / H) + 0.3 * float(mt if np.isfinite(mt) else 0.0) + 0.2 * float(L['completed_share'] if np.isfinite(L['completed_share']) else 0.0)


def score_rec(cfg, lane, rows, cand):
    S = cfg['select']
    H = cfg['lanes'][lane]['target_m']
    c, b = E16.summarize(rows, cand, 'nominal'), E16.summarize(rows, 'PARENT', 'nominal')
    cr, br = E16.summarize(rows, cand, 'robust'), E16.summarize(rows, 'PARENT', 'robust')
    bal_q = 1.0 - (0.4 * c['balance_fail']['rate'] + 0.6 * cr['balance_fail']['rate'])
    mov = (c['moving_completion']['k'] + cr['moving_completion']['k']) / max(c['n'] + cr['n'], 1)
    lq = lift_q(c['lift'], H)
    score = S['w_balance'] * bal_q + S['w_moving'] * mov + S['w_lift'] * lq
    why = []
    if c['travel_m'] < S['min_travel_frac'] * b['travel_m'] - 1e-9:
        why.append(f"travel {c['travel_m']:.3f} < {S['min_travel_frac']} x parent {b['travel_m']:.3f}")
    if c['moving_completion']['rate'] < b['moving_completion']['rate'] - S['max_moving_completion_drop'] - 1e-9:
        why.append(f"nominal moving completion {c['moving_completion']['rate']:.2f} < parent {b['moving_completion']['rate']:.2f} - {S['max_moving_completion_drop']}")
    if c['slip_rate'] > S['max_slip_ratio'] * b['slip_rate'] + S['slip_allow_mmps'] + 1e-9:
        why.append(f"slip {c['slip_rate']:.1f} > {S['max_slip_ratio']} x parent {b['slip_rate']:.1f} + {S['slip_allow_mmps']}")
    if c['abs_xt_mean_m'] > b['abs_xt_mean_m'] + S['max_xt_increase_m'] + 1e-9:
        why.append(f"|cross-track| {1000 * c['abs_xt_mean_m']:.0f} mm > parent {1000 * b['abs_xt_mean_m']:.0f} + {1000 * S['max_xt_increase_m']:.0f}")
    if c['head_absmean_deg'] > b['head_absmean_deg'] + S['max_head_increase_deg'] + 1e-9:
        why.append(f"|heading| {c['head_absmean_deg']:.1f} > parent {b['head_absmean_deg']:.1f} + {S['max_head_increase_deg']}")
    keep = ('n', 'travel_m', 'pitch_max_deg', 'pitch_mean_deg', 'abs_xt_mean_m', 'head_absmean_deg', 'slip_rate', 'lift')
    pack = lambda s: {**{k: s.get(k) for k in keep}, **{k: s[k] for k in ('fall', 'balance_fail', 'balance_stop', 'heading_stop', 'moving_completion', 'stops_by_reason')}}  # noqa: E731
    return {'score': score, 'balance_q': bal_q, 'moving': mov, 'lift_q': lq, 'eligible': not why, 'why': why,
            'nominal': pack(c), 'robust': pack(cr), 'parent_nominal': pack(b), 'parent_robust': pack(br)}


class Schedule(BaseCallback):
    def __init__(self, cfg, cal, cal_path, cfg_path, lane, run_dir, until, workers, every, n_seeds, state=None):
        super().__init__()
        self.cfg, self.cal, self.cal_path, self.cfg_path, self.lane, self.dir = cfg, cal, str(cal_path), str(cfg_path), lane, Path(run_dir)
        self.until, self.workers, self.every, self.n_seeds = int(until), workers, int(every), int(n_seeds)
        self.pool, self.base_rows, self.health, self.stop, self.stop_kind = None, None, None, None, None
        self.state = state or {'checkpoints': [], 'best': None, 'resumes': []}

    def _on_training_start(self):
        (self.dir / 'checkpoints').mkdir(parents=True, exist_ok=True)
        new = not (self.dir / 'episodes_train.csv').exists()
        self.ep_f = open(self.dir / 'episodes_train.csv', 'a', newline='')
        self.ep_w = csv.writer(self.ep_f)
        if new:
            self.ep_w.writerow(['steps'] + COLS + V16COLS)
        self.next_ck = (int(self.num_timesteps) // self.every + 1) * self.every
        if self.every >= 10 ** 12:
            return
        if not self.state['checkpoints']:
            self._record(self.evaluate_checkpoint(None))
            self._write()

    def _tasks(self, pols):
        cfg = self.cfg
        s = E16.seeds(cfg, 'DEV', self.n_seeds)
        T = E16.tasks(pols, E16.GRIPS, s, cfg, set_name='nominal', cfg_path=self.cfg_path, cal=self.cal_path)
        T += E16.tasks(pols, ('normal',), s, cfg, placements=[('v7_cad', C16.eval_kg(cfg))], pushes=E16.robust_conditions(cfg, self.cal, 'monitor'),
                       set_name='robust', cfg_path=self.cfg_path, cal=self.cal_path)
        return T

    def evaluate_checkpoint(self, stem):
        if self.pool is None:
            self.pool = E16.pool(self.workers)
        H = self.cfg['lanes'][self.lane]['target_m']
        bf = self.dir / 'monitor_parent_rows.json'
        slim = lambda R: [{k: v for k, v in r.items() if k not in ('pitch_trace', 'track', 'swings16', 'trace16')} for r in R]   # noqa: E731
        if self.base_rows is None:
            if bf.exists():
                self.base_rows = json.loads(bf.read_text())
            else:
                self.base_rows = slim(E16.evaluate(self._tasks({'PARENT': {'zip': str(C16.parent_stem(self.cfg, self.lane)) + '.zip', 'who': self.lane, 'target_m': H}}), self.pool))
                bf.write_text(json.dumps(self.base_rows, default=float) + '\n')
        rows = list(self.base_rows)
        cand = 'PARENT'
        if stem is not None:
            rows += slim(E16.evaluate(self._tasks({'CAND': {'zip': f'{stem}.zip', 'who': self.lane, 'target_m': H}}), self.pool))
            cand = 'CAND'
        rec = {'checkpoint': 'checkpoint_0k' if stem is None else Path(stem).name, 'steps': 0 if stem is None else int(self.num_timesteps), 'target_m': H}
        rec.update(score_rec(self.cfg, self.lane, rows, cand))
        rec['verdict'] = 'ELIGIBLE' if rec['eligible'] else 'NOT_ELIGIBLE'
        return rec

    def _save(self):
        n = int(self.num_timesteps)
        stem = self.dir / 'checkpoints' / f'checkpoint_{n // 1000}k'
        self.model.save(str(stem) + '.zip', exclude=['train'])
        self.training_env.save(str(stem) + '_vecnormalize.pkl')
        Path(str(stem) + '_config.json').write_text((Path(str(C16.parent_stem(self.cfg, self.lane)) + '_config.json')).read_text())
        L = self.cfg['lanes'][self.lane]
        Path(str(stem) + '_v16.json').write_text(json.dumps({'lane': self.lane, 'parent': L['parent_label'], 'parent_stem': L['parent_stem'], 'steps': n, 'swing_lift_mm': 0.0,
                                                             'mass_kg': self.cfg['robot']['mass_kg'], 'train_target_mean_ankle_lift_m': L['target_m']}, indent=1) + '\n')
        return stem

    def _record(self, rec):
        self.state['checkpoints'].append(rec)
        N, R = rec['nominal'], rec['robust']
        Lf = N['lift']
        print(f"[V16 {self.lane} {rec['checkpoint']} {time.strftime('%H:%M:%S')}] {rec['verdict']} | score {rec['score']:.3f} (balance_q {rec['balance_q']:.3f} moving "
              f"{rec['moving']:.2f} lift_q {rec['lift_q']:.3f}) | ankle lift mean L/R {C16.fmt_cm(Lf['lift_mean_L'])}/{C16.fmt_cm(Lf['lift_mean_R'])} cm "
              f"(target {100 * rec['target_m']:.0f}) peak {C16.fmt_cm(Lf['lift_peak_L'])}/{C16.fmt_cm(Lf['lift_peak_R'])} completed {Lf['completed_share']:.2f} | nominal: "
              f"bal-fail {N['balance_fail']['k']}/{N['n']} falls {N['fall']['k']} travel {N['travel_m']:.3f} |xt| {1000 * N['abs_xt_mean_m']:.0f}mm | robust: bal-fail "
              f"{R['balance_fail']['k']}/{R['n']} (parent {rec['parent_robust']['balance_fail']['k']}/{rec['parent_robust']['n']})"
              + (f" | {'; '.join(rec['why'])}" if rec['why'] else ''), flush=True)
        if rec['steps'] > 0:
            lf = self.dir / 'checkpoints' / f"{rec['checkpoint']}_v16.json"
            if lf.exists():
                L = json.loads(lf.read_text())
                L.update({'measured_DEV_nominal_mean_ankle_lift_m_L_R': [Lf['lift_mean_L'], Lf['lift_mean_R']], 'score': rec['score'], 'verdict': rec['verdict'],
                          'label': f"trained toward {100 * rec['target_m']:.0f} cm mean ankle lift | DEV measured {C16.fmt_cm(Lf['lift_mean_L'])} / {C16.fmt_cm(Lf['lift_mean_R'])} cm (L / R)"})
                lf.write_text(json.dumps(L, indent=1, default=float) + '\n')
        if rec['verdict'] == 'ELIGIBLE' and rec['steps'] > 0:
            best = self.state['best']
            if best is None or rec['score'] > best['score']:
                self.state['best'] = {'checkpoint': rec['checkpoint'], 'score': rec['score'], 'steps': rec['steps']}
                (self.dir / 'best.json').write_text(json.dumps(self.state['best'], indent=1) + '\n')

    def _write(self):
        self.state.update({'stopped': self.stop, 'stop_kind': self.stop_kind, 'steps': int(self.num_timesteps), 'updated': time.time()})
        (self.dir / 'v16_state.json').write_text(json.dumps(self.state, indent=1, default=float) + '\n')
        with open(self.dir / 'monitor.csv', 'w', newline='') as fh:
            w = csv.writer(fh)
            w.writerow(['checkpoint', 'steps', 'verdict', 'score', 'balance_q', 'moving', 'lift_q', 'lift_mean_L_cm', 'lift_mean_R_cm', 'lift_peak_L_cm', 'lift_peak_R_cm',
                        'completed_share', 'nom_balance_fail', 'nom_falls', 'rob_balance_fail', 'rob_n', 'nom_travel_m', 'abs_xt_mm', 'why'])
            for r in self.state['checkpoints']:
                N, R = r['nominal'], r['robust']
                Lf = N['lift']
                cm = lambda x: round(100 * x, 2) if x is not None and np.isfinite(x) else ''   # noqa: E731
                w.writerow([r['checkpoint'], r['steps'], r['verdict'], round(r['score'], 4), round(r['balance_q'], 4), round(r['moving'], 3), round(r['lift_q'], 4),
                            cm(Lf['lift_mean_L']), cm(Lf['lift_mean_R']), cm(Lf['lift_peak_L']), cm(Lf['lift_peak_R']), round(Lf['completed_share'], 3),
                            N['balance_fail']['k'], N['fall']['k'], R['balance_fail']['k'], R['n'], round(N['travel_m'], 3), round(1000 * N['abs_xt_mean_m'], 1), '; '.join(r['why'])])

    def _on_step(self):
        if self.health is not None and self.health.reason and not self.stop:
            self.stop, self.stop_kind = self.health.reason, 'ppo'
        for info in self.locals.get('infos', []):
            v = info.get('v9')
            if v:
                s = v.get('v16') or {'swings': [], 'pay': {}, 'pen': {}}
                C = [x for x in s['swings'] if x['completed']]
                mL = [x['mean'] for x in C if x['foot'] == 0]
                mR = [x['mean'] for x in C if x['foot'] == 1]
                ext = [len(s['swings']), len(C), round(float(np.mean(mL)), 4) if mL else '', round(float(np.mean(mR)), 4) if mR else '']
                ext += [round(s['pay'].get(k, 0.0), 2) for k in ('target', 'weak', 'pair', 'recover')] + [round(s['pen'].get(k, 0.0), 2) for k in ('incomplete', 'scrape', 'impact', 'dur', 'slip', 'still')]
                ext += [s.get('recovered', 0), s.get('kicks_fwd', 0)]
                v = dict(v, n_kicks=len(v.get('kicks') or []))
                self.ep_w.writerow([int(self.num_timesteps)] + [(round(v[k], 4) if isinstance(v.get(k), float) else v.get(k, '')) for k in COLS] + ext)
                for k in ('stopped', 'travel_m', 'r_total', 'pitch_max_deg'):
                    x = v.get(k, float('nan'))
                    if isinstance(x, (int, float)) and np.isfinite(x):
                        self.logger.record_mean(f'v16_ep/{k}', float(x))
                if mL and mR:
                    self.logger.record_mean('v16_ep/lift_lower_cm', 100 * min(np.mean(mL), np.mean(mR)))
        if not self.stop and self.num_timesteps >= self.next_ck:
            self.next_ck += self.every
            self.ep_f.flush()
            self._record(self.evaluate_checkpoint(self._save()))
            self._write()
        if not self.stop and self.num_timesteps >= self.until:
            last = max([c['steps'] for c in self.state['checkpoints']] or [0])
            if int(self.num_timesteps) - last > 4096:
                self.ep_f.flush()
                stem = self._save()
                if self.every < 10 ** 12:
                    self._record(self.evaluate_checkpoint(stem))
            self.stop, self.stop_kind = f'block {self.until // 1000}k reached', 'block'
        if self.stop:
            print(f'[V16 {self.lane}] STOPPING ({self.stop_kind}): {self.stop}', flush=True)
            self._write()
            return False
        return True

    def _on_training_end(self):
        self._write()
        if getattr(self, 'ep_f', None):
            self.ep_f.close()
        if self.pool is not None:
            self.pool.close()
            self.pool.join()
            self.pool = None


def latest_complete(run_dir):
    import zipfile
    cks = sorted((run_dir / 'checkpoints').glob('checkpoint_*k.zip'), key=lambda p: int(re.findall(r'(\d+)k', p.name)[-1]))
    for z in reversed(cks):
        stem = Path(str(z)[:-4])
        try:
            with zipfile.ZipFile(z) as f:
                ok = 'policy.pth' in f.namelist() and 'policy.optimizer.pth' in f.namelist() and f.testzip() is None
        except Exception:                                     # noqa: BLE001
            ok = False
        if ok and all(Path(str(stem) + s).exists() for s in ('_vecnormalize.pkl', '_config.json', '_v16.json')):
            return stem
        print(f'[V16 {run_dir.name}] skipping incomplete {z.name}', flush=True)
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--run', required=True)
    ap.add_argument('--name', required=True)
    ap.add_argument('--until', type=int, required=True)
    ap.add_argument('--monitor-every', type=int)
    ap.add_argument('--monitor-seeds', type=int)
    ap.add_argument('--n-envs', type=int)
    ap.add_argument('--workers', type=int)
    ap.add_argument('--no-monitor', action='store_true', help='benchmark only')
    a = ap.parse_args()
    root = C16.RUNS / a.run
    cfg_path = root / 'config_used.json'
    if not cfg_path.exists():
        raise SystemExit(f'{root}: no frozen config (the supervisor freezes config16.json + calibration first)')
    cfg = C16.load_config(cfg_path)
    cal_path = root / 'calibration.json'
    cal = json.loads(cal_path.read_text())
    lane = a.name
    if lane not in cfg['lanes']:
        raise SystemExit(f'unknown lane {lane}')
    T = cfg['train']
    cap = int(T['max_steps_per_lane'])
    until = min(a.until, cap)
    run_dir = root / lane
    if (run_dir / 'DONE.json').exists():
        print(f'[V16 {lane}] DONE.json present - complete, skipped', flush=True)
        return
    pz = str(C16.parent_stem(cfg, lane)) + '.zip'
    lin = {'lane': lane, 'parent': cfg['lanes'][lane]['parent_label'], 'init': cfg['lanes'][lane]['parent_stem'] + '.zip', 'init_sha256': C16.sha(pz),
           'target_mean_ankle_lift_m': cfg['lanes'][lane]['target_m'], 'max_steps': cap, 'seed': T['seed'], 'config_sha256': C16.sha(cfg_path),
           'calibration_sha256': C16.sha(cal_path), 'handoff': cfg['handoff'],
           'observation_normalisation': "none in VecNormalize (norm_obs False); the parent's fixed in-env observation scaling from its own _config.json"}
    if lin['init_sha256'] != cfg['lanes'][lane]['zip_sha256']:
        raise SystemExit(f"parent sha256 {lin['init_sha256']} != frozen {cfg['lanes'][lane]['zip_sha256']}")
    lf = run_dir / 'lineage.json'
    if lf.exists():
        old = json.loads(lf.read_text())
        bad = [k for k in ('init_sha256', 'max_steps', 'config_sha256', 'calibration_sha256') if old.get(k) != lin.get(k)]
        if bad:
            raise SystemExit(f'[V16 {lane}] RESUME REFUSED: lineage changed {bad}')
    resume = latest_complete(run_dir) if run_dir.exists() else None
    from stable_baselines3.common.vec_env import SubprocVecEnv
    import importlib.util
    run_dir.mkdir(parents=True, exist_ok=True)
    if not lf.exists():
        lin['created'] = time.strftime('%Y-%m-%dT%H:%M:%S')
        lf.write_text(json.dumps(lin, indent=1, default=float) + '\n')
        blk = C16.cfg_d_for(cfg, lane, cal, training=True, scorer_lane=lane)['robust']['v10']
        (run_dir / 'reward_block.json').write_text(json.dumps(blk, indent=1, default=float) + '\n')
    stamp = time.strftime('%Y%m%d_%H%M%S')
    state = None
    if resume:
        sf = run_dir / 'v16_state.json'
        state = json.loads(sf.read_text()) if sf.exists() else None
    n_resume = int(re.findall(r'(\d+)k', resume.name)[-1]) * 1000 if resume else 0
    if resume and n_resume >= until:
        print(f'[V16 {lane}] already at {n_resume:,} >= {until:,} steps', flush=True)
        (run_dir / f'BLOCK_{until // 1000}k.json').write_text(json.dumps({'steps': n_resume, 'at': stamp}) + '\n')
        return
    seed = T['seed'] + (n_resume // 1000 if resume else 0)
    model, venv, cfg_d, ppo, src = build(cfg, cal, lane, run_dir, a.n_envs or T['n_envs'], SubprocVecEnv, seed, resume_stem=resume)
    if resume and state:
        n_ck = int(model.num_timesteps)
        state['checkpoints'] = [c for c in state['checkpoints'] if c['steps'] <= n_ck]
        if state.get('best') and state['best']['steps'] > n_ck:
            state['best'] = None
            for c in state['checkpoints']:
                if c['verdict'] == 'ELIGIBLE' and c['steps'] > 0 and (state['best'] is None or c['score'] > state['best']['score']):
                    state['best'] = {'checkpoint': c['checkpoint'], 'score': c['score'], 'steps': c['steps']}
        state.setdefault('resumes', []).append({'from': resume.name, 'steps': n_ck, 'at': stamp})
    if not resume:
        par = fork_parity(model, cfg, cal, lane)
        print(f'[V16 {lane}] fork parity vs parent: {json.dumps(par)}', flush=True)
        L = json.loads(lf.read_text())
        L.setdefault('fork_parity', []).append({**par, 'at': stamp})
        lf.write_text(json.dumps(L, indent=1, default=float) + '\n')
        if not par['ok']:
            raise SystemExit(f'[V16 {lane}] FORK PARITY FAILED - nothing trained')
    (run_dir / f'run_info_{stamp}.json').write_text(json.dumps({'lane': lane, 'loaded_from': src, 'resumed': bool(resume), 'ppo': ppo, 'argv': sys.argv, 'pid': os.getpid(),
                                                                'until': until, 'env_seed': seed, 'simulation_only': True}, indent=1, default=str) + '\n')
    spec = importlib.util.spec_from_file_location('v4_train', C16.PKG / 'repo' / 'scripts' / 'v4_train.py')
    v4 = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(v4)
    every = 10 ** 12 if a.no_monitor else (a.monitor_every or T['monitor_every'])
    sched = Schedule(cfg, cal, cal_path, cfg_path, lane, run_dir, until, a.workers or T['workers'], every, a.monitor_seeds or T['monitor_seeds'], state=state)
    if a.no_monitor:
        sched._write = lambda: None
    sched.health = v4.PPOHealth(model, run_dir, kl_max=T['ppo']['kl_stop'])

    class Warmup(BaseCallback):
        def __init__(self, steps):
            super().__init__()
            self.steps, self.frozen = int(steps), []

        def _on_training_start(self):
            if int(self.num_timesteps) < self.steps:
                p = self.model.policy
                self.frozen = [q for q in list(p.mlp_extractor.policy_net.parameters()) + list(p.action_net.parameters()) + [p.log_std] if q.requires_grad]
                for q in self.frozen:
                    q.requires_grad_(False)
                print(f'[critic warm-up] actor frozen until {self.steps:,} steps', flush=True)

        def _on_step(self):
            if self.frozen and int(self.num_timesteps) >= self.steps:
                for q in self.frozen:
                    q.requires_grad_(True)
                self.frozen = []
                print(f'[critic warm-up] done at {int(self.num_timesteps):,} steps', flush=True)
            return True

    n0 = int(model.num_timesteps)
    print(f"[V16 {lane}] {time.strftime('%Y-%m-%d %H:%M:%S')} parent {cfg['lanes'][lane]['parent_label']} | target {100 * cfg['lanes'][lane]['target_m']:.0f} cm mean ankle lift | "
          f"{'RESUME from ' + resume.name if resume else 'HANDOFF from parent'} | steps {n0:,} -> {until:,}", flush=True)
    t0 = time.time()
    try:
        model.learn(total_timesteps=max(1, until - n0), callback=[Warmup(cfg['handoff']['critic_warmup']), sched], reset_num_timesteps=False)
    finally:
        try:
            venv.close()
        except Exception:                                    # noqa: BLE001
            pass
        sched._write()
        rate = (int(model.num_timesteps) - n0) / max(time.time() - t0, 1e-6)
        print(f'[V16 {lane}] {int(model.num_timesteps):,} steps, {(time.time() - t0) / 3600:.2f} h this session, {rate:.0f} steps/s', flush=True)
        if a.no_monitor:
            (run_dir / 'BENCH.json').write_text(json.dumps({'steps': int(model.num_timesteps) - n0, 'seconds': time.time() - t0, 'steps_per_s': rate}) + '\n')
        elif sched.stop_kind == 'block':
            (run_dir / f'BLOCK_{until // 1000}k.json').write_text(json.dumps({'steps': int(model.num_timesteps), 'at': time.strftime('%Y-%m-%dT%H:%M:%S'),
                                                                               'best': sched.state['best']}) + '\n')
        elif sched.stop_kind == 'ppo':
            (run_dir / 'PPO_STOP.json').write_text(json.dumps({'steps': int(model.num_timesteps), 'why': sched.stop, 'at': time.strftime('%Y-%m-%dT%H:%M:%S')}) + '\n')


if __name__ == '__main__':
    main()
