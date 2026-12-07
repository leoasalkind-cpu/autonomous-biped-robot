#!/usr/bin/env python3
"""BlueBot Walk V14 training, one lane = one V13 parent (SIMULATION ONLY).

    .venv/bin/python experiments/walk_v14/v14/train14.py --run <RUN_ID> --name A_straight [--until 5000000]

HANDOFF (as V13): actor + critic + log-std from the lane's parent; observation scaling = the parent's fixed in-env scaling (VecNormalize norm_obs
False); fresh Adam; constant lr; fresh reward normaliser; critic warm-up (actor frozen); step counter 0. Before any optimisation: fork parity
(weights identical; closed-loop rollout reproduces the parent's actions exactly). CHUNKS: --until N trains to N steps, saves a resumable
checkpoint (weights + Adam state + reward normaliser + step counter) and exits; rerunning continues from the latest complete checkpoint.
MONITOR every train.monitor_every steps on DEV seeds: NOMINAL (10 seeds x 2 cover placements x low / normal grips, 15 s, 1.76 kg) + ROBUST
(10 seeds, v7_cad, normal grip, forward kick M1 at 4 gait phases): balance-first score + eligibility vs the unchanged parent on the same
episodes (config14 select); best.json = highest score among eligible; the final checkpoint is kept separately (DONE.json 'final').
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
import common14 as C14  # noqa: E402
import eval14 as E14  # noqa: E402
from stable_baselines3.common.callbacks import BaseCallback  # noqa: E402


def build(cfg, cal, lane, run_dir, n_envs, vec_cls, seed, resume_stem=None):
    import pickle
    from stable_baselines3 import PPO
    from stable_baselines3.common.vec_env import VecNormalize
    from env_v14 import make_env
    P = cfg['train']['ppo']
    cfg_d = C14.cfg_d_for(cfg, lane, cal, training=True, scorer_lane=lane)
    venv = VecNormalize(vec_cls([make_env(cfg_d, i, seed) for i in range(n_envs)]), norm_obs=False, norm_reward=True, gamma=P['gamma'])
    ppo = {'learning_rate': P['lr'], 'clip_range': P['clip'], 'target_kl': P['kl'], 'n_epochs': P['epochs'], 'n_steps': max(1, P['rollout'] // n_envs),
           'batch_size': P['batch'], 'gamma': P['gamma'], 'gae_lambda': P['lambda'], 'ent_coef': 0.0, 'vf_coef': 0.5, 'max_grad_norm': 1.0}
    src = (str(resume_stem) + '.zip') if resume_stem else str(C14.parent_stem(cfg, lane)) + '.zip'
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
    C14.push_state(venv)
    return model, venv, cfg_d, ppo, src


def fork_parity(model, cfg, cal, lane, ticks=300):
    import torch as th
    from stable_baselines3 import PPO
    from env_v14 import V14Env
    ref = PPO.load(str(C14.parent_stem(cfg, lane)) + '.zip', device='cpu')
    a, b = ref.policy.state_dict(), model.policy.state_dict()
    w_diff = max(float((a[k].float() - b[k].float()).abs().max()) if a[k].numel() else 0.0 for k in a)
    env = V14Env(C14.cfg_d_for(cfg, lane, cal, training=False, scorer_lane=lane))
    C14.push_state(env)
    env.set_eval('v7_cad', C14.eval_kg(cfg), 'pi', 0.62)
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


def lane_obj_q(cfg, cal, lane, c, b):
    """objective quality in [0, 1] (c = candidate nominal summary, b = parent's)."""
    if lane == 'A_straight':
        st = 0.4 * (1 - min(1, c['abs_xt_mean_m'] / 0.10)) + 0.3 * (1 - min(1, c['head_absmean_deg'] / 10)) + 0.3 * min(1, c['travel_m'] / max(b['travel_m'], 1e-6))
        ref = cal['reference_clearance']
        qL = min(1.0, c['toe_med_completed_mm_L'] / ref['toe_med_completed_mm_L'])
        qR = min(1.0, c['toe_med_completed_mm_R'] / ref['toe_med_completed_mm_R'])
        cq = (min(qL, qR) * 1.5 + max(qL, qR)) / 2.5                          # the weaker side counts 1.5x
        return 0.5 * st + 0.5 * cq
    return 0.5 * c['weak_toe40'] + 0.5 * min(1.0, c['weak_toe_completed_mm'] / 40.0) - 0.5 * max(0.0, c['drag_share'] - b['drag_share'])


def score_rec(cfg, cal, lane, rows, cand, H_mm=None):
    S = cfg['select']
    nom = lambda nm: E14.summarize(rows, nm, 'nominal')                       # noqa: E731
    rob = lambda nm: E14.summarize(rows, nm, 'robust')                        # noqa: E731
    c, b, cr, br = nom(cand), nom('PARENT'), rob(cand), rob('PARENT')
    bf = 0.4 * c['balance_fail']['rate'] + 0.6 * cr['balance_fail']['rate']
    bal_q = 1.0 - bf
    mov = (c['moving_completion']['k'] + cr['moving_completion']['k']) / max(c['n'] + cr['n'], 1)
    oq = lane_obj_q(cfg, cal, lane, c, b)
    score = S['w_balance'] * bal_q + S['w_moving'] * mov + S['w_objective'] * oq
    why = []
    if c['travel_m'] < S['min_travel_frac'] * b['travel_m'] - 1e-9:
        why.append(f"travel {c['travel_m']:.3f} < {S['min_travel_frac']} x parent {b['travel_m']:.3f}")
    if c['moving_completion']['rate'] < b['moving_completion']['rate'] - S['max_moving_completion_drop'] - 1e-9:
        why.append(f"nominal moving completion {c['moving_completion']['rate']:.2f} < parent {b['moving_completion']['rate']:.2f} - {S['max_moving_completion_drop']}")
    if c['slip_rate'] > S['max_slip_ratio'] * b['slip_rate'] + S['slip_allow_mmps'] + 1e-9:
        why.append(f"slip {c['slip_rate']:.1f} > {S['max_slip_ratio']} x parent {b['slip_rate']:.1f} + {S['slip_allow_mmps']}")
    if lane == 'A_straight':
        if c['abs_xt_mean_m'] > b['abs_xt_mean_m'] + S['A_max_xt_increase_m'] + 1e-9:
            why.append(f"|cross-track| {1000 * c['abs_xt_mean_m']:.0f} mm > parent {1000 * b['abs_xt_mean_m']:.0f} + {1000 * S['A_max_xt_increase_m']:.0f}")
        if c['head_absmean_deg'] > b['head_absmean_deg'] + S['A_max_head_increase_deg'] + 1e-9:
            why.append(f"|heading| {c['head_absmean_deg']:.1f} > parent {b['head_absmean_deg']:.1f} + {S['A_max_head_increase_deg']}")
    else:
        if c['drag_share'] > b['drag_share'] + S['B_max_drag_increase'] + 1e-9:
            why.append(f"toe drag share {c['drag_share']:.2f} > parent {b['drag_share']:.2f} + {S['B_max_drag_increase']}")
    keep = ('n', 'reliable_mm', 'hit_rate', 'n_done', 'travel_m', 'pitch_max_deg', 'pitch_mean_deg', 'toe_med_completed_mm_L', 'toe_med_completed_mm_R', 'weak_toe40', 'abs_xt_mean_m', 'head_absmean_deg',
            'slip_rate', 'drag_share', 'v_ss')
    pack = lambda s: {**{k: s.get(k) for k in keep}, **{k: s[k] for k in ('fall', 'balance_fail', 'balance_stop', 'heading_stop', 'moving_completion', 'stops_by_reason')}}  # noqa: E731
    out_H = None
    if H_mm is not None:
        hr = c['hit_rate'].get(str(int(H_mm)), {'L': 0.0, 'R': 0.0})
        oqH = 0.5 * min(hr['L'], hr['R']) + 0.5 * min(1.0, c['weak_toe_completed_mm'] / H_mm) - 0.5 * max(0.0, c['drag_share'] - b['drag_share'])
        out_H = {'H_mm': H_mm, 'hit_L': hr['L'], 'hit_R': hr['R'], 'obj_q_H': oqH,
                 'stage_score': S['w_balance'] * bal_q + S['w_moving'] * mov + S['w_objective'] * oqH}
    return {'score': score, 'balance_q': bal_q, 'moving': mov, 'obj_q': oq, 'eligible': not why, 'why': why, 'stage': out_H,
            'nominal': pack(c), 'robust': pack(cr), 'parent_nominal': pack(b), 'parent_robust': pack(br)}


class Schedule(BaseCallback):
    def __init__(self, cfg, cal, cal_path, lane, run_dir, until, budget, workers, every, n_seeds, state=None):
        super().__init__()
        self.cfg, self.cal, self.cal_path, self.lane, self.dir = cfg, cal, str(cal_path), lane, Path(run_dir)
        self.until, self.budget, self.workers, self.every, self.n_seeds = int(until), int(budget), workers, int(every), int(n_seeds)
        self.pool, self.base_rows, self.health, self.stop, self.stop_kind = None, None, None, None, None
        self.state = state or {'checkpoints': [], 'best': None, 'resumes': []}
        self.cur = cfg['lanes'][lane]['v14'].get('curriculum')
        if self.cur and 'curriculum' not in self.state:
            self.state['curriculum'] = {'idx': 0, 'H_mm': self.cur['milestones_mm'][0], 'stage_start': 0, 'direct75': False, 'stage_best': None, 'milestones': []}

    def H(self):
        return self.state['curriculum']['H_mm'] if self.cur else None

    def push_H(self):
        if self.cur:
            self.training_env.env_method('set_clear_target', self.H() / 1000.0)
            print(f'[V14 {self.lane}] clearance target now {self.H()} mm', flush=True)

    def _on_training_start(self):
        (self.dir / 'checkpoints').mkdir(parents=True, exist_ok=True)
        self.push_H()
        new = not (self.dir / 'episodes_train.csv').exists()
        self.ep_f = open(self.dir / 'episodes_train.csv', 'a', newline='')
        self.ep_w = csv.writer(self.ep_f)
        self.cols = ['mu', 'stopped', 'stop', 'travel_m', 'r_total', 'r_walk', 'r14_bal_stop', 'r14_pen_pitch', 'r14_pen_sustain', 'r14_pen_rate', 'r14_pen_impact',
                     'r14_pen_still', 'r14_pay_clear_ref', 'r14_pay_weak_clear', 'r13_pay_clear_bonus', 'r13_pen_drag', 'r13_pen_slip', 'r13_pen_abs_xt', 'r13_pen_still',
                     'r11_pen_clear', 'r11_pen_straight', 'pitch_max_deg', 'pitch_above_free_s', 'abs_xt_mean_m', 'n_kicks', 'ret_success']
        if new:
            self.ep_w.writerow(['steps'] + self.cols)
        self.next_ck = (int(self.num_timesteps) // self.every + 1) * self.every
        if self.every >= 10 ** 12:
            return
        if not self.state['checkpoints']:
            self._record(self.evaluate_checkpoint(None))
            self._write()

    def _tasks(self, pols):
        cfg = self.cfg
        s = E14.seeds(cfg, 'DEV', self.n_seeds)
        T = E14.tasks(pols, E14.GRIPS, s, 15.0, cfg, set_name='nominal', cal=self.cal_path)
        T += E14.tasks(pols, ('normal',), s, 15.0, cfg, placements=[('v7_cad', C14.eval_kg(cfg))], pushes=E14.robust_conditions(cfg, self.cal, 'monitor'),
                       set_name='robust', cal=self.cal_path)
        return T

    def evaluate_checkpoint(self, stem):
        if self.pool is None:
            self.pool = E14.pool(self.workers)
        pz = str(C14.parent_stem(self.cfg, self.lane)) + '.zip'
        bf = self.dir / 'monitor_parent_rows.json'
        if self.base_rows is None:
            if bf.exists():
                self.base_rows = json.loads(bf.read_text())
            else:
                self.base_rows = [{k: v for k, v in r.items() if k not in ('pitch_trace', 'track')} for r in E14.evaluate(self._tasks({'PARENT': (pz, self.lane)}), self.pool)]
                bf.write_text(json.dumps(self.base_rows, default=float) + '\n')
        rows = list(self.base_rows)
        cand = 'PARENT'
        if stem is not None:
            rows += [{k: v for k, v in r.items() if k not in ('pitch_trace', 'track')} for r in E14.evaluate(self._tasks({'CAND': (f'{stem}.zip', self.lane)}), self.pool)]
            cand = 'CAND'
        rec = {'checkpoint': 'checkpoint_0k' if stem is None else Path(stem).name, 'steps': 0 if stem is None else int(self.num_timesteps)}
        rec.update(score_rec(self.cfg, self.cal, self.lane, rows, cand, self.H()))
        rec['train_target_mm'] = self.H()
        rec['reliable_mm'] = rec['nominal']['reliable_mm']
        rec['verdict'] = 'ELIGIBLE' if rec['eligible'] else 'NOT_ELIGIBLE'
        return rec

    def _save(self):
        n = int(self.num_timesteps)
        stem = self.dir / 'checkpoints' / f'checkpoint_{n // 1000}k'
        self.model.save(str(stem) + '.zip', exclude=['train'])
        self.training_env.save(str(stem) + '_vecnormalize.pkl')
        Path(str(stem) + '_config.json').write_text((Path(str(C14.parent_stem(self.cfg, self.lane)) + '_config.json')).read_text())
        Path(str(stem) + '_v14.json').write_text(json.dumps({'lane': self.lane, 'parent': self.cfg['lanes'][self.lane]['label'], 'steps': n, 'swing_lift_mm': 0.0,
                                                             'mass_kg': self.cfg['robot']['mass_kg'], 'train_target_mm': self.H()}, indent=1) + '\n')
        return stem

    def _record(self, rec):
        self.state['checkpoints'].append(rec)
        N, R = rec['nominal'], rec['robust']
        print(f"[V14 {self.lane} {rec['checkpoint']} {time.strftime('%H:%M:%S')}] {rec['verdict']} | target {rec.get('train_target_mm')} mm reliable {rec.get('reliable_mm')} mm | score {rec['score']:.3f} (balance_q {rec['balance_q']:.3f} moving "
              f"{rec['moving']:.2f} obj {rec['obj_q']:.3f}) | nominal: bal-fail {N['balance_fail']['k']}/{N['n']} falls {N['fall']['k']} travel {N['travel_m']:.3f} "
              f"pitch max {N['pitch_max_deg']:.1f} toe L/R {N['toe_med_completed_mm_L']:.0f}/{N['toe_med_completed_mm_R']:.0f} |xt| {1000 * N['abs_xt_mean_m']:.0f}mm | "
              f"robust: bal-fail {R['balance_fail']['k']}/{R['n']} (parent {rec['parent_robust']['balance_fail']['k']}/{rec['parent_robust']['n']})"
              + (f" | {'; '.join(rec['why'])}" if rec['why'] else ''), flush=True)
        if rec['steps'] > 0:
            lf = self.dir / 'checkpoints' / f"{rec['checkpoint']}_v14.json"
            if lf.exists():
                L = json.loads(lf.read_text())
                L.update({'measured_reliable_mm': rec['reliable_mm'], 'measured_hit_rate_nominal_DEV': rec['nominal']['hit_rate'], 'measured_on': 'DEV nominal monitor',
                          'label': f"trained toward {rec['train_target_mm']} mm | reliably clears {rec['reliable_mm']} mm" if self.cur else None, 'score': rec['score'],
                          'verdict': rec['verdict']})
                lf.write_text(json.dumps(L, indent=1, default=float) + '\n')
        if self.cur and rec['steps'] > 0:
            self.curriculum(rec)
        if rec['verdict'] == 'ELIGIBLE' and rec['steps'] > 0:
            best = self.state['best']
            if best is None or rec['score'] > best['score']:
                self.state['best'] = {'checkpoint': rec['checkpoint'], 'score': rec['score'], 'steps': rec['steps']}
                (self.dir / 'best.json').write_text(json.dumps(self.state['best'], indent=1) + '\n')

    # ------------------------------------------------------------------ Lane B curriculum
    def curriculum(self, rec):
        C = self.state['curriculum']
        sb = C['stage_best']
        key = lambda r: (r['verdict'] == 'ELIGIBLE', r['stage']['stage_score'])     # noqa: E731
        if sb is None or key(rec) > (sb['eligible'], sb['stage_score']):
            C['stage_best'] = {'checkpoint': rec['checkpoint'], 'steps': rec['steps'], 'eligible': rec['verdict'] == 'ELIGIBLE', 'stage_score': rec['stage']['stage_score']}
        crit = self.cur['criterion_hit_rate']
        st = rec['stage']
        grad = rec['verdict'] == 'ELIGIBLE' and st['hit_L'] >= crit and st['hit_R'] >= crit and min(rec['nominal']['n_done'].values()) >= self.cur['min_completed_steps_per_foot']
        reserve = (not C['direct75']) and rec['steps'] >= self.cur['direct_75_from_steps'] and C['H_mm'] < self.cur['milestones_mm'][-1]
        if grad and C['H_mm'] == self.cur['milestones_mm'][-1] and C.get('top_graduated'):
            return                                             # 75 mm already graduated and saved: keep training, no repeated saves
        if grad or reserve:
            if grad and C['H_mm'] == self.cur['milestones_mm'][-1]:
                C['top_graduated'] = True
            self.finish_stage('graduated' if grad else 'reserve: direct 75 mm attempt starts (stage did not graduate)')
            if reserve:
                C['H_mm'], C['direct75'] = self.cur['milestones_mm'][-1], True
                C['idx'] = len(self.cur['milestones_mm']) - 1
            elif C['idx'] + 1 < len(self.cur['milestones_mm']):
                C['idx'] += 1
                C['H_mm'] = self.cur['milestones_mm'][C['idx']]
            else:
                C['H_mm'] = self.cur['milestones_mm'][-1]       # top milestone graduated: keep training at 75 mm
            C['stage_start'], C['stage_best'] = rec['steps'], None
            self.push_H()

    def finish_stage(self, why):
        """copy the stage's best walker to milestones/<H>mm (permanent), with its exact step and metrics; render its side-view replay (background)."""
        import shutil
        import subprocess
        C = self.state['curriculum']
        sb = C['stage_best']
        if sb is None:
            return
        H = C['H_mm']
        tag = f'{H}mm' + ('_direct' if C['direct75'] else '')
        d = self.dir / 'milestones' / tag
        if (d / 'milestone.json').exists():
            d = self.dir / 'milestones' / f"{tag}_{sb['checkpoint']}"
        d.mkdir(parents=True, exist_ok=True)
        src = self.dir / 'checkpoints' / sb['checkpoint']
        for suf in ('.zip', '_vecnormalize.pkl', '_config.json', '_v14.json'):
            if Path(str(src) + suf).exists():
                shutil.copy2(str(src) + suf, d / (sb['checkpoint'] + suf))
        rec = next(r for r in self.state['checkpoints'] if r['checkpoint'] == sb['checkpoint'])
        m = {'lane': self.lane, 'train_target_mm': H, 'stage': why, 'stage_steps': [C['stage_start'], int(self.num_timesteps)], 'best_checkpoint': sb['checkpoint'],
             'best_steps': sb['steps'], 'eligible': sb['eligible'], 'measured_reliable_mm': rec['reliable_mm'], 'label': f"trained toward {H} mm | reliably clears {rec['reliable_mm']} mm",
             'metrics_DEV': {k: rec[k] for k in ('score', 'balance_q', 'moving', 'obj_q', 'stage', 'nominal', 'robust', 'why')}, 'saved': time.strftime('%Y-%m-%dT%H:%M:%S'),
             'checkpoint_files': sorted(p.name for p in d.iterdir())}
        (d / 'milestone.json').write_text(json.dumps(m, indent=1, default=float) + '\n')
        C['milestones'].append({'dir': str(d.relative_to(self.dir)), 'H_mm': H, 'checkpoint': sb['checkpoint'], 'steps': sb['steps'], 'reliable_mm': rec['reliable_mm'], 'why': why})
        print(f"[V14 {self.lane}] MILESTONE {H} mm ({why}): best {sb['checkpoint']} -> {d.relative_to(C14.PKG)}; reliable {rec['reliable_mm']} mm", flush=True)
        self._write()
        try:
            subprocess.Popen([sys.executable, str(Path(__file__).resolve().parent / 'milestone_video14.py'), '--dir', str(d)], cwd=C14.PKG,
                             stdout=open(d / 'video.log', 'w'), stderr=subprocess.STDOUT, start_new_session=True,
                             env=dict(os.environ, PYTHONDONTWRITEBYTECODE='1'))
        except Exception as ex:                               # noqa: BLE001
            print(f'[V14 {self.lane}] milestone video not started: {ex}', flush=True)

    def _write(self):
        self.state.update({'stopped': self.stop, 'stop_kind': self.stop_kind, 'steps': int(self.num_timesteps), 'updated': time.time()})
        (self.dir / 'v14_state.json').write_text(json.dumps(self.state, indent=1, default=float) + '\n')
        with open(self.dir / 'monitor.csv', 'w', newline='') as fh:
            w = csv.writer(fh)
            w.writerow(['checkpoint', 'steps', 'train_target_mm', 'reliable_mm', 'verdict', 'score', 'balance_q', 'moving', 'obj_q', 'nom_balance_fail', 'nom_falls', 'rob_balance_fail', 'rob_n',
                        'nom_travel_m', 'nom_pitch_max', 'toe_L', 'toe_R', 'abs_xt_mm', 'why'])
            for r in self.state['checkpoints']:
                N, R = r['nominal'], r['robust']
                w.writerow([r['checkpoint'], r['steps'], r.get('train_target_mm'), r.get('reliable_mm'), r['verdict'], round(r['score'], 4), round(r['balance_q'], 4), round(r['moving'], 3), round(r['obj_q'], 4),
                            N['balance_fail']['k'], N['fall']['k'], R['balance_fail']['k'], R['n'], round(N['travel_m'], 3), round(N['pitch_max_deg'], 2),
                            round(N['toe_med_completed_mm_L'], 1), round(N['toe_med_completed_mm_R'], 1), round(1000 * N['abs_xt_mean_m'], 1), '; '.join(r['why'])])

    def _on_step(self):
        if self.health is not None and self.health.reason and not self.stop:
            self.stop, self.stop_kind = self.health.reason, 'ppo'
        for info in self.locals.get('infos', []):
            v = info.get('v9')
            if v:
                v = dict(v, n_kicks=len(v.get('kicks') or []))
                self.ep_w.writerow([int(self.num_timesteps)] + [(round(v[k], 4) if isinstance(v.get(k), float) else v.get(k, '')) for k in self.cols])
                for k in ('stopped', 'travel_m', 'r_total', 'pitch_max_deg', 'r14_bal_stop'):
                    x = v.get(k, float('nan'))
                    if isinstance(x, (int, float)) and np.isfinite(x):
                        self.logger.record_mean(f'v14_ep/{k}', float(x))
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
            if self.cur and self.until >= self.budget and self.state['curriculum']['stage_best']:
                self.finish_stage('budget end (stage in progress)')
            self.stop = f'{"budget" if self.until >= self.budget else "chunk"} {self.until // 1000}k reached'
            self.stop_kind = 'budget' if self.until >= self.budget else 'chunk'
        if self.stop:
            print(f'[V14 {self.lane}] STOPPING ({self.stop_kind}): {self.stop}', flush=True)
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
        if ok and all(Path(str(stem) + s).exists() for s in ('_vecnormalize.pkl', '_config.json', '_v14.json')):
            return stem
        print(f'[V14 {run_dir.name}] skipping incomplete {z.name}', flush=True)
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--run', required=True)
    ap.add_argument('--name', required=True, choices=C14.LANES)
    ap.add_argument('--until', type=int)
    ap.add_argument('--budget', type=int)
    ap.add_argument('--monitor-every', type=int)
    ap.add_argument('--monitor-seeds', type=int)
    ap.add_argument('--n-envs', type=int)
    ap.add_argument('--workers', type=int)
    ap.add_argument('--no-monitor', action='store_true', help='benchmark only')
    a = ap.parse_args()
    root = C14.RUNS / a.run
    cfg_path = root / 'config_used.json'
    if not cfg_path.exists():
        raise SystemExit(f'{root}: no frozen config (the supervisor freezes config14.json + calibration first)')
    cfg = C14.load_config(cfg_path)
    cal_path = root / 'calibration.json'
    cal = json.loads(cal_path.read_text())
    lane = a.name
    T = cfg['train']
    budget = a.budget or json.loads((root / 'budget.json').read_text())['steps']
    until = min(a.until or budget, budget)
    run_dir = root / lane
    if (run_dir / 'DONE.json').exists():
        print(f'[V14 {lane}] DONE.json present - complete, skipped', flush=True)
        return
    pz = str(C14.parent_stem(cfg, lane)) + '.zip'
    lin = {'lane': lane, 'parent': cfg['lanes'][lane]['label'], 'init': cfg['lanes'][lane]['parent_stem'] + '.zip', 'init_sha256': C14.sha(pz), 'budget_steps': budget,
           'seed': T['seed'], 'config_sha256': C14.sha(cfg_path), 'calibration_sha256': C14.sha(cal_path), 'handoff': cfg['handoff'],
           'observation_normalisation': "none in VecNormalize (norm_obs False); the parent's fixed in-env observation scaling from its own _config.json"}
    if lin['init_sha256'] != cfg['lanes'][lane]['zip_sha256']:
        raise SystemExit(f"parent sha256 {lin['init_sha256']} != frozen {cfg['lanes'][lane]['zip_sha256']}")
    lf = run_dir / 'lineage.json'
    if lf.exists():
        old = json.loads(lf.read_text())
        bad = [k for k in ('init_sha256', 'budget_steps', 'config_sha256', 'calibration_sha256') if old.get(k) != lin.get(k)]
        if bad:
            raise SystemExit(f'[V14 {lane}] RESUME REFUSED: lineage changed {bad}')
    resume = latest_complete(run_dir) if run_dir.exists() else None
    from stable_baselines3.common.vec_env import SubprocVecEnv
    import importlib.util
    run_dir.mkdir(parents=True, exist_ok=True)
    if not lf.exists():
        lin['created'] = time.strftime('%Y-%m-%dT%H:%M:%S')
        lf.write_text(json.dumps(lin, indent=1, default=float) + '\n')
        (run_dir / 'reward_block.json').write_text(json.dumps(C14.block(cfg, lane, cal), indent=1, default=float) + '\n')
    stamp = time.strftime('%Y%m%d_%H%M%S')
    state = None
    if resume:
        sf = run_dir / 'v14_state.json'
        state = json.loads(sf.read_text()) if sf.exists() else None
    n_resume = int(re.findall(r'(\d+)k', resume.name)[-1]) * 1000 if resume else 0
    if resume and n_resume >= until:
        print(f'[V14 {lane}] already at {n_resume:,} >= {until:,} steps', flush=True)
        if until >= budget:
            (run_dir / 'DONE.json').write_text(json.dumps({'lane': lane, 'steps': n_resume, 'best': (state or {}).get('best'), 'final': resume.name, 'finished': stamp}, indent=1) + '\n')
        else:
            (run_dir / f'CHUNK_{until // 1000}k.json').write_text(json.dumps({'steps': n_resume, 'at': stamp}) + '\n')
        return
    seed = T['seed'] + (n_resume // 1000 if resume else 0)
    model, venv, cfg_d, ppo, src = build(cfg, cal, lane, run_dir, a.n_envs or T['n_envs'], SubprocVecEnv, seed, resume_stem=resume)
    if resume and state:
        n_ck = int(model.num_timesteps)
        state['checkpoints'] = [c for c in state['checkpoints'] if c['steps'] <= n_ck]
        if state.get('best') and state['best']['steps'] > n_ck:
            state['best'] = None
        state.setdefault('resumes', []).append({'from': resume.name, 'steps': n_ck, 'at': stamp})
    if not resume:
        par = fork_parity(model, cfg, cal, lane)
        print(f'[V14 {lane}] fork parity vs parent: {json.dumps(par)}', flush=True)
        L = json.loads(lf.read_text())
        L.setdefault('fork_parity', []).append({**par, 'at': stamp})
        lf.write_text(json.dumps(L, indent=1, default=float) + '\n')
        if not par['ok']:
            raise SystemExit(f'[V14 {lane}] FORK PARITY FAILED - nothing trained')
    (run_dir / f'run_info_{stamp}.json').write_text(json.dumps({'lane': lane, 'loaded_from': src, 'resumed': bool(resume), 'ppo': ppo, 'argv': sys.argv, 'pid': os.getpid(),
                                                                'until': until, 'budget': budget, 'env_seed': seed, 'simulation_only': True}, indent=1, default=str) + '\n')
    spec = importlib.util.spec_from_file_location('v4_train', C14.PKG / 'repo' / 'scripts' / 'v4_train.py')
    v4 = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(v4)
    cur = cfg['lanes'][lane]['v14'].get('curriculum')
    every = 10 ** 12 if a.no_monitor else (a.monitor_every or (cur['monitor_every'] if cur else T['monitor_every']))
    sched = Schedule(cfg, cal, cal_path, lane, run_dir, until, budget, a.workers or T['workers'], every, a.monitor_seeds or T['monitor_seeds'], state=state)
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
    print(f"[V14 {lane}] {time.strftime('%Y-%m-%d %H:%M:%S')} parent {cfg['lanes'][lane]['label']} | "
          f"{'RESUME from ' + resume.name if resume else 'HANDOFF from parent'} | steps {n0:,} -> {until:,} (budget {budget:,})", flush=True)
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
        print(f'[V14 {lane}] {int(model.num_timesteps):,} steps, {(time.time() - t0) / 3600:.2f} h this session, {rate:.0f} steps/s', flush=True)
        if a.no_monitor:
            (run_dir / 'BENCH.json').write_text(json.dumps({'steps': int(model.num_timesteps) - n0, 'seconds': time.time() - t0, 'steps_per_s': rate}) + '\n')
        elif sched.stop_kind in ('budget', 'ppo') or int(model.num_timesteps) >= budget:
            fin = latest_complete(run_dir)
            done = {'lane': lane, 'stopped': sched.stop, 'stop_kind': sched.stop_kind, 'steps': int(model.num_timesteps), 'budget': budget, 'best': sched.state['best'],
                    'final': fin.name if fin else None, 'finished': time.strftime('%Y-%m-%dT%H:%M:%S')}
            (run_dir / 'DONE.json').write_text(json.dumps(done, indent=1, default=float) + '\n')
            print(f'[V14 {lane}] DONE {json.dumps(done, default=float)}', flush=True)
        elif sched.stop_kind == 'chunk':
            (run_dir / f'CHUNK_{until // 1000}k.json').write_text(json.dumps({'steps': int(model.num_timesteps), 'at': time.strftime('%Y-%m-%dT%H:%M:%S')}) + '\n')


if __name__ == '__main__':
    main()
