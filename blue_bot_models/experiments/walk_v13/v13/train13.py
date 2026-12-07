#!/usr/bin/env python3
"""BlueBot Walk V13 training, one run = one parent x one objective (SIMULATION ONLY).

    .venv/bin/python experiments/walk_v13/v13/train13.py --run <RUN_ID> --name AL_width [--until 2000000]

HANDOFF (identical for every run): actor + critic + log-std from the named parent; observation scaling = the parent's fixed in-env scaling
(VecNormalize norm_obs False, exactly as the parent trained); fresh Adam; constant lr; fresh reward normaliser; critic warm-up (actor frozen);
step counter 0; same training seed for every run. Before any optimisation: fork parity (weights identical; closed-loop rollout reproduces the
parent's actions exactly). CHUNKS: --until N trains to N steps, saves a resumable checkpoint (weights + Adam state + reward normaliser + step
counter) and exits; rerunning continues from the latest complete checkpoint (no repeated warm-up; environment seeds offset by the step count).
MONITOR every train.monitor_every steps on DEV seeds (10 seeds x 2 placements x low / normal grips, 10 s; the speed objective at 0.025 and
0.065 m/s): objective score + eligibility vs the unchanged parent on the same episodes; best.json = highest objective score among eligible.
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
import common13 as C13  # noqa: E402
import eval13 as E13  # noqa: E402
from stable_baselines3.common.callbacks import BaseCallback  # noqa: E402


def build(cfg, cal, parent, objective, run_dir, n_envs, vec_cls, seed, resume_stem=None):
    import pickle
    from stable_baselines3 import PPO
    from stable_baselines3.common.vec_env import VecNormalize
    from env_v13 import make_env
    P = cfg['train']['ppo']
    cfg_d = C13.cfg_d_for(cfg, parent, objective, cal)
    venv = VecNormalize(vec_cls([make_env(cfg_d, i, seed) for i in range(n_envs)]), norm_obs=False, norm_reward=True, gamma=P['gamma'])
    ppo = {'learning_rate': P['lr'], 'clip_range': P['clip'], 'target_kl': P['kl'], 'n_epochs': P['epochs'], 'n_steps': max(1, P['rollout'] // n_envs),
           'batch_size': P['batch'], 'gamma': P['gamma'], 'gae_lambda': P['lambda'], 'ent_coef': 0.0, 'vf_coef': 0.5, 'max_grad_norm': 1.0}
    src = (str(resume_stem) + '.zip') if resume_stem else str(C13.parent_stem(cfg, parent)) + '.zip'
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
    C13.push_state(venv)
    return model, venv, cfg_d, ppo, src


def fork_parity(model, cfg_d, cfg, parent, ticks=300):
    import torch as th
    from stable_baselines3 import PPO
    from env_v13 import V13Env
    ref = PPO.load(str(C13.parent_stem(cfg, parent)) + '.zip', device='cpu')
    a, b = ref.policy.state_dict(), model.policy.state_dict()
    w_diff = max(float((a[k].float() - b[k].float()).abs().max()) if a[k].numel() else 0.0 for k in a)
    env = V13Env(cfg_d)
    C13.push_state(env)
    env.set_eval('v7_cad', C13.EVAL_KG, 'pi', 0.62)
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


class Schedule(BaseCallback):
    def __init__(self, cfg, name, run_dir, until, budget, workers, every, n_seeds, state=None):
        super().__init__()
        self.cfg, self.name, self.dir = cfg, name, Path(run_dir)
        self.par, self.obj = C13.split(name)
        self.until, self.budget, self.workers, self.every, self.n_seeds = int(until), int(budget), workers, int(every), int(n_seeds)
        self.pool, self.base_rows, self.health, self.stop, self.stop_kind = None, None, None, None, None
        self.state = state or {'checkpoints': [], 'best': None, 'resumes': []}
        self.grips = tuple(cfg['eval']['rank_grips'])
        self.cmds = [0.025, 0.065] if self.obj == 'speed' else [0.025]
        self.ladder_pushed = None

    # -- speed ladder (speed objective only)
    def ladder(self):
        S = self.cfg['objectives']['speed']['changes']['speed13']
        k = min(len(S['ladder_cmd_mps']), 1 + int(self.num_timesteps) // int(S['ladder_every_steps']))
        return S['ladder_cmd_mps'][:k], S['include_original_p']

    def push(self):
        if self.obj != 'speed':
            return
        lad, p = self.ladder()
        if lad != self.ladder_pushed:
            self.training_env.env_method('set_speed_ladder', lad, p)
            self.ladder_pushed = lad
            print(f'[V13 {self.name}] speed ladder now {lad} (original 0.025 with p {p})', flush=True)

    def _on_training_start(self):
        (self.dir / 'checkpoints').mkdir(parents=True, exist_ok=True)
        self.push()
        new = not (self.dir / 'episodes_train.csv').exists()
        self.ep_f = open(self.dir / 'episodes_train.csv', 'a', newline='')
        self.ep_w = csv.writer(self.ep_f)
        self.cols = ['band', 'mu', 'cmd_v', 'stopped', 'stop', 'travel_m', 'r_total', 'r_walk', 'r11_pen_clear', 'r11_pen_straight', 'r11_pen_width', 'r11_pen_lean',
                     'r12_pen_cm', 'r11_pen_stop_charge', 'r13_pay_speed', 'r13_pay_clear_bonus', 'r13_pay_step', 'r13_pen_slip', 'r13_pen_drag', 'r13_pen_splay',
                     'r13_pen_transfer', 'r13_pen_abs_xt', 'r13_pen_still', 'r13_pen_sym', 'r13_pen_impact', 'xt_final_m', 'slide9_mm', 'abs_xt_mean_m', 'ret_success']
        if new:
            self.ep_w.writerow(['steps'] + self.cols)
        self.next_ck = (int(self.num_timesteps) // self.every + 1) * self.every
        if self.every >= 10 ** 12:
            return
        if not self.state['checkpoints']:
            self._record(self.evaluate_checkpoint(None))
            self._write()

    def evaluate_checkpoint(self, stem):
        if self.pool is None:
            self.pool = E13.pool(self.workers)
        s = E13.seeds(self.cfg, 'DEV', self.n_seeds)
        pz = str(C13.parent_stem(self.cfg, self.par)) + '.zip'
        bf = self.dir / 'monitor_parent_rows.json'
        if self.base_rows is None:
            if bf.exists():
                self.base_rows = json.loads(bf.read_text())
            else:
                self.base_rows = E13.evaluate({'PARENT': (pz, self.par)}, self.grips, s, self.pool, 10.0, self.cmds, self.cfg)
                bf.write_text(json.dumps(self.base_rows, default=float) + '\n')
        rows = list(self.base_rows)
        if stem is not None:
            rows += E13.evaluate({'CAND': (f'{stem}.zip', self.par)}, self.grips, s, self.pool, 10.0, self.cmds, self.cfg)
        cand = 'PARENT' if stem is None else 'CAND'
        rec = {'checkpoint': 'checkpoint_0k' if stem is None else Path(stem).name, 'steps': 0 if stem is None else int(self.num_timesteps)}
        S = self.cfg['select']
        eligible, why, scores = True, [], []
        for g in self.grips:
            R = [r for r in rows if r['grip'] == g]
            c, b = E13.summarize(R, cand, 0.025), E13.summarize(R, 'PARENT', 0.025)
            if self.obj == 'speed':
                c['speed_q'], b['speed_q'] = E13.speed_q(R, cand, self.cmds), E13.speed_q(R, 'PARENT', self.cmds)
            rec[g] = {'cand': {k: v for k, v in c.items() if k != 'stop_list'}, 'parent': {k: v for k, v in b.items() if k != 'stop_list'}}
            sc = E13.obj_score(self.obj, c, b)
            rec[g]['obj_score'], rec[g]['obj_score_parent'] = sc, E13.obj_score(self.obj, b, b)
            scores.append(sc)
            sa = [r for r in R if r['name'] == cand]
            sb = [r for r in R if r['name'] == 'PARENT']
            st_c, st_b = float(np.mean([r['stopped'] for r in sa])), float(np.mean([r['stopped'] for r in sb]))
            if st_c > st_b + S['max_stop_increase'] + 1e-9:
                eligible = False
                why.append(f'{g} stops {st_c:.2f} > parent {st_b:.2f} + {S["max_stop_increase"]}')
            if c['travel_m'] < S['min_travel_frac'] * b['travel_m'] - 1e-9:
                eligible = False
                why.append(f"{g} travel {c['travel_m']:.3f} < {S['min_travel_frac']} x parent {b['travel_m']:.3f}")
            if c['slip_rate'] > S['max_slip_ratio'] * b['slip_rate'] + S['slip_allow_mmps'] + 1e-9:
                eligible = False
                why.append(f"{g} slip {c['slip_rate']:.1f} > {S['max_slip_ratio']} x parent {b['slip_rate']:.1f} + {S['slip_allow_mmps']}")
        rec['score'] = float(np.mean(scores))
        rec['score_parent'] = float(np.mean([rec[g]['obj_score_parent'] for g in self.grips]))
        rec['verdict'] = 'ELIGIBLE' if eligible else 'NOT_ELIGIBLE'
        rec['why'] = why
        return rec

    def _save(self):
        n = int(self.num_timesteps)
        stem = self.dir / 'checkpoints' / f'checkpoint_{n // 1000}k'
        self.model.save(str(stem) + '.zip', exclude=['train'])
        self.training_env.save(str(stem) + '_vecnormalize.pkl')
        Path(str(stem) + '_config.json').write_text((Path(str(C13.parent_stem(self.cfg, self.par)) + '_config.json')).read_text())
        Path(str(stem) + '_v13.json').write_text(json.dumps({'run': self.name, 'parent': self.par, 'objective': self.obj, 'steps': n, 'swing_lift_mm': 0.0,
                                                             'speed_ladder': self.ladder()[0] if self.obj == 'speed' else None}, indent=1) + '\n')
        return stem

    def _record(self, rec):
        self.state['checkpoints'].append(rec)
        sub = lambda g: rec[g]['cand']  # noqa: E731
        txt = ' | '.join(f"{g}: obj {rec[g]['obj_score']:.3f} (par {rec[g]['obj_score_parent']:.3f}) travel {sub(g)['travel_m']:.3f} stops {sub(g)['stopped']:.2f} "
                         f"toe med L/R {sub(g)['toe_med_mm_L']:.0f}/{sub(g)['toe_med_mm_R']:.0f} toe40 {sub(g)['weak_toe40']:.2f} gap {sub(g)['gap_weak_mm']:.1f} "
                         f"absxt {1000 * sub(g)['abs_xt_mean_m']:.0f}mm align13 {sub(g).get('align13', float('nan')):.3f} slip {sub(g)['slip_rate']:.1f} v_ss {sub(g)['v_ss']:.3f}"
                         for g in self.grips)
        print(f"[V13 {self.name} {rec['checkpoint']} {time.strftime('%H:%M:%S')}] {rec['verdict']} | obj {rec['score']:.3f} (parent {rec['score_parent']:.3f}) | {txt}"
              + (f" | {'; '.join(rec['why'])}" if rec['why'] else ''), flush=True)
        if rec['verdict'] == 'ELIGIBLE':
            best = self.state['best']
            if best is None or rec['score'] > best['score']:
                self.state['best'] = {'checkpoint': rec['checkpoint'], 'score': rec['score'], 'steps': rec['steps']}
                (self.dir / 'best.json').write_text(json.dumps(self.state['best'], indent=1) + '\n')

    def _write(self):
        self.state.update({'stopped': self.stop, 'stop_kind': self.stop_kind, 'steps': int(self.num_timesteps), 'updated': time.time()})
        (self.dir / 'v13_state.json').write_text(json.dumps(self.state, indent=1, default=float) + '\n')
        sub = ['travel_m', 'stopped', 'v_ss', 'slip_rate', 'toe_med_mm_L', 'toe_med_mm_R', 'weak_toe40', 'gap_weak_mm', 'gap_asym', 'abs_xt_mean_m', 'head_absmean_deg',
               'align13', 'lean_absdev_deg', 'cm_lean_absmean_deg', 'width_ratio_L', 'width_ratio_R', 'score12']
        with open(self.dir / 'monitor.csv', 'w', newline='') as fh:
            w = csv.writer(fh)
            w.writerow(['checkpoint', 'steps', 'verdict', 'obj_score', 'obj_score_parent'] + [f'{g}_{k}' for g in self.grips for k in sub])
            for r in self.state['checkpoints']:
                w.writerow([r['checkpoint'], r['steps'], r['verdict'], r['score'], r['score_parent']] + [r[g]['cand'].get(k) for g in self.grips for k in sub])

    def _on_rollout_start(self):
        self.push()

    def _on_step(self):
        if self.health is not None and self.health.reason and not self.stop:
            self.stop, self.stop_kind = self.health.reason, 'ppo'
        for info in self.locals.get('infos', []):
            v = info.get('v9')
            if v:
                self.ep_w.writerow([int(self.num_timesteps)] + [(round(v[k], 4) if isinstance(v.get(k), float) else v.get(k, '')) for k in self.cols])
                for k in ('stopped', 'travel_m', 'r_total', 'r13_pay_speed', 'r13_pay_step', 'r13_pay_clear_bonus', 'abs_xt_mean_m'):
                    x = v.get(k, float('nan'))
                    if isinstance(x, (int, float)) and np.isfinite(x):
                        self.logger.record_mean(f'v13_ep/{k}', float(x))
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
            self.stop = f'{"budget" if self.until >= self.budget else "chunk"} {self.until // 1000}k reached'
            self.stop_kind = 'budget' if self.until >= self.budget else 'chunk'
        if self.stop:
            print(f'[V13 {self.name}] STOPPING ({self.stop_kind}): {self.stop}', flush=True)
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
        if ok and all(Path(str(stem) + s).exists() for s in ('_vecnormalize.pkl', '_config.json', '_v13.json')):
            return stem
        print(f'[V13 {run_dir.name}] skipping incomplete {z.name}', flush=True)
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--run', required=True)
    ap.add_argument('--name', required=True, choices=C13.RUN_NAMES)
    ap.add_argument('--until', type=int, help='train to this many steps (a chunk), then save and exit')
    ap.add_argument('--budget', type=int)
    ap.add_argument('--monitor-every', type=int)
    ap.add_argument('--monitor-seeds', type=int)
    ap.add_argument('--n-envs', type=int)
    ap.add_argument('--workers', type=int)
    ap.add_argument('--no-monitor', action='store_true', help='benchmark only')
    a = ap.parse_args()
    root = C13.RUNS / a.run
    cfg_path = root / 'config_used.json'
    if not cfg_path.exists():
        raise SystemExit(f'{root}: no frozen config (run_v13.sh freezes config13.json + calibration first)')
    cfg = C13.load_config(cfg_path)
    cal = json.loads((root / 'calibration.json').read_text())
    parent, obj = C13.split(a.name)
    T = cfg['train']
    budget = a.budget or json.loads((root / 'budget.json').read_text())['steps']
    until = min(a.until or budget, budget)
    run_dir = root / a.name
    if (run_dir / 'DONE.json').exists():
        print(f'[V13 {a.name}] DONE.json present - complete, skipped', flush=True)
        return
    pz = str(C13.parent_stem(cfg, parent)) + '.zip'
    lin = {'run': a.name, 'parent': parent, 'objective': obj, 'init': cfg['parents'][parent]['stem'] + '.zip', 'init_sha256': C13.sha(pz), 'budget_steps': budget,
           'seed': T['seed'], 'config_sha256': C13.sha(cfg_path), 'calibration_sha256': C13.sha(root / 'calibration.json'), 'handoff': cfg['handoff'],
           'observation_normalisation': 'none in VecNormalize (norm_obs False); the parent\'s fixed in-env observation scaling from its own _config.json'}
    if lin['init_sha256'] != cfg['parents'][parent]['zip_sha256']:
        raise SystemExit(f"parent sha256 {lin['init_sha256']} != frozen {cfg['parents'][parent]['zip_sha256']}")
    lf = run_dir / 'lineage.json'
    if lf.exists():
        old = json.loads(lf.read_text())
        bad = [k for k in ('init_sha256', 'budget_steps', 'config_sha256', 'calibration_sha256') if old.get(k) != lin.get(k)]
        if bad:
            raise SystemExit(f'[V13 {a.name}] RESUME REFUSED: lineage changed {bad}')
    resume = latest_complete(run_dir) if run_dir.exists() else None
    from stable_baselines3.common.vec_env import SubprocVecEnv
    import importlib.util
    run_dir.mkdir(parents=True, exist_ok=True)
    if not lf.exists():
        lin['created'] = time.strftime('%Y-%m-%dT%H:%M:%S')
        lf.write_text(json.dumps(lin, indent=1, default=float) + '\n')
        (run_dir / 'config_diff.json').write_text(json.dumps({'run': a.name, 'vs': 'shared base block (same parent)', 'diff': C13.config_diff(cfg, parent, obj, cal)},
                                                             indent=1, default=float) + '\n')
    stamp = time.strftime('%Y%m%d_%H%M%S')
    state = None
    if resume:
        sf = run_dir / 'v13_state.json'
        state = json.loads(sf.read_text()) if sf.exists() else None
    n_resume = int(re.findall(r'(\d+)k', resume.name)[-1]) * 1000 if resume else 0
    if resume and n_resume >= until:
        print(f'[V13 {a.name}] already at {n_resume:,} >= {until:,} steps', flush=True)
        if until >= budget:
            (run_dir / 'DONE.json').write_text(json.dumps({'run': a.name, 'steps': n_resume, 'best': (state or {}).get('best'), 'finished': stamp}, indent=1) + '\n')
        return
    seed = T['seed'] + (n_resume // 1000 if resume else 0)
    model, venv, cfg_d, ppo, src = build(cfg, cal, parent, obj, run_dir, a.n_envs or T['n_envs'], SubprocVecEnv, seed, resume_stem=resume)
    if resume and state:
        n_ck = int(model.num_timesteps)
        state['checkpoints'] = [c for c in state['checkpoints'] if c['steps'] <= n_ck]
        if state.get('best') and state['best']['steps'] > n_ck:
            state['best'] = None
        state.setdefault('resumes', []).append({'from': resume.name, 'steps': n_ck, 'at': stamp})
    if not resume:
        par = fork_parity(model, cfg_d, cfg, parent)
        print(f'[V13 {a.name}] fork parity vs parent: {json.dumps(par)}', flush=True)
        L = json.loads(lf.read_text())
        L.setdefault('fork_parity', []).append({**par, 'at': stamp})
        lf.write_text(json.dumps(L, indent=1, default=float) + '\n')
        if not par['ok']:
            raise SystemExit(f'[V13 {a.name}] FORK PARITY FAILED - nothing trained')
    (run_dir / f'run_info_{stamp}.json').write_text(json.dumps({'run': a.name, 'loaded_from': src, 'resumed': bool(resume), 'ppo': ppo, 'argv': sys.argv, 'pid': os.getpid(),
                                                                'until': until, 'budget': budget, 'env_seed': seed, 'simulation_only': True}, indent=1, default=str) + '\n')
    spec = importlib.util.spec_from_file_location('v4_train', C13.PKG / 'repo' / 'scripts' / 'v4_train.py')
    v4 = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(v4)
    every = 10 ** 12 if a.no_monitor else (a.monitor_every or T['monitor_every'])
    sched = Schedule(cfg, a.name, run_dir, until, budget, a.workers or T['workers'], every, a.monitor_seeds or T['monitor_seeds'], state=state)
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
    print(f"[V13 {a.name}] {time.strftime('%Y-%m-%d %H:%M:%S')} parent {cfg['parents'][parent]['label']} objective {obj} | "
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
        print(f'[V13 {a.name}] {int(model.num_timesteps):,} steps, {(time.time() - t0) / 3600:.2f} h this session, {rate:.0f} steps/s', flush=True)
        if a.no_monitor:
            (run_dir / 'BENCH.json').write_text(json.dumps({'steps': int(model.num_timesteps) - n0, 'seconds': time.time() - t0, 'steps_per_s': rate}) + '\n')
        elif sched.stop_kind in ('budget', 'ppo') or int(model.num_timesteps) >= budget:
            done = {'run': a.name, 'stopped': sched.stop, 'stop_kind': sched.stop_kind, 'steps': int(model.num_timesteps), 'budget': budget, 'best': sched.state['best'],
                    'finished': time.strftime('%Y-%m-%dT%H:%M:%S')}
            (run_dir / 'DONE.json').write_text(json.dumps(done, indent=1, default=float) + '\n')
            print(f'[V13 {a.name}] DONE {json.dumps(done, default=float)}', flush=True)
        elif sched.stop_kind == 'chunk':
            (run_dir / f'CHUNK_{until // 1000}k.json').write_text(json.dumps({'steps': int(model.num_timesteps), 'at': time.strftime('%Y-%m-%dT%H:%M:%S')}) + '\n')


if __name__ == '__main__':
    main()
