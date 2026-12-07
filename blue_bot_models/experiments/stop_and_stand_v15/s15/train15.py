#!/usr/bin/env python3
"""Stop and Stand V15 training, one run = one walking parent (SIMULATION ONLY).

    .venv/bin/python experiments/stop_and_stand_v15/s15/train15.py --run <RUN_ID> --name v15_v13_width [--until 2000000]

HANDOFF: the parent's actor + critic + log-std copied into the V15 policy (5 stop inputs inserted at 116..120 with ZERO first-layer weights;
actor mask and mirror map extended) - before any update the V15 walker reproduces the parent exactly (fork parity on a no-stop walk);
VecNormalize norm_obs False (the parent's fixed in-env scaling); fresh Adam; fresh reward normaliser; critic warm-up (actor frozen).
The parent comes from <run root>/parents.json (path + sha256 verified before the run). CHUNKS and resume as V13 / V14.
MONITOR every train.monitor_every steps on DEV seeds: stop episodes (8 seeds x 2 placements x 2 grips, request at a seed-derived time in
[3, 12] s, 6 s hold) + no-stop walks (4 seeds x 2 x 2), the V15 candidate AND the parent with the stop_and_stand_v1 scripted routine (the
baseline) on identical episodes. best.json = highest selection score among eligible (config15 select); DONE.json names the final.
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
import common15 as C15  # noqa: E402
import eval15 as E15  # noqa: E402
import policy15 as P15  # noqa: E402
from stable_baselines3.common.callbacks import BaseCallback  # noqa: E402


def ppo_kwargs(cfg, n_envs):
    P = cfg['train']['ppo']
    return {'learning_rate': P['lr'], 'clip_range': P['clip'], 'target_kl': P['kl'], 'n_epochs': P['epochs'], 'n_steps': max(1, P['rollout'] // n_envs),
            'batch_size': P['batch'], 'gamma': P['gamma'], 'gae_lambda': P['lambda'], 'ent_coef': 0.0, 'vf_coef': 0.5, 'max_grad_norm': 1.0}


def build(cfg, parent_stem, run_dir, n_envs, vec_cls, seed, resume_stem=None):
    import pickle
    from stable_baselines3 import PPO
    from stable_baselines3.common.vec_env import VecNormalize
    from env_s15 import make_env
    cfg_d = C15.cfg_d_for(cfg, parent_stem)
    venv = VecNormalize(vec_cls([make_env(cfg_d, i, seed, 'learner') for i in range(n_envs)]), norm_obs=False, norm_reward=True,
                        gamma=cfg['train']['ppo']['gamma'])
    kw = ppo_kwargs(cfg, n_envs)
    if resume_stem:
        model = PPO.load(str(resume_stem) + '.zip', env=venv, device='cpu', tensorboard_log=str(run_dir), custom_objects=kw)
        with open(str(resume_stem) + '_vecnormalize.pkl', 'rb') as f:
            venv.ret_rms = pickle.load(f).ret_rms
        src = str(resume_stem) + '.zip'
    else:
        parent = PPO.load(str(C15.PKG / parent_stem) + '.zip', device='cpu')
        model = P15.child_from_parent(parent, venv, tensorboard_log=str(run_dir), **kw)
        src = str(parent_stem) + '.zip (expanded: 5 stop inputs, zero weights)'
    venv.clip_reward = 10.0
    model.set_random_seed(seed)
    C15.push_state(venv)
    return model, venv, cfg_d, kw, src


def fork_parity(model, cfg, parent_stem, ticks=300):
    from stable_baselines3 import PPO
    from env_s15 import V15Env
    par = PPO.load(str(C15.PKG / parent_stem) + '.zip', device='cpu')
    cfg_d = C15.cfg_d_for(cfg, parent_stem)
    eL, eP = V15Env(cfg_d, mode='learner'), V15Env(cfg_d, mode='parent')
    for e in (eL, eP):
        C15.push_state(e)
        e.set_eval('v7_cad', cfg['robot']['mass_kg'], 'pi', 0.62)
        e.set_stop(None)
    oL, _ = eL.reset(seed=cfg['eval']['seeds']['CHECK'])
    oP, _ = eP.reset(seed=cfg['eval']['seeds']['CHECK'])
    da, n = 0.0, 0
    for _ in range(ticks):
        aL = model.predict(oL[None], deterministic=True)[0][0]
        aP = par.predict(oP[None], deterministic=True)[0][0]
        da = max(da, float(np.abs(aL - aP).max()))
        oL, _, t1, r1, _ = eL.step(aL)
        oP, _, t2, r2, _ = eP.step(aP)
        n += 1
        if t1 or r1 or t2 or r2:
            break
    return {'ticks': n, 'max_action_diff': da, 'ok': da == 0.0}


def score_rec(cfg, rows):
    S = cfg['select']
    c, b = E15.summarize(rows, 'CAND'), E15.summarize(rows, 'PARENT')
    walk = c['nostop']['moving_completion']['rate'] * min(1.0, c['nostop']['travel_m'] / max(b['nostop']['travel_m'], 1e-6))
    unsafe = (c['protective']['k'] + (c['n_nostop'] - c['nostop']['completed']['k'])) / max(c['n_stop'] + c['n_nostop'], 1)
    score = S['w_success'] * c['success']['rate'] + S['w_walk'] * walk + S['w_safety'] * (1.0 - unsafe)
    why = []
    if c['nostop']['moving_completion']['rate'] < b['nostop']['moving_completion']['rate'] - S['min_nostop_completion_drop'] - 1e-9:
        why.append(f"no-stop moving completion {c['nostop']['moving_completion']['rate']:.2f} < parent {b['nostop']['moving_completion']['rate']:.2f} - {S['min_nostop_completion_drop']}")
    if c['nostop']['travel_m'] < S['min_nostop_travel_frac'] * b['nostop']['travel_m'] - 1e-9:
        why.append(f"no-stop travel {c['nostop']['travel_m']:.3f} < {S['min_nostop_travel_frac']} x parent {b['nostop']['travel_m']:.3f}")
    return {'score': score, 'eligible': not why, 'why': why, 'cand': c, 'baseline_v1_on_parent': b}


class Schedule(BaseCallback):
    def __init__(self, cfg, cfg_path, name, parent_stem, run_dir, until, budget, workers, every, n_seeds, state=None):
        super().__init__()
        self.cfg, self.cfg_path, self.name, self.parent_stem, self.dir = cfg, str(cfg_path), name, parent_stem, Path(run_dir)
        self.until, self.budget, self.workers, self.every, self.n_seeds = int(until), int(budget), workers, int(every), int(n_seeds)
        self.pool, self.base_rows, self.health, self.stop, self.stop_kind = None, None, None, None, None
        self.state = state or {'checkpoints': [], 'best': None, 'resumes': []}

    def _on_training_start(self):
        (self.dir / 'checkpoints').mkdir(parents=True, exist_ok=True)
        new = not (self.dir / 'episodes_train.csv').exists()
        self.ep_f = open(self.dir / 'episodes_train.csv', 'a', newline='')
        self.ep_w = csv.writer(self.ep_f)
        self.cols = ['stop_requested', 'success', 'swing_at_req', 'settle_s', 'stop_dist_m', 'protective_stop', 'travel_m', 'reward_stop']
        if new:
            self.ep_w.writerow(['steps'] + self.cols)
        self.next_ck = (int(self.num_timesteps) // self.every + 1) * self.every
        if self.every >= 10 ** 12:
            return
        if not self.state['checkpoints']:
            self._record(self.evaluate_checkpoint(self._save()))      # checkpoint_0k = the expanded child before any update
            self._write()

    def _tasks(self, pols):
        M = self.cfg['eval']['monitor']
        return E15.tasks(pols, self.cfg, 'DEV', self.n_seeds, max(2, self.n_seeds // 2), M['t_stop_s'], M['hold_s'], cfg_path=self.cfg_path)

    def evaluate_checkpoint(self, stem):
        if self.pool is None:
            self.pool = E15.pool(self.workers)
        pz = str(C15.PKG / self.parent_stem) + '.zip'
        bf = self.dir / 'monitor_parent_rows.json'
        slim = lambda R: [{k: v for k, v in r.items() if k not in ('pitch_trace', 'capture', 'tds')} for r in R]   # noqa: E731
        if self.base_rows is None:
            if bf.exists():
                self.base_rows = json.loads(bf.read_text())
            else:
                self.base_rows = slim(self.pool.map(E15.run, self._tasks({'PARENT': {'zip': pz, 'parent_stem': self.parent_stem, 'mode': 'parent'}}), chunksize=1))
                bf.write_text(json.dumps(self.base_rows, default=float) + '\n')
        if True:
            rows = list(self.base_rows) + slim(self.pool.map(E15.run, self._tasks({'CAND': {'zip': f'{stem}.zip', 'parent_stem': self.parent_stem, 'mode': 'learner'}}),
                                                             chunksize=1))
            rec = {'checkpoint': Path(stem).name, 'steps': int(self.num_timesteps)}
        rec.update(score_rec(self.cfg, rows))
        rec['verdict'] = 'ELIGIBLE' if rec['eligible'] else 'NOT_ELIGIBLE'
        return rec

    def _save(self):
        n = int(self.num_timesteps)
        stem = self.dir / 'checkpoints' / f'checkpoint_{n // 1000}k'
        self.model.save(str(stem) + '.zip', exclude=['train'])
        self.training_env.save(str(stem) + '_vecnormalize.pkl')
        Path(str(stem) + '_config.json').write_text((Path(str(C15.PKG / self.parent_stem) + '_config.json')).read_text())
        Path(str(stem) + '_s15.json').write_text(json.dumps({'run': self.name, 'parent_stem': self.parent_stem, 'steps': n, 'obs_dim': 152,
                                                             'stop_inputs': '116..120 [request, t since request / 3 s (cap 1), reference amplitude, stand blend, standing]',
                                                             'mass_kg': self.cfg['robot']['mass_kg']}, indent=1) + '\n')
        return stem

    def _record(self, rec):
        self.state['checkpoints'].append(rec)
        c, b = rec['cand'], rec['baseline_v1_on_parent']
        print(f"[V15 {self.name} {rec['checkpoint']} {time.strftime('%H:%M:%S')}] {rec['verdict']} | score {rec['score']:.3f} | stop success "
              f"{c['success']['k']}/{c['n_stop']} (v1 baseline {b['success']['k']}/{b['n_stop']}) | protective {c['protective']['k']} falls {c['fall']['k']} | "
              f"settle med {c['settle_s']['median']:.2f}s dist {1000 * c['stop_dist_m']['median']:.0f}mm steps {c['extra_steps']['median']:.0f} | "
              f"failed checks {c['failed_checks']} | no-stop completion {c['nostop']['completed']['k']}/{c['n_nostop']} travel {c['nostop']['travel_m']:.3f}"
              + (f" | {'; '.join(rec['why'])}" if rec['why'] else ''), flush=True)
        if rec['verdict'] == 'ELIGIBLE' and rec['steps'] > 0:
            best = self.state['best']
            if best is None or rec['score'] > best['score']:
                self.state['best'] = {'checkpoint': rec['checkpoint'], 'score': rec['score'], 'steps': rec['steps']}
                (self.dir / 'best.json').write_text(json.dumps(self.state['best'], indent=1) + '\n')

    def _write(self):
        self.state.update({'stopped': self.stop, 'stop_kind': self.stop_kind, 'steps': int(self.num_timesteps), 'updated': time.time()})
        (self.dir / 's15_state.json').write_text(json.dumps(self.state, indent=1, default=float) + '\n')
        with open(self.dir / 'monitor.csv', 'w', newline='') as fh:
            w = csv.writer(fh)
            w.writerow(['checkpoint', 'steps', 'verdict', 'score', 'stop_success', 'n_stop', 'v1_baseline_success', 'protective', 'falls', 'settle_med_s', 'stop_dist_med_mm',
                        'nostop_completed', 'nostop_travel_m', 'why'])
            for r in self.state['checkpoints']:
                c, b = r['cand'], r['baseline_v1_on_parent']
                w.writerow([r['checkpoint'], r['steps'], r['verdict'], round(r['score'], 4), c['success']['k'], c['n_stop'], b['success']['k'], c['protective']['k'],
                            c['fall']['k'], round(c['settle_s']['median'], 3), round(1000 * c['stop_dist_m']['median'], 1), c['nostop']['completed']['k'],
                            round(c['nostop']['travel_m'], 3), '; '.join(r['why'])])

    def _on_step(self):
        if self.health is not None and self.health.reason and not self.stop:
            self.stop, self.stop_kind = self.health.reason, 'ppo'
        for info in self.locals.get('infos', []):
            v = info.get('v9')
            if v:
                s = v.get('s15') or {}
                res = s.get('result') or {}
                self.ep_w.writerow([int(self.num_timesteps), int(bool(s)), int(bool(res.get('success'))), s.get('swing_at_req', ''), s.get('settle_s', ''),
                                    s.get('travel_req_to_standing_m', ''), v.get('stop', ''), round(float(v.get('travel_m', 0.0)), 4), round(float(s.get('reward_stop', 0.0)), 2)])
                if s:
                    self.logger.record_mean('s15_ep/success', float(bool(res.get('success'))))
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
            print(f'[V15 {self.name}] STOPPING ({self.stop_kind}): {self.stop}', flush=True)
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
        if ok and all(Path(str(stem) + s).exists() for s in ('_vecnormalize.pkl', '_config.json', '_s15.json')):
            return stem
        print(f'[V15 {run_dir.name}] skipping incomplete {z.name}', flush=True)
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--run', required=True)
    ap.add_argument('--name', required=True)
    ap.add_argument('--until', type=int)
    ap.add_argument('--budget', type=int)
    ap.add_argument('--monitor-every', type=int)
    ap.add_argument('--monitor-seeds', type=int)
    ap.add_argument('--n-envs', type=int)
    ap.add_argument('--workers', type=int)
    ap.add_argument('--no-monitor', action='store_true', help='benchmark only')
    a = ap.parse_args()
    root = C15.RUNS / a.run
    cfg_path = root / 'config_used.json'
    if not cfg_path.exists():
        raise SystemExit(f'{root}: no frozen config (the supervisor freezes config15.json and parents.json first)')
    cfg = C15.load_config(cfg_path)
    parents = json.loads((root / 'parents.json').read_text())
    P = parents.get(a.name)
    if not P or P.get('missing'):
        raise SystemExit(f'[V15 {a.name}] parent missing: {(P or {}).get("missing")}')
    parent_stem = P['stem']
    T = cfg['train']
    budget = a.budget or json.loads((root / 'budget.json').read_text())['steps']
    until = min(a.until or budget, budget)
    run_dir = root / a.name
    if (run_dir / 'DONE.json').exists():
        print(f'[V15 {a.name}] DONE.json present - complete, skipped', flush=True)
        return
    h = C15.sha(str(C15.PKG / parent_stem) + '.zip')
    if h != P['zip_sha256']:
        raise SystemExit(f"[V15 {a.name}] parent sha256 {h} != recorded {P['zip_sha256']}")
    lin = {'run': a.name, 'parent': P, 'budget_steps': budget, 'seed': T['seed'], 'config_sha256': C15.sha(cfg_path), 'parents_sha256': C15.sha(root / 'parents.json'),
           'observation_normalisation': "none in VecNormalize (norm_obs False); the parent's fixed in-env scaling; 5 stop inputs in [0, 1]"}
    lf = run_dir / 'lineage.json'
    if lf.exists():
        old = json.loads(lf.read_text())
        bad = [k for k in ('budget_steps', 'config_sha256') if old.get(k) != lin.get(k)] + (['parent'] if old.get('parent', {}).get('zip_sha256') != P['zip_sha256'] else [])
        if bad:
            raise SystemExit(f'[V15 {a.name}] RESUME REFUSED: lineage changed {bad}')
    resume = latest_complete(run_dir) if run_dir.exists() else None
    from stable_baselines3.common.vec_env import SubprocVecEnv
    import importlib.util
    run_dir.mkdir(parents=True, exist_ok=True)
    if not lf.exists():
        lin['created'] = time.strftime('%Y-%m-%dT%H:%M:%S')
        lf.write_text(json.dumps(lin, indent=1, default=float) + '\n')
    stamp = time.strftime('%Y%m%d_%H%M%S')
    state = None
    if resume:
        sf = run_dir / 's15_state.json'
        state = json.loads(sf.read_text()) if sf.exists() else None
    n_resume = int(re.findall(r'(\d+)k', resume.name)[-1]) * 1000 if resume else 0
    if resume and n_resume >= until:
        print(f'[V15 {a.name}] already at {n_resume:,} >= {until:,} steps', flush=True)
        if until >= budget:
            (run_dir / 'DONE.json').write_text(json.dumps({'run': a.name, 'steps': n_resume, 'best': (state or {}).get('best'), 'final': resume.name, 'finished': stamp}, indent=1) + '\n')
        else:
            (run_dir / f'CHUNK_{until // 1000}k.json').write_text(json.dumps({'steps': n_resume, 'at': stamp}) + '\n')
        return
    seed = T['seed'] + (n_resume // 1000 if resume else 0)
    model, venv, cfg_d, kw, src = build(cfg, parent_stem, run_dir, a.n_envs or T['n_envs'], SubprocVecEnv, seed, resume_stem=resume)
    if resume and state:
        n_ck = int(model.num_timesteps)
        state['checkpoints'] = [c for c in state['checkpoints'] if c['steps'] <= n_ck]
        if state.get('best') and state['best']['steps'] > n_ck:
            state['best'] = None
        state.setdefault('resumes', []).append({'from': resume.name, 'steps': n_ck, 'at': stamp})
    if not resume:
        par = fork_parity(model, cfg, parent_stem)
        print(f'[V15 {a.name}] fork parity vs parent (no-stop walk): {json.dumps(par)}', flush=True)
        L = json.loads(lf.read_text())
        L.setdefault('fork_parity', []).append({**par, 'at': stamp})
        lf.write_text(json.dumps(L, indent=1, default=float) + '\n')
        if not par['ok']:
            raise SystemExit(f'[V15 {a.name}] FORK PARITY FAILED - nothing trained')
    (run_dir / f'run_info_{stamp}.json').write_text(json.dumps({'run': a.name, 'loaded_from': src, 'resumed': bool(resume), 'ppo': kw, 'argv': sys.argv, 'pid': os.getpid(),
                                                                'until': until, 'budget': budget, 'env_seed': seed, 'simulation_only': True}, indent=1, default=str) + '\n')
    spec = importlib.util.spec_from_file_location('v4_train', C15.PKG / 'repo' / 'scripts' / 'v4_train.py')
    v4 = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(v4)
    every = 10 ** 12 if a.no_monitor else (a.monitor_every or T['monitor_every'])
    sched = Schedule(cfg, cfg_path, a.name, parent_stem, run_dir, until, budget, a.workers or T['workers'], every, a.monitor_seeds or T['monitor_seeds'], state=state)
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
    print(f"[V15 {a.name}] {time.strftime('%Y-%m-%d %H:%M:%S')} parent {P['label']} ({parent_stem}, sha {P['zip_sha256'][:12]}) | "
          f"{'RESUME from ' + resume.name if resume else 'HANDOFF from parent'} | steps {n0:,} -> {until:,} (budget {budget:,})", flush=True)
    t0 = time.time()
    try:
        model.learn(total_timesteps=max(1, until - n0), callback=[Warmup(T['handoff']['critic_warmup']), sched], reset_num_timesteps=False)
    finally:
        try:
            venv.close()
        except Exception:                                    # noqa: BLE001
            pass
        sched._write()
        rate = (int(model.num_timesteps) - n0) / max(time.time() - t0, 1e-6)
        print(f'[V15 {a.name}] {int(model.num_timesteps):,} steps, {(time.time() - t0) / 3600:.2f} h this session, {rate:.0f} steps/s', flush=True)
        if a.no_monitor:
            (run_dir / 'BENCH.json').write_text(json.dumps({'steps': int(model.num_timesteps) - n0, 'seconds': time.time() - t0, 'steps_per_s': rate}) + '\n')
        elif sched.stop_kind in ('budget', 'ppo') or int(model.num_timesteps) >= budget:
            fin = latest_complete(run_dir)
            done = {'run': a.name, 'stopped': sched.stop, 'stop_kind': sched.stop_kind, 'steps': int(model.num_timesteps), 'budget': budget, 'best': sched.state['best'],
                    'final': fin.name if fin else None, 'finished': time.strftime('%Y-%m-%dT%H:%M:%S')}
            (run_dir / 'DONE.json').write_text(json.dumps(done, indent=1, default=float) + '\n')
            print(f'[V15 {a.name}] DONE {json.dumps(done, default=float)}', flush=True)
        elif sched.stop_kind == 'chunk':
            (run_dir / f'CHUNK_{until // 1000}k.json').write_text(json.dumps({'steps': int(model.num_timesteps), 'at': time.strftime('%Y-%m-%dT%H:%M:%S')}) + '\n')


if __name__ == '__main__':
    main()
