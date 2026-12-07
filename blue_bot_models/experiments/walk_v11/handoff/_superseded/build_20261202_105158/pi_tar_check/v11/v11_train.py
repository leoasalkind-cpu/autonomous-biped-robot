#!/usr/bin/env python3
"""BlueBot Walk V11 training, one branch (SIMULATION ONLY; launched by the user through run_v11.sh).

    .venv/bin/python experiments/walk_v11/v11/v11_train.py --run p_v10a_2500k --branch A25
    .venv/bin/python experiments/walk_v11/v11/v11_train.py --run FIXTURE_v9d_2000k --fixture --branch B1 --max-steps 40000 --no-monitor   # tests

INIT (lineage; resolved once, frozen in <run>/<branch>/lineage.json, re-checked on every resume):
  A25, A50 <- the frozen parent (parent.json)            B1, B2 <- the SAME selected A (select_A.json)
  C1 <- the selected B1 checkpoint (select_B.json)        C2 <- the selected B2 checkpoint (select_B.json)
HANDOFF (identical rule at every handoff, both paths): actor + critic + learned log-std from the init checkpoint; FRESH Adam state; constant
  learning rate ppo.lr restarted; fresh reward normaliser; critic warm-up (actor frozen) for handoff.critic_warmup steps; step counter 0;
  the same seed for both branches of a stage. RESUME (checkpoints without DONE.json): everything saved with the latest complete checkpoint
  (weights, Adam state, reward normaliser, step counter); no second warm-up; the lineage, budget and config must be unchanged.
MONITOR every train.monitor_every steps and at the end of the budget: DEV seeds x 2 mass placements x low / normal grips, 10 s Pi profile,
  vs the branch's init (immediate parent) and the frozen V11 parent, common scorecard score11 at the branch's clearance target. ELIGIBLE =
  stops <= init + select.max_stop_increase per grip AND travel >= select.min_travel_frac x init per grip. best.json = the eligible
  checkpoint with the highest mean score11 (checkpoint_0k = the init itself is the fallback). SEVERE (stops > init + 0.5) or PPO health
  (approx-KL > kl_stop) stops the branch early (DONE.json records why).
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
import common11 as C11  # noqa: E402
import v11_eval as VE  # noqa: E402
from stable_baselines3.common.callbacks import BaseCallback  # noqa: E402

SEVERE = 0.5


def resolve_init(root, branch, cfg):
    """(init stem, clearance target H, description) for a branch, from the frozen lineage files."""
    st = cfg['stages'][branch]
    par = C11.load_parent(root)
    if st['init'] == 'parent':
        return C11.PKG / par['stem'] if not Path(par['stem']).is_absolute() else Path(par['stem']), st['clear_target_m'], 'parent'
    if st['init'] == 'selected_A':
        f = root / 'select_A.json'
        if not f.exists():
            raise SystemExit(f'{branch}: {f} missing - run v11_select.py A first (both B branches start from the SAME selected A)')
        s = json.loads(f.read_text())
        return C11.PKG / s['stem'], s['clear_target_m'], f"selected A = {s['choice']} {s['checkpoint']}"
    f = root / 'select_B.json'
    if not f.exists():
        raise SystemExit(f'{branch}: {f} missing - run v11_select.py B first (after B1 and B2 finish)')
    s = json.loads(f.read_text())
    key = 'B1' if st['init'] == 'selected_B1' else 'B2'
    return C11.PKG / s[key]['stem'], s['clear_target_m'], f"selected {key} {s[key]['checkpoint']}"


def build(root, branch, cfg, run_dir, n_envs, vec_cls, seed, resume_stem=None, init=None):
    import pickle
    from stable_baselines3 import PPO
    from stable_baselines3.common.vec_env import VecNormalize
    from env_v11 import make_env
    P = cfg['train']['ppo']
    init_stem, H, how = init or resolve_init(root, branch, cfg)
    par = C11.load_parent(root)
    parent_stem = C11.PKG / par['stem']
    cfg_d = C11.cfg_d_for(parent_stem, branch, cfg, clear_target=H)
    venv = VecNormalize(vec_cls([make_env(cfg_d, i, seed) for i in range(n_envs)]), norm_obs=False, norm_reward=True, gamma=P['gamma'])
    ppo = {'learning_rate': P['lr'], 'clip_range': P['clip'], 'target_kl': P['kl'], 'n_epochs': P['epochs'], 'n_steps': max(1, P['rollout'] // n_envs),
           'batch_size': P['batch'], 'gamma': P['gamma'], 'gae_lambda': P['lambda'], 'ent_coef': 0.0, 'vf_coef': 0.5, 'max_grad_norm': 1.0}
    src = (str(resume_stem) + '.zip') if resume_stem else str(init_stem) + '.zip'
    model = PPO.load(src, env=venv, device='cpu', tensorboard_log=str(run_dir) if run_dir else None, custom_objects=ppo)
    if resume_stem:
        with open(str(resume_stem) + '_vecnormalize.pkl', 'rb') as f:
            venv.ret_rms = pickle.load(f).ret_rms
    else:                                              # HANDOFF: fresh optimizer state, step counter 0, fresh reward normaliser (new VecNormalize)
        pol = model.policy
        pol.optimizer = pol.optimizer_class(pol.parameters(), lr=P['lr'], **pol.optimizer_kwargs)
        model.num_timesteps = 0
        model._num_timesteps_at_start = 0
    venv.clip_reward = 10.0
    model.set_random_seed(seed)
    C11.push_state(venv)
    info = {'experiment': 'BlueBot Walk V11', 'branch': branch, 'label': cfg['stages'][branch]['label'], 'terms': cfg['stages'][branch]['terms'],
            'clear_target_m': H, 'init': str(Path(str(init_stem) + '.zip').relative_to(C11.PKG)) if C11.PKG in Path(init_stem).parents else str(init_stem),
            'init_sha256': C11.sha(str(init_stem) + '.zip'), 'init_how': how, 'loaded_from': src, 'resumed': bool(resume_stem), 'ppo': ppo,
            'parent': par['stem'], 'parent_sha256': par['zip_sha256'], 'handoff_rule': cfg['handoff']['_doc'], 'simulation_only': True}
    return model, venv, cfg_d, info, (init_stem, H)


def fork_parity(model, init_stem, cfg_d, cfg, ticks=300):
    """before optimisation starts at a handoff: the built model must carry the init checkpoint's learned weights unchanged (actor, critic,
    log-std, mirror maps) and reproduce its deterministic actions on a closed-loop V11Env rollout (CHECK seed): max |diff| must be 0."""
    import torch as th
    from stable_baselines3 import PPO
    from env_v11 import V11Env
    ref = PPO.load(str(init_stem) + '.zip', device='cpu')
    a, b = ref.policy.state_dict(), model.policy.state_dict()
    w_diff = max(float((a[k].float() - b[k].float()).abs().max()) if a[k].numel() else 0.0 for k in a)
    keys_same = sorted(a) == sorted(b)
    env = V11Env(cfg_d)
    C11.push_state(env)
    env.set_eval('v7_cad', C11.EVAL_KG, 'pi', 0.62)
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
    out = {'weights_max_abs_diff': w_diff, 'same_tensors': keys_same, 'ticks': n, 'max_action_diff': da, 'ok': bool(keys_same and w_diff == 0.0 and da == 0.0)}
    return out


class Schedule(BaseCallback):
    def __init__(self, root, run_dir, cfg, max_steps, workers, every, n_seeds, init_stem, H, cfg_path, state=None):
        super().__init__()
        self.root, self.dir, self.cfg, self.max_steps, self.workers = Path(root), Path(run_dir), cfg, int(max_steps), workers
        self.every, self.n_seeds, self.init_stem, self.H, self.cfg_path = int(every), int(n_seeds), Path(init_stem), float(H), cfg_path
        self.pool, self.base_rows, self.health, self.stop, self.stop_kind = None, None, None, None, None
        self.state = state or {'checkpoints': [], 'best': None, 'resumes': []}
        self.next_ck, self.ep_f = None, None
        self.grips = tuple(cfg['eval']['rank_grips'])
        par = C11.load_parent(self.root)
        self.parent_stem = C11.PKG / par['stem']

    def _on_training_start(self):
        (self.dir / 'checkpoints').mkdir(parents=True, exist_ok=True)
        n = int(self.num_timesteps)
        self.next_ck = (n // self.every + 1) * self.every
        new = not (self.dir / 'episodes_train.csv').exists()
        self.ep_f = open(self.dir / 'episodes_train.csv', 'a', newline='')
        self.ep_w = csv.writer(self.ep_f)
        self.cols = ['band', 'mu', 'stopped', 'stop', 'travel_m', 'paid_credit', 'r_total', 'r_walk', 'r10_progress', 'r10_grip', 'r10_straight', 'r10_steps',
                     'r10_startup', 'r11_pen_clear', 'r11_pen_straight', 'r11_pen_width', 'r11_pen_stop_charge', 'r_stop', 'r_ret', 'hw_factor_mean', 'xt_peak_m',
                     'xt_final_m', 'slide9_mm', 'W0_m', 'ret_success']
        if new:
            self.ep_w.writerow(['steps'] + self.cols)
        if self.every >= 10 ** 12:
            return
        if not self.state['checkpoints']:
            self._record(self.evaluate_checkpoint(None))
        seen = {c['checkpoint'] for c in self.state['checkpoints']}
        for z in sorted(self.dir.glob('checkpoints/checkpoint_*k.zip'), key=lambda p: int(re.findall(r'(\d+)k', p.name)[-1])):
            k = int(re.findall(r'(\d+)k', z.name)[-1]) * 1000
            if z.stem not in seen and k <= n + 1000:
                print(f'[V11 {self.dir.name}] evaluating unevaluated checkpoint {z.stem} (interrupted before its monitor run)', flush=True)
                rec = self.evaluate_checkpoint(str(z)[:-4])
                rec['steps'] = k
                self._record(rec)
        self._write()

    def evaluate_checkpoint(self, stem):
        if self.pool is None:
            self.pool = VE.pool(self.workers)
        s = VE.seeds(self.cfg, 'DEV', self.n_seeds)
        sec = self.cfg['episode']['walk_ticks'] * 0.02
        if self.base_rows is None:
            pols = {'INIT': str(self.init_stem) + '.zip'}
            if Path(self.init_stem).resolve() != Path(self.parent_stem).resolve():
                pols['PARENT'] = str(self.parent_stem) + '.zip'
            self.base_rows = {g: VE.evaluate(pols, g, s, self.pool, self.parent_stem, self.H, sec, self.cfg, cfg_path=self.cfg_path) for g in self.grips}
        rec = {'checkpoint': 'checkpoint_0k' if stem is None else Path(stem).name, 'steps': 0 if stem is None else int(self.num_timesteps)}
        eligible, severe, why, scores = True, False, [], []
        cand = 'INIT' if stem is None else 'CAND'
        for g in self.grips:
            rows = self.base_rows[g] + ([] if stem is None else VE.evaluate({'CAND': f'{stem}.zip'}, g, s, self.pool, self.parent_stem, self.H, sec, self.cfg, cfg_path=self.cfg_path))
            c, b = VE.summarize(rows, cand), VE.summarize(rows, 'INIT')
            p = VE.summarize(rows, 'PARENT') if any(r['name'] == 'PARENT' for r in rows) else b
            rec[g] = {'cand': c, 'init': b, 'parent': p, 'paired_score': VE.paired(rows, cand, 'INIT', 'score11') if stem else None}
            scores.append(c['score11'])
            S = self.cfg['select']
            if c['stopped'] > b['stopped'] + S['max_stop_increase'] + 1e-9:
                eligible = False
                why.append(f"{g} stops {c['stopped']:.2f} > init {b['stopped']:.2f} + {S['max_stop_increase']}")
            if c['travel_m'] < S['min_travel_frac'] * b['travel_m'] - 1e-9:
                eligible = False
                why.append(f"{g} travel {1000 * c['travel_m']:.0f} < {S['min_travel_frac']} x init {1000 * b['travel_m']:.0f} mm")
            if c['stopped'] > b['stopped'] + SEVERE:
                severe = True
        rec['score'] = float(np.mean(scores))
        rec['score_init'] = float(np.mean([rec[g]['init']['score11'] for g in self.grips]))
        rec['verdict'] = 'SEVERE' if severe else 'ELIGIBLE' if eligible else 'NOT_ELIGIBLE'
        rec['why'] = why
        return rec

    def _save(self):
        n = int(self.num_timesteps)
        stem = self.dir / 'checkpoints' / f'checkpoint_{n // 1000}k'
        self.model.save(str(stem) + '.zip', exclude=['train'])
        self.training_env.save(str(stem) + '_vecnormalize.pkl')
        par = C11.load_parent(self.root)
        Path(str(stem) + '_config.json').write_text((C11.PKG / (par['stem'] + '_config.json')).read_text())
        return stem

    def _record(self, rec):
        self.state['checkpoints'].append(rec)

        def f(g, k, fmt='{:.2f}', who='cand'):
            return f"{fmt.format(rec[g][who][k])} ({fmt.format(rec[g]['init'][k])})"
        print(f"[V11 {self.dir.name} {rec['checkpoint']} {time.strftime('%H:%M:%S')}] {rec['verdict']} | score11 {rec['score']:.3f} (init {rec['score_init']:.3f}) | "
              + ' | '.join(f"{g}: travel {f(g, 'travel_m', '{:.3f}')} stops {f(g, 'stopped')} clear L/R {f(g, 'clear_med_mm_L', '{:.0f}')}/{f(g, 'clear_med_mm_R', '{:.0f}')} "
                           f"hit25 weak {f(g, 'weak_hit25')} toe {f(g, 'weak_toe_share', '{:.3f}')} xt_end {f(g, 'xt_final_abs_m', '{:.3f}')} head {f(g, 'head_max_deg', '{:.0f}')} "
                           f"width L/R {f(g, 'width_med_mm_L', '{:.0f}')}/{f(g, 'width_med_mm_R', '{:.0f}')} bilat {f(g, 'bilateral')}" for g in self.grips)
              + (f" | {'; '.join(rec['why'])}" if rec['why'] else ''), flush=True)
        if rec['verdict'] == 'SEVERE':
            self.stop, self.stop_kind = 'severe: ' + '; '.join(rec['why']), 'severe'
            return
        if rec['verdict'] == 'ELIGIBLE':
            best = self.state['best']
            if best is None or rec['score'] > best['score']:
                self.state['best'] = {'checkpoint': rec['checkpoint'], 'score': rec['score'], 'steps': rec['steps']}
                (self.dir / 'best.json').write_text(json.dumps(self.state['best'], indent=1) + '\n')

    def _write(self):
        self.state.update({'stopped': self.stop, 'stop_kind': self.stop_kind, 'steps': int(self.num_timesteps), 'updated': time.time()})
        (self.dir / 'v11_state.json').write_text(json.dumps(self.state, indent=1, default=float) + '\n')
        with open(self.dir / 'monitor.csv', 'w', newline='') as fh:
            w = csv.writer(fh)
            sub = ['score11', 'stopped', 'travel_m', 'weak_hit25', 'weak_hit50', 'hitH_L', 'hitH_R', 'clear_med_mm_L', 'clear_med_mm_R', 'weak_toe_share',
                   'xt_peak_m', 'xt_final_abs_m', 'head_max_deg', 'width_med_mm_L', 'width_med_mm_R', 'width_q', 'bilateral', 'slip_rate', 'pitch_fwd_max', 'ret_success']
            w.writerow(['checkpoint', 'steps', 'verdict', 'score', 'score_init'] + [f'{g}_{who}_{k}' for g in self.grips for who in ('cand', 'init', 'parent') for k in sub])
            for r in self.state['checkpoints']:
                w.writerow([r['checkpoint'], r['steps'], r['verdict'], r['score'], r['score_init']] + [r[g][who][k] for g in self.grips for who in ('cand', 'init', 'parent') for k in sub])

    def _on_step(self):
        if self.health is not None and self.health.reason and not self.stop:
            self.stop, self.stop_kind = self.health.reason, 'ppo'
        for info in self.locals.get('infos', []):
            v = info.get('v9')
            if v:
                self.ep_w.writerow([int(self.num_timesteps)] + [(round(v[k], 4) if isinstance(v.get(k), float) else v.get(k, '')) for k in self.cols])
                for k in ('stopped', 'travel_m', 'r_total', 'r10_progress', 'r10_steps', 'r11_pen_clear', 'r11_pen_straight', 'r11_pen_width', 'xt_peak_m'):
                    x = v.get(k, float('nan'))
                    if isinstance(x, (int, float)) and np.isfinite(x):
                        self.logger.record_mean(f'v11_ep/{k}', float(x))
        if not self.stop and self.num_timesteps >= self.next_ck:
            self.next_ck += self.every
            self.ep_f.flush()
            self._record(self.evaluate_checkpoint(self._save()))
            self._write()
        if not self.stop and self.num_timesteps >= self.max_steps:
            last = max([c['steps'] for c in self.state['checkpoints']] or [0])
            if self.every < 10 ** 12 and int(self.num_timesteps) - last > 4096:
                self.ep_f.flush()
                self._record(self.evaluate_checkpoint(self._save()))
            self.stop, self.stop_kind = f'budget {self.max_steps // 1000}k reached', 'budget'
        if self.stop:
            print(f'[V11 {self.dir.name}] STOPPING ({self.stop_kind}): {self.stop}', flush=True)
            self._write()
            return False
        return True

    def _on_training_end(self):
        self._write()
        if self.ep_f:
            self.ep_f.close()
        if self.pool is not None:
            self.pool.close()
            self.pool.join()
            self.pool = None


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


def latest_complete(run_dir):
    import zipfile
    cks = sorted((run_dir / 'checkpoints').glob('checkpoint_*k.zip'), key=lambda p: int(re.findall(r'(\d+)k', p.name)[-1]))
    for z in reversed(cks):
        stem = Path(str(z)[:-4])
        try:
            with zipfile.ZipFile(z) as f:
                ok = 'policy.pth' in f.namelist() and f.testzip() is None
        except Exception:                                     # noqa: BLE001
            ok = False
        if ok and Path(str(stem) + '_vecnormalize.pkl').exists() and Path(str(stem) + '_config.json').exists():
            return stem
        print(f'[V11 {run_dir.name}] skipping incomplete {z.name} (interrupted save)', flush=True)
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--run', required=True, help='run tag (the frozen parent)')
    ap.add_argument('--branch', required=True, choices=C11.BRANCHES)
    ap.add_argument('--max-steps', type=int, default=None, help='default: budgets[stage] from the run config (results/budget.json if present)')
    ap.add_argument('--fixture', action='store_true')
    ap.add_argument('--no-monitor', action='store_true', help='benchmark only')
    ap.add_argument('--monitor-every', type=int, default=None, help='(tests) override')
    ap.add_argument('--monitor-seeds', type=int, default=None, help='(tests) override')
    a = ap.parse_args()
    root = C11.run_root(a.run, fixture=a.fixture)
    cfg_path = root / 'config_used.json'
    if not cfg_path.exists():
        raise SystemExit(f'{root}: no frozen config - select the parent first')
    cfg = C11.load_config(cfg_path)
    stage = C11.STAGE_OF[a.branch]
    bud = cfg['budgets'][stage]
    bj = root / 'budget.json'
    if bj.exists():
        bud = json.loads(bj.read_text())['steps'][stage]
    max_steps = a.max_steps or bud
    if not 20_000 <= max_steps <= 20_000_000:
        raise SystemExit('V11 budget limited to 20k .. 20M steps per branch')
    run_dir = root / a.branch
    if (run_dir / 'DONE.json').exists():
        print(f'[V11 {a.branch}] DONE.json present - branch complete, skipped', flush=True)
        return
    T = cfg['train']
    init = resolve_init(root, a.branch, cfg)
    lin = {'branch': a.branch, 'stage': stage, 'init': str(Path(str(init[0]) + '.zip').relative_to(C11.PKG)) if C11.PKG in Path(init[0]).parents else str(init[0]),
           'init_sha256': C11.sha(str(init[0]) + '.zip'), 'init_how': init[2], 'clear_target_m': init[1], 'budget_steps': max_steps, 'seed': T['seed'],
           'terms': cfg['stages'][a.branch]['terms'], 'config_sha256': C11.sha(cfg_path), 'parent_sha256': C11.load_parent(root)['zip_sha256'],
           'handoff': cfg['handoff']}
    lf = run_dir / 'lineage.json'
    if lf.exists():
        old = json.loads(lf.read_text())
        bad = [k for k in ('init_sha256', 'clear_target_m', 'budget_steps', 'terms', 'config_sha256', 'parent_sha256') if old.get(k) != lin.get(k)]
        if bad:
            raise SystemExit(f'[V11 {a.branch}] RESUME REFUSED: lineage changed ({bad}) since this branch started; old {[old.get(k) for k in bad]} '
                             f'new {[lin.get(k) for k in bad]}. A changed init / budget / config is a new run.')
    resume = latest_complete(run_dir) if run_dir.exists() else None
    from stable_baselines3.common.vec_env import SubprocVecEnv
    import importlib.util
    run_dir.mkdir(parents=True, exist_ok=True)
    if not lf.exists():
        lin['created'] = time.strftime('%Y-%m-%dT%H:%M:%S')
        lf.write_text(json.dumps(lin, indent=1, default=float) + '\n')
    stamp = time.strftime('%Y%m%d_%H%M%S')
    model, venv, cfg_d, info, (init_stem, H) = build(root, a.branch, cfg, run_dir, T['n_envs'], SubprocVecEnv, T['seed'], resume_stem=resume, init=init)
    state = None
    if resume:
        n_ck = int(model.num_timesteps)
        sf = run_dir / 'v11_state.json'
        state = json.loads(sf.read_text()) if sf.exists() else None
        if state:
            state['checkpoints'] = [c for c in state['checkpoints'] if c['steps'] <= n_ck]
            if state.get('best') and state['best']['steps'] > n_ck:
                state['best'] = None
            state.setdefault('resumes', []).append({'from': resume.name, 'steps': n_ck, 'at': stamp})
    if not resume:                                      # HANDOFF: verify the fork before any optimisation
        par_ok = fork_parity(model, init_stem, cfg_d, cfg)
        print(f"[V11 {a.branch}] fork parity vs init {Path(str(init_stem)).name}: {json.dumps(par_ok)}", flush=True)
        L = json.loads(lf.read_text())
        L.setdefault('fork_parity', []).append({**par_ok, 'at': stamp})
        lf.write_text(json.dumps(L, indent=1, default=float) + '\n')
        if not par_ok['ok']:
            raise SystemExit(f'[V11 {a.branch}] FORK PARITY FAILED - the built model does not reproduce its init; nothing trained')
    (run_dir / 'config_v2.json').write_text(json.dumps(cfg_d, indent=1))
    (run_dir / f'run_info_{stamp}.json').write_text(json.dumps({**info, 'argv': sys.argv, 'pid': os.getpid(), 'started': stamp, 'budget': max_steps}, indent=1, default=str) + '\n')
    spec = importlib.util.spec_from_file_location('v4_train', C11.PKG / 'repo' / 'scripts' / 'v4_train.py')
    v4 = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(v4)
    every = 10 ** 12 if a.no_monitor else (a.monitor_every or T['monitor_every'])
    sched = Schedule(root, run_dir, cfg, max_steps, T['workers'], every, a.monitor_seeds or T['monitor_seeds'], init_stem, H, str(cfg_path), state=state)
    if a.no_monitor:
        sched._write = lambda: None
    sched.health = v4.PPOHealth(model, run_dir, kl_max=T['ppo']['kl_stop'])
    n0 = int(model.num_timesteps)
    print(f"[V11 {a.branch}] {time.strftime('%Y-%m-%d %H:%M:%S')} {info['label']} | {'RESUME from ' + resume.name if resume else 'HANDOFF from ' + info['init_how']} "
          f"({info['init']}, sha {info['init_sha256'][:12]}) | clearance target {1000 * H:.0f} mm | terms {info['terms']} | steps {n0:,} -> {max_steps:,}", flush=True)
    t0 = time.time()
    try:
        model.learn(total_timesteps=max(1, max_steps - n0), callback=[Warmup(cfg['handoff']['critic_warmup']), sched], reset_num_timesteps=False)
    finally:
        try:
            venv.close()
        except Exception:                                    # noqa: BLE001
            pass
        sched._write()
        hours = (time.time() - t0) / 3600
        rate = (int(model.num_timesteps) - n0) / max(time.time() - t0, 1e-6)
        print(f'[V11 {a.branch}] {int(model.num_timesteps):,} steps, {hours:.2f} h this session, {rate:.0f} steps/s', flush=True)
        finished = sched.stop_kind in ('budget', 'severe', 'ppo') or int(model.num_timesteps) >= max_steps
        if a.no_monitor:
            (run_dir / 'BENCH.json').write_text(json.dumps({'steps': int(model.num_timesteps) - n0, 'seconds': time.time() - t0, 'steps_per_s': rate}) + '\n')
        elif finished:
            done = {'branch': a.branch, 'stopped': sched.stop, 'stop_kind': sched.stop_kind, 'steps': int(model.num_timesteps), 'budget': max_steps,
                    'hours_last_session': hours, 'steps_per_s_last_session': rate, 'best': sched.state['best'], 'finished': time.strftime('%Y-%m-%dT%H:%M:%S')}
            (run_dir / 'DONE.json').write_text(json.dumps(done, indent=1, default=float) + '\n')
            print(f'[V11 {a.branch}] DONE {json.dumps(done, default=float)}', flush=True)


if __name__ == '__main__':
    main()
