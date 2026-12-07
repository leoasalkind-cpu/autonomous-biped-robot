#!/usr/bin/env python3
"""BlueBot Walk V12 training, one arm (SIMULATION ONLY).

    .venv/bin/python experiments/walk_v12/v12/train12.py --run <tag> --arm AL|CL|AC
    .venv/bin/python experiments/walk_v12/v12/train12.py --run DRY --arm AC --max-steps 30000 --monitor-every 10000 --monitor-seeds 1   # tests

HANDOFF (identical for every arm): actor + critic + log-std from the frozen parent (V11 V9B-C1 1500k); fresh Adam; constant lr; fresh reward
normaliser; critic warm-up (actor frozen) handoff.critic_warmup steps; step counter 0; training seed train.seed for every arm. Before any
optimisation: fork parity (weights identical; 300-tick closed-loop V12Env rollout with the lift at 0 reproduces the parent's actions exactly).
CURRICULUM (CL, AC): stage k trains clearance target H_k (results/feasibility.json ladder) with the swing lift ff(H_k) ramped in over
curriculum.ff_ramp_steps; at every monitor (DEV seeds x 2 placements x low / normal grip, 10 s) the GRADUATION criteria (config12
curriculum.graduate, every grip) are checked; passing (after the ramp) advances to H_{k+1} from the next rollout. AL keeps H = 25 mm, no lift.
MONITOR + SELECTION: score12 on the common 25 mm basis; ELIGIBLE = stops <= parent + select.max_stop_increase AND travel >= select.min_travel_frac
x parent per grip; best.json = highest mean score12 among eligible (checkpoint_0k = the parent). Each checkpoint writes <ck>_v12.json with its
controller (swing lift actually applied) and stage. RESUME: rerun the same command (latest complete checkpoint, state, stage, ramp restored).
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
import common12 as C12  # noqa: E402
import eval12 as E12  # noqa: E402
from stable_baselines3.common.callbacks import BaseCallback  # noqa: E402

SEVERE = 0.5


def ladder(cfg, arm, feas):
    A = cfg['arms'][arm]
    if not A['curriculum']:
        return [(cfg['curriculum']['al_target_m'], 0.0)]
    return [(H, C12.ff_for(feas, H)) for H in C12.milestones(cfg, feas)]


def build(cfg, arm, run_dir, n_envs, vec_cls, seed, H0, resume_stem=None):
    import pickle
    from stable_baselines3 import PPO
    from stable_baselines3.common.vec_env import VecNormalize
    from env_v12 import make_env
    P = cfg['train']['ppo']
    cfg_d = C12.cfg_d_for(cfg, arm, H0, 0.0)
    venv = VecNormalize(vec_cls([make_env(cfg_d, i, seed) for i in range(n_envs)]), norm_obs=False, norm_reward=True, gamma=P['gamma'])
    ppo = {'learning_rate': P['lr'], 'clip_range': P['clip'], 'target_kl': P['kl'], 'n_epochs': P['epochs'], 'n_steps': max(1, P['rollout'] // n_envs),
           'batch_size': P['batch'], 'gamma': P['gamma'], 'gae_lambda': P['lambda'], 'ent_coef': 0.0, 'vf_coef': 0.5, 'max_grad_norm': 1.0}
    src = (str(resume_stem) + '.zip') if resume_stem else str(C12.parent_stem(cfg)) + '.zip'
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
    C12.push_state(venv)
    return model, venv, cfg_d, ppo, src


def fork_parity(model, cfg_d, cfg, ticks=300):
    import torch as th
    from stable_baselines3 import PPO
    from env_v12 import V12Env
    ref = PPO.load(str(C12.parent_stem(cfg)) + '.zip', device='cpu')
    a, b = ref.policy.state_dict(), model.policy.state_dict()
    w_diff = max(float((a[k].float() - b[k].float()).abs().max()) if a[k].numel() else 0.0 for k in a)
    env = V12Env(cfg_d)
    C12.push_state(env)
    env.set_eval('v7_cad', C12.EVAL_KG, 'pi', 0.62)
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
    def __init__(self, cfg, cfg_path, arm, run_dir, max_steps, workers, every, n_seeds, lad, state=None):
        super().__init__()
        self.cfg, self.cfg_path, self.arm, self.dir = cfg, cfg_path, arm, Path(run_dir)
        self.max_steps, self.workers, self.every, self.n_seeds, self.lad = int(max_steps), workers, int(every), int(n_seeds), lad
        self.pool, self.base_rows, self.health, self.stop, self.stop_kind = None, None, None, None, None
        self.state = state or {'checkpoints': [], 'best': None, 'resumes': [], 'stage': 0, 'stage_start': 0, 'stages': [{'k': 0, 'H': lad[0][0], 'ff_m': lad[0][1], 'from_steps': 0}]}
        self.gain_pushed = None
        self.grips = tuple(cfg['eval']['rank_grips'])
        self.G = cfg['curriculum']['graduate']
        self.ramp = int(cfg['curriculum']['ff_ramp_steps'])

    # -- stage / lift
    def stage(self):
        return self.lad[self.state['stage']]

    def gain(self, n=None):
        H, ff = self.stage()
        if ff <= 0:
            return 1.0
        n = int(self.num_timesteps) if n is None else n
        return float(np.clip((n - self.state['stage_start']) / max(self.ramp, 1), 0.0, 1.0))

    def push(self, force=False):
        H, ff = self.stage()
        g = round(self.gain(), 3)
        if force or g != self.gain_pushed:
            self.training_env.env_method('set_stage', H, ff, g)
            self.gain_pushed = g

    def controller(self):
        H, ff = self.stage()
        return {'stage': self.state['stage'], 'H_m': H, 'ff_m_nominal': ff, 'ff_gain': self.gain(), 'ff_m_applied': ff * self.gain()}

    def _on_training_start(self):
        (self.dir / 'checkpoints').mkdir(parents=True, exist_ok=True)
        self.push(force=True)
        new = not (self.dir / 'episodes_train.csv').exists()
        self.ep_f = open(self.dir / 'episodes_train.csv', 'a', newline='')
        self.ep_w = csv.writer(self.ep_f)
        self.cols = ['band', 'mu', 'stopped', 'stop', 'travel_m', 'r_total', 'r_walk', 'r11_pen_clear', 'r11_pen_straight', 'r11_pen_width', 'r11_pen_lean',
                     'r12_pen_cm', 'r11_pen_stop_charge', 'xt_final_m', 'slide9_mm', 'cm_lean_mean_deg', 'ff_m', 'ff_gain', 'clear_target_m', 'ret_success']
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
            self.pool = E12.pool(self.workers)
        s = E12.seeds(self.cfg, 'DEV', self.n_seeds)
        sec = self.cfg['episode']['walk_ticks'] * 0.02
        if self.base_rows is None:
            self.base_rows = {g: E12.evaluate({'PARENT': (str(C12.parent_stem(self.cfg)) + '.zip', 0.0)}, g, s, self.pool, 0.025, sec, self.cfg, cfg_path=self.cfg_path)
                              for g in self.grips}
        ctl = self.controller() if stem else {'stage': 0, 'H_m': self.lad[0][0], 'ff_m_nominal': 0.0, 'ff_gain': 0.0, 'ff_m_applied': 0.0}
        rec = {'checkpoint': 'checkpoint_0k' if stem is None else Path(stem).name, 'steps': 0 if stem is None else int(self.num_timesteps), **ctl}
        eligible, severe, why, scores, grad, gwhy = True, False, [], [], True, []
        cand = 'PARENT' if stem is None else 'CAND'
        S = self.cfg['select']
        H = ctl['H_m']
        hk = {0.020: 'hit20', 0.025: 'hit25', 0.035: 'hit35', 0.050: 'hit50'}[round(H, 3)]
        for g in self.grips:
            rows = self.base_rows[g] + ([] if stem is None else E12.evaluate({'CAND': (f'{stem}.zip', ctl['ff_m_applied'])}, g, s, self.pool, 0.025, sec, self.cfg, cfg_path=self.cfg_path))
            c, b = E12.summarize(rows, cand), E12.summarize(rows, 'PARENT')
            rec[g] = {'cand': c, 'parent': b}
            scores.append(c['score12'])
            if c['stopped'] > b['stopped'] + S['max_stop_increase'] + 1e-9:
                eligible = False
                why.append(f"{g} stops {c['stopped']:.2f} > parent {b['stopped']:.2f} + {S['max_stop_increase']}")
            if c['travel_m'] < S['min_travel_frac'] * b['travel_m'] - 1e-9:
                eligible = False
                why.append(f"{g} travel {1000 * c['travel_m']:.0f} < {S['min_travel_frac']} x parent {1000 * b['travel_m']:.0f} mm")
            if c['stopped'] > b['stopped'] + SEVERE:
                severe = True
            # graduation at the current milestone (this grip)
            weak_hit = min(c[f'{hk}_L'], c[f'{hk}_R'])
            G = self.G
            checks = {f'weak {hk} >= {G["weak_hitH_min"]}': weak_hit >= G['weak_hitH_min'],
                      f'weak forward landing >= {G["weak_fwd_landing_min"]}': c['weak_fwd_landing'] >= G['weak_fwd_landing_min'],
                      f'toe share <= {G["weak_toe_share_max"]}': c['weak_toe_share'] <= G['weak_toe_share_max'],
                      'slip <= parent x ratio + allow': c['slip_rate'] <= b['slip_rate'] * G['slip_ratio_max'] + G['slip_allow_mmps'],
                      'stops <= parent + max': c['stopped'] <= b['stopped'] + G['stop_increase_max'] + 1e-9}
            rec[g]['graduation'] = {'weak_hit_at_H': weak_hit, **{k: bool(v) for k, v in checks.items()}}
            if not all(checks.values()):
                grad = False
                gwhy += [f'{g}: {k}' for k, v in checks.items() if not v]
        rec['score'] = float(np.mean(scores))
        rec['score_parent'] = float(np.mean([rec[g]['parent']['score12'] for g in self.grips]))
        rec['verdict'] = 'SEVERE' if severe else 'ELIGIBLE' if eligible else 'NOT_ELIGIBLE'
        rec['why'] = why
        rec['graduates'] = bool(stem is not None and grad and self.gain() >= 1.0)
        rec['graduation_fail'] = gwhy if stem is not None else []
        return rec

    def _save(self):
        n = int(self.num_timesteps)
        stem = self.dir / 'checkpoints' / f'checkpoint_{n // 1000}k'
        self.model.save(str(stem) + '.zip', exclude=['train'])
        self.training_env.save(str(stem) + '_vecnormalize.pkl')
        Path(str(stem) + '_config.json').write_text((Path(str(C12.parent_stem(self.cfg)) + '_config.json')).read_text())
        Path(str(stem) + '_v12.json').write_text(json.dumps({'arm': self.arm, 'steps': n, **self.controller(),
                                                             'note': 'ff_m_applied = the simulation-only swing lift this checkpoint was trained with at save time '
                                                                     '(a CONTROLLER DIFFERENCE vs the parent when > 0)'}, indent=1) + '\n')
        return stem

    def _record(self, rec):
        self.state['checkpoints'].append(rec)
        g0 = self.grips
        txt = ' | '.join(f"{g}: travel {rec[g]['cand']['travel_m']:.3f} stops {rec[g]['cand']['stopped']:.2f} clear L/R {rec[g]['cand']['clear_med_mm_L']:.0f}/"
                         f"{rec[g]['cand']['clear_med_mm_R']:.0f} hit20/25 weak {rec[g]['cand']['weak_hit20']:.2f}/{rec[g]['cand']['weak_hit25']:.2f} toe "
                         f"{rec[g]['cand']['weak_toe_share']:.3f} slip {rec[g]['cand']['slip_rate']:.1f} width L/R {rec[g]['cand']['width_ratio_L']:.2f}/"
                         f"{rec[g]['cand']['width_ratio_R']:.2f} lean L/R {rec[g]['cand']['lean_dev_deg_L']:.1f}/{rec[g]['cand']['lean_dev_deg_R']:.1f} cm "
                         f"{rec[g]['cand']['cm_lean_mean_deg']:.1f}" for g in g0)
        print(f"[V12 {self.arm} {rec['checkpoint']} {time.strftime('%H:%M:%S')}] {rec['verdict']} | score12 {rec['score']:.3f} (parent {rec['score_parent']:.3f}) | "
              f"H {1000 * rec['H_m']:.0f} mm lift {1000 * rec['ff_m_applied']:.1f} mm | {txt}" + (f" | {'; '.join(rec['why'])}" if rec['why'] else '')
              + (' | GRADUATES' if rec['graduates'] else ''), flush=True)
        if rec['verdict'] == 'SEVERE':
            self.stop, self.stop_kind = 'severe: ' + '; '.join(rec['why']), 'severe'
            return
        if rec['verdict'] == 'ELIGIBLE':
            best = self.state['best']
            if best is None or rec['score'] > best['score']:
                self.state['best'] = {'checkpoint': rec['checkpoint'], 'score': rec['score'], 'steps': rec['steps'], 'ff_m_applied': rec['ff_m_applied'], 'H_m': rec['H_m'],
                                      'stage': rec['stage']}
                (self.dir / 'best.json').write_text(json.dumps(self.state['best'], indent=1) + '\n')
        if rec['graduates'] and self.state['stage'] + 1 < len(self.lad):
            k = self.state['stage'] + 1
            self.state['stage'], self.state['stage_start'] = k, int(self.num_timesteps)
            self.state['stages'].append({'k': k, 'H': self.lad[k][0], 'ff_m': self.lad[k][1], 'from_steps': int(self.num_timesteps)})
            print(f"[V12 {self.arm}] GRADUATED at {int(self.num_timesteps):,} steps -> milestone {1000 * self.lad[k][0]:.0f} mm (swing lift {1000 * self.lad[k][1]:.0f} mm, "
                  f"ramped over {self.ramp:,} steps)", flush=True)
            self.push(force=True)
        elif rec['graduates']:
            self.state.setdefault('top_graduated', []).append({'H': rec['H_m'], 'steps': rec['steps']})
            last = max([r.get('steps', 0) for r in self.state.get('rescreens', [])] or [-10 ** 9])
            due = int(self.num_timesteps) - last >= 1_000_000                # at most one re-screen per 1M steps
            ext = self.rescreen(rec) if (self.cfg['arms'][self.arm]['curriculum'] and due) else None
            if ext:
                self.lad.append(ext)
                self.state['ladder'] = [list(x) for x in self.lad]
                k = self.state['stage'] + 1
                self.state['stage'], self.state['stage_start'] = k, int(self.num_timesteps)
                self.state['stages'].append({'k': k, 'H': ext[0], 'ff_m': ext[1], 'from_steps': int(self.num_timesteps), 'via': 'rescreen with the trained checkpoint'})
                print(f"[V12 {self.arm}] RE-SCREEN PASSED: milestone {1000 * ext[0]:.0f} mm added (swing lift {1000 * ext[1]:.0f} mm, ramped over {self.ramp:,} steps)", flush=True)
                self.push(force=True)
            else:
                print(f"[V12 {self.arm}] milestone {1000 * rec['H_m']:.0f} mm passed; top of the demonstrated-feasible ladder (re-screen: no further milestone feasible)", flush=True)

    def rescreen(self, rec):
        """the frozen feasibility rule re-applied to the TRAINED checkpoint for the next config milestone (kinematic reach as frozen; dynamic test on
        FEAS seeds x 2 placements x low / normal, 10 s, lift L applied in full): returns (H, ff_m) for the smallest passing lift, else None."""
        M = self.cfg['curriculum']['milestones_m']
        nxt = [H for H in M if H > rec['H_m'] + 1e-9]
        if not nxt:
            return None
        H = nxt[0]
        F = self.cfg['feasibility']
        feas = json.loads((self.dir.parent / 'feasibility.json').read_text())
        stem = str(self.dir / 'checkpoints' / rec['checkpoint'])
        log = {'H': H, 'checkpoint': rec['checkpoint'], 'steps': int(self.num_timesteps), 'tried': []}
        s = E12.seeds(self.cfg, 'FEAS', F['seeds'])
        base = None
        for t in feas['milestones'][f'{1000 * H:.0f}']['tried']:
            if not t['kin_ok']:
                continue
            L = t['lift_mm'] / 1000
            rows = []
            pols = {'CAND': (stem + '.zip', L)}
            if base is None:
                pols['CAND0'] = (stem + '.zip', 0.0)
            for g in self.grips:
                rows += E12.evaluate(pols, g, s, self.pool, 0.025, 10.0, self.cfg, cfg_path=self.cfg_path)
            if base is None:
                base = E12.summarize(rows, 'CAND0')
            c = E12.summarize(rows, 'CAND')
            weak_med = min(c['clear_med_mm_L'], c['clear_med_mm_R'])
            ok = (c['stopped'] <= base['stopped'] + F['max_stop_increase'] + 1e-9 and c['bilateral'] >= F['min_bilateral'] and weak_med >= F['min_weak_med_frac'] * 1000 * H)
            log['tried'].append({'lift_mm': t['lift_mm'], 'stops': c['stopped'], 'stops_no_lift': base['stopped'], 'bilateral': c['bilateral'], 'weak_med_mm': weak_med, 'ok': ok})
            print(f"[V12 {self.arm}] re-screen {1000 * H:.0f} mm with lift {t['lift_mm']} mm: stops {c['stopped']:.2f} (no lift {base['stopped']:.2f}) bilateral {c['bilateral']:.2f} "
                  f"weak median {weak_med:.1f} mm -> {'PASS' if ok else 'fail'}", flush=True)
            if ok:
                self.state.setdefault('rescreens', []).append(log)
                return (H, L)
            if c['stopped'] > base['stopped'] + F['max_stop_increase']:
                break                                                   # more lift only adds stops (monotone in the preflight)
        self.state.setdefault('rescreens', []).append(log)
        return None

    def _write(self):
        self.state.update({'stopped': self.stop, 'stop_kind': self.stop_kind, 'steps': int(self.num_timesteps), 'updated': time.time(), 'controller_now': self.controller()})
        (self.dir / 'v12_state.json').write_text(json.dumps(self.state, indent=1, default=float) + '\n')
        sub = ['score12', 'stopped', 'travel_m', 'weak_hit20', 'weak_hit25', 'clear_med_mm_L', 'clear_med_mm_R', 'weak_toe_share', 'weak_fwd_landing', 'slip_rate',
               'width_ratio_L', 'width_ratio_R', 'lean_dev_deg_L', 'lean_dev_deg_R', 'cm_lean_mean_deg', 'xt_final_abs_m', 'bilateral']
        with open(self.dir / 'monitor.csv', 'w', newline='') as fh:
            w = csv.writer(fh)
            w.writerow(['checkpoint', 'steps', 'verdict', 'score', 'score_parent', 'H_mm', 'ff_applied_mm', 'graduates'] + [f'{g}_{k}' for g in self.grips for k in sub])
            for r in self.state['checkpoints']:
                w.writerow([r['checkpoint'], r['steps'], r['verdict'], r['score'], r['score_parent'], 1000 * r['H_m'], 1000 * r['ff_m_applied'], r.get('graduates')]
                           + [r[g]['cand'][k] for g in self.grips for k in sub])

    def _on_rollout_start(self):
        self.push()

    def _on_step(self):
        if self.health is not None and self.health.reason and not self.stop:
            self.stop, self.stop_kind = self.health.reason, 'ppo'
        for info in self.locals.get('infos', []):
            v = info.get('v9')
            if v:
                v = dict(v, clear_target_m=v.get('clear_target_m'))
                self.ep_w.writerow([int(self.num_timesteps)] + [(round(v[k], 4) if isinstance(v.get(k), float) else v.get(k, '')) for k in self.cols])
                for k in ('stopped', 'travel_m', 'r_total', 'r11_pen_clear', 'r11_pen_width', 'r11_pen_lean', 'r12_pen_cm', 'cm_lean_mean_deg'):
                    x = v.get(k, float('nan'))
                    if isinstance(x, (int, float)) and np.isfinite(x):
                        self.logger.record_mean(f'v12_ep/{k}', float(x))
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
            print(f'[V12 {self.arm}] STOPPING ({self.stop_kind}): {self.stop}', flush=True)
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
                ok = 'policy.pth' in f.namelist() and f.testzip() is None
        except Exception:                                     # noqa: BLE001
            ok = False
        if ok and all(Path(str(stem) + s).exists() for s in ('_vecnormalize.pkl', '_config.json', '_v12.json')):
            return stem
        print(f'[V12 {run_dir.name}] skipping incomplete {z.name}', flush=True)
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--run', required=True)
    ap.add_argument('--arm', required=True, choices=C12.ARMS)
    ap.add_argument('--max-steps', type=int)
    ap.add_argument('--monitor-every', type=int)
    ap.add_argument('--monitor-seeds', type=int)
    ap.add_argument('--n-envs', type=int)
    ap.add_argument('--workers', type=int)
    ap.add_argument('--no-monitor', action='store_true', help='benchmark only')
    ap.add_argument('--force-graduate-at', type=int, default=None, help='(tests only) treat the first monitor at/after N steps as graduating')
    a = ap.parse_args()
    root = C12.RUNS / a.run
    cfg_path = root / 'config_used.json'
    if not cfg_path.exists():
        raise SystemExit(f'{root}: no frozen config (run_v12.sh freezes config12.json + feasibility + rules into the run first)')
    cfg = C12.load_config(cfg_path)
    feas = json.loads((root / 'feasibility.json').read_text())
    lad = ladder(cfg, a.arm, feas)
    T = cfg['train']
    max_steps = a.max_steps or json.loads((root / 'budget.json').read_text())['steps']
    run_dir = root / a.arm
    if (run_dir / 'DONE.json').exists():
        print(f'[V12 {a.arm}] DONE.json present - complete, skipped', flush=True)
        return
    lin = {'arm': a.arm, 'label': cfg['arms'][a.arm]['label'], 'init': cfg['parent']['stem'] + '.zip', 'init_sha256': C12.sha(str(C12.parent_stem(cfg)) + '.zip'),
           'ladder': [{'H_m': H, 'ff_m': ff} for H, ff in lad], 'budget_steps': max_steps, 'seed': T['seed'], 'config_sha256': C12.sha(cfg_path),
           'feasibility_sha256': C12.sha(root / 'feasibility.json'), 'handoff': cfg['handoff']}
    if lin['init_sha256'] != cfg['parent']['zip_sha256']:
        raise SystemExit(f"parent sha256 {lin['init_sha256']} != frozen {cfg['parent']['zip_sha256']}")
    lf = run_dir / 'lineage.json'
    if lf.exists():
        old = json.loads(lf.read_text())
        bad = [k for k in ('init_sha256', 'ladder', 'budget_steps', 'config_sha256', 'feasibility_sha256') if old.get(k) != lin.get(k)]
        if bad:
            raise SystemExit(f'[V12 {a.arm}] RESUME REFUSED: lineage changed {bad}')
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
        sf = run_dir / 'v12_state.json'
        state = json.loads(sf.read_text()) if sf.exists() else None
    if state and state.get('ladder'):
        lad = [tuple(x) for x in state['ladder']]
    H0 = lad[state['stage']][0] if state else lad[0][0]
    model, venv, cfg_d, ppo, src = build(cfg, a.arm, run_dir, a.n_envs or T['n_envs'], SubprocVecEnv, T['seed'], H0, resume_stem=resume)
    if resume and state:
        n_ck = int(model.num_timesteps)
        state['checkpoints'] = [c for c in state['checkpoints'] if c['steps'] <= n_ck]
        if state.get('best') and state['best']['steps'] > n_ck:
            state['best'] = None
        st = [s for s in state['stages'] if s['from_steps'] <= n_ck]
        state['stages'], state['stage'], state['stage_start'] = st, st[-1]['k'], st[-1]['from_steps']
        state.setdefault('resumes', []).append({'from': resume.name, 'steps': n_ck, 'at': stamp})
    if not resume:
        par = fork_parity(model, cfg_d, cfg)
        print(f'[V12 {a.arm}] fork parity vs parent: {json.dumps(par)}', flush=True)
        L = json.loads(lf.read_text())
        L.setdefault('fork_parity', []).append({**par, 'at': stamp})
        lf.write_text(json.dumps(L, indent=1, default=float) + '\n')
        if not par['ok']:
            raise SystemExit(f'[V12 {a.arm}] FORK PARITY FAILED - nothing trained')
    (run_dir / f'run_info_{stamp}.json').write_text(json.dumps({'arm': a.arm, 'loaded_from': src, 'resumed': bool(resume), 'ppo': ppo, 'argv': sys.argv,
                                                                'pid': os.getpid(), 'budget': max_steps, 'simulation_only': True}, indent=1, default=str) + '\n')
    spec = importlib.util.spec_from_file_location('v4_train', C12.PKG / 'repo' / 'scripts' / 'v4_train.py')
    v4 = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(v4)
    every = 10 ** 12 if a.no_monitor else (a.monitor_every or T['monitor_every'])
    sched = Schedule(cfg, str(cfg_path), a.arm, run_dir, max_steps, a.workers or T['workers'], every, a.monitor_seeds or T['monitor_seeds'], lad, state=state)
    if a.force_graduate_at is not None:
        orig = sched.evaluate_checkpoint

        def forced(stem, _o=orig):
            r = _o(stem)
            if stem is not None and int(sched.num_timesteps) >= a.force_graduate_at and sched.gain() >= 1.0:
                r['graduates'] = True
                r['graduation_fail'] = ['(TEST: forced)']
            return r
        sched.evaluate_checkpoint = forced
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
    print(f"[V12 {a.arm}] {time.strftime('%Y-%m-%d %H:%M:%S')} {cfg['arms'][a.arm]['label']} | {'RESUME from ' + resume.name if resume else 'HANDOFF from parent'} "
          f"| ladder {[(round(1000 * H), round(1000 * ff)) for H, ff in lad]} (H mm, lift mm) | steps {n0:,} -> {max_steps:,}", flush=True)
    t0 = time.time()
    try:
        model.learn(total_timesteps=max(1, max_steps - n0), callback=[Warmup(cfg['handoff']['critic_warmup']), sched], reset_num_timesteps=False)
    finally:
        try:
            venv.close()
        except Exception:                                    # noqa: BLE001
            pass
        sched._write()
        rate = (int(model.num_timesteps) - n0) / max(time.time() - t0, 1e-6)
        print(f'[V12 {a.arm}] {int(model.num_timesteps):,} steps, {(time.time() - t0) / 3600:.2f} h this session, {rate:.0f} steps/s', flush=True)
        finished = sched.stop_kind in ('budget', 'severe', 'ppo') or int(model.num_timesteps) >= max_steps
        if a.no_monitor:
            (run_dir / 'BENCH.json').write_text(json.dumps({'steps': int(model.num_timesteps) - n0, 'seconds': time.time() - t0, 'steps_per_s': rate}) + '\n')
        elif finished:
            done = {'arm': a.arm, 'stopped': sched.stop, 'stop_kind': sched.stop_kind, 'steps': int(model.num_timesteps), 'budget': max_steps, 'best': sched.state['best'],
                    'stages': sched.state['stages'], 'finished': time.strftime('%Y-%m-%dT%H:%M:%S')}
            (run_dir / 'DONE.json').write_text(json.dumps(done, indent=1, default=float) + '\n')
            print(f'[V12 {a.arm}] DONE {json.dumps(done, default=float)}', flush=True)


if __name__ == '__main__':
    main()
