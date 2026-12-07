#!/usr/bin/env python3
"""BlueBot Walk V7 training (SIMULATION ONLY; the user launches it, nothing starts automatically).

    .venv/bin/python experiments/walk_v7/v7/v7_train.py --run-dir experiments/walk_v7/runs/v7_A
    .venv/bin/python experiments/walk_v7/v7/v7_train.py --run-dir /tmp/x --dry-run        # builds and checks, stops BEFORE any PPO update

WHAT TRAINS: one new residual e on top of the frozen V06-B3-A 300K composite (env_v7.V7Env):
    a = clip(a_V05A + w d_A2 + (1 - w) r_B3A + K7 e, -1, 1),  K7 = 0.5
  e = V06-B3-A 300K's learner network (actor + critic + reward normaliser) with the actor OUTPUT LAYER ZEROED -> e = 0 at step 0,
  so V7 starts as V06-B3-A exactly (v7_preflight.py proves it on identical inputs). Applied exploration std 0.08 action units
  (V06-B3's), i.e. learner std 0.16 at K7 0.5.
WHAT IS FIXED (first experiment, so the result can be interpreted): V06-B3-A's environment and reward, gait reference, the V05 speed
  ramp (0.01 x v / 0.05 m/s^2; target-focused cruise speeds, 60 % exactly 0.070), servo / bus model, every randomization and stop
  rule, PPO settings (lr 3e-5, clip 0.1, target KL 0.01, 10 epochs, 8 x 1024 rollout, batch 1024). ONLY the robot mass changes:
  1.755-1.855 kg with the measured LiDAR / camera / cover placements (common.MASS) instead of V06's 1.66-1.76 kg.

MONITORING (every 50k steps; seed block V7_DEV, never used for the baseline V7_BASE or the reserved V7_FINAL):
  the checkpoint and V06-B3-A (cached) on the SAME 1.806 kg episodes: 16 seeds x {v7_shell, v7_cad} x {native 0.070 ramp, Pi 0.025 profile}.
  score = mean walk_score over both profiles (v7_eval: travel, stops, Pi-limit trips, shuffling, toe drag, pitch peaks; barely moving ~0).
  SAFE   = stops and Pi-limit trips <= V06 + 0.05 on each profile, |forward| and |backward| pitch peaks in the first two steps no more than
           1.0 deg above V06's, travel ratio >= 0.85 x V06's (no 'stay upright by not walking').
  SEVERE = stops or Pi-limit trips > V06 + 0.15 on either profile -> stop now.
  2 consecutive non-SAFE checkpoints -> stop. best_safe.json = highest-score SAFE checkpoint (never overwritten by a worse one).
  PLATEAU: no best-safe improvement > 0.01 for 300k steps after 500k -> stop. PPO health: median approx-KL > 0.04 over 20 updates or
  explained variance < 0 for 10 updates -> stop. Budget --max-steps (default 1.5M; 100k .. 3M). Nothing is ever deleted.
"""
import argparse
import csv
import json
import math
import os
import pickle
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as CM  # noqa: E402
import v7_eval as VE  # noqa: E402
from stable_baselines3.common.callbacks import BaseCallback  # noqa: E402

PPO_ = dict(lr=3e-5, clip=0.1, kl=0.01, epochs=10, rollout=8192, batch=1024)
MON = dict(every=50_000, n=16, safe_margin=0.05, severe_margin=0.15, pitch_margin=1.0, travel_frac=0.85, bad_in_row=2,
           plateau_after=500_000, plateau_window=300_000, plateau_eps=0.01)
KL_MAX = 0.04
MAX_DEFAULT = 1_500_000


def learner_std():
    return CM.PPO_STD_APPLIED / CM.K7


def build(run_dir, n_envs, vec_cls, seed=0):
    import torch as th
    from stable_baselines3 import PPO
    from stable_baselines3.common.vec_env import VecNormalize
    from env_v7 import make_env
    pf = CM.PARENT_FILES
    for k, f in pf.items():
        if not f.exists():
            raise SystemExit(f'missing parent file {f}')
    cfg_d = CM.v7_config()
    venv = VecNormalize(vec_cls([make_env(cfg_d, i, seed) for i in range(n_envs)]), norm_obs=False, norm_reward=True, gamma=0.99)
    ppo = {'learning_rate': PPO_['lr'], 'clip_range': PPO_['clip'], 'target_kl': PPO_['kl'], 'n_epochs': PPO_['epochs'],
           'n_steps': max(1, PPO_['rollout'] // n_envs), 'batch_size': PPO_['batch'], 'gamma': 0.99, 'gae_lambda': 0.95, 'ent_coef': 0.0,
           'vf_coef': 0.5, 'max_grad_norm': 1.0}
    model = PPO.load(str(pf['b3a_zip']), env=venv, device='cpu', tensorboard_log=str(run_dir) if run_dir else None, custom_objects=ppo)
    with open(pf['b3a_vecnormalize'], 'rb') as f:
        venv.ret_rms = pickle.load(f).ret_rms                       # V06-B3-A's reward normaliser
    with open(pf['v05a_vecnormalize'], 'rb') as f:
        venv.clip_reward = float(pickle.load(f).clip_reward)
    import v06_startup as S
    S.zero_actor_output(model.policy)                               # e = 0 at step 0 (V7 = V06-B3-A)
    with th.no_grad():
        model.policy.log_std.fill_(math.log(learner_std()))
    CM.push_state(venv)
    info = {'experiment': 'BlueBot Walk V7 (first experiment: mass only)', 'parent': 'V06-B3-A 300K composite (frozen)',
            'init': f"{pf['b3a_zip']} with action_net zeroed; critic + reward normaliser kept", 'k7': CM.K7,
            'learner_std': learner_std(), 'applied_std': CM.PPO_STD_APPLIED, 'ppo': ppo, 'mass': CM.MASS, 'measured': CM.MEAS,
            'monitor': MON, 'parent_files': {k: str(v) for k, v in pf.items()}, 'parent_sha256': {k: CM.sha(v) for k, v in pf.items()},
            'simulation_only': True}
    return model, venv, cfg_d, info


class V7Schedule(BaseCallback):
    def __init__(self, run_dir, cfg_d, max_steps, workers=8):
        super().__init__()
        self.dir, self.cfg_d, self.max_steps, self.workers = Path(run_dir), cfg_d, int(max_steps), workers
        self.pool, self.base_rows, self.health, self.stop, self.stop_kind = None, None, None, None, None
        self.next_ck = MON['every']
        self.state = {'checkpoints': [], 'best_safe': None, 'best_hist': [], 'bad_in_row': 0}

    def _on_training_start(self):
        (self.dir / 'checkpoints').mkdir(parents=True, exist_ok=True)

    def evaluate_checkpoint(self, stem):
        """-> record dict (also usable standalone by the preflight on the initial model)."""
        if self.pool is None:
            self.pool = VE.pool(self.workers)
        s = VE.seeds('V7_DEV', MON['n'])
        cand = f'V7:{stem}.zip'
        rows = {}
        for prof in VE.PROFILES:
            pols = [cand] + (['V06'] if self.base_rows is None or prof not in self.base_rows else [])
            r, _ = VE.evaluate(pols, prof, VE.MASS_1806, s, self.pool)
            if self.base_rows is None:
                self.base_rows = {}
            if prof not in self.base_rows:
                self.base_rows[prof] = [x for x in r if x['policy'] == 'V06']
            rows[prof] = [x for x in r if x['policy'] == cand] + self.base_rows[prof]
        rec = {'checkpoint': Path(stem).name, 'steps': int(self.num_timesteps) if getattr(self, 'model', None) is not None else 0}
        safe, severe, why = True, False, []
        for prof in VE.PROFILES:
            c, b = VE.summarize(rows[prof], cand, prof), VE.summarize(rows[prof], 'V06', prof)
            rec[prof] = {'cand': c, 'v06': b,
                         'paired': {k: VE.paired(rows[prof], cand, 'V06', prof, k) for k in ('walk_score', 'pitch_fwd_2s', 'pitch_back_2s', 'travel_ratio',
                                                                                              'clear_mm', 'drag_share', 'track_rms')}}
            for k in ('stopped', 'pi_trip'):
                if c[k] > b[k] + MON['safe_margin']:
                    safe = False
                    why.append(f'{prof} {k} {c[k]:.3f} > V06 {b[k]:.3f} + {MON["safe_margin"]}')
                if c[k] > b[k] + MON['severe_margin']:
                    severe = True
            if c['pitch_fwd_2s'] > b['pitch_fwd_2s'] + MON['pitch_margin']:
                safe = False
                why.append(f"{prof} forward pitch {c['pitch_fwd_2s']:.2f} > V06 {b['pitch_fwd_2s']:.2f} + {MON['pitch_margin']}")
            if -c['pitch_back_2s'] > -b['pitch_back_2s'] + MON['pitch_margin']:
                safe = False
                why.append(f"{prof} backward pitch {c['pitch_back_2s']:.2f} < V06 {b['pitch_back_2s']:.2f} - {MON['pitch_margin']}")
            if c['travel_ratio'] < MON['travel_frac'] * b['travel_ratio']:
                safe = False
                why.append(f"{prof} travel ratio {c['travel_ratio']:.2f} < {MON['travel_frac']} x V06 {b['travel_ratio']:.2f}")
        rec['score'] = 0.5 * (rec['native']['cand']['walk_score'] + rec['pi']['cand']['walk_score'])
        rec['score_v06'] = 0.5 * (rec['native']['v06']['walk_score'] + rec['pi']['v06']['walk_score'])
        rec['verdict'] = 'SEVERE' if severe else 'SAFE' if safe else 'NOT_SAFE'
        rec['why'] = why
        return rec

    def _save(self):
        n = int(self.num_timesteps)
        stem = self.dir / 'checkpoints' / f'checkpoint_{n // 1000}k'
        self.model.save(str(stem) + '.zip', exclude=['train'])
        self.training_env.save(str(stem) + '_vecnormalize.pkl')
        Path(str(stem) + '_config.json').write_text(json.dumps(self.cfg_d, indent=1))
        return stem

    def _checkpoint(self):
        stem = self._save()
        rec = self.evaluate_checkpoint(stem)
        n = rec['steps']
        self.state['checkpoints'].append(rec)
        nat, pi = rec['native'], rec['pi']
        print(f"[V7 {rec['checkpoint']}] {rec['verdict']} | score {rec['score']:.3f} (V06 {rec['score_v06']:.3f}) | "
              f"native: walk_ok {nat['cand']['walk_ok']:.2f} ({nat['v06']['walk_ok']:.2f}) stops {nat['cand']['stopped']:.2f} ({nat['v06']['stopped']:.2f}) "
              f"pitch +{nat['cand']['pitch_fwd_2s']:.1f}/{nat['cand']['pitch_back_2s']:.1f} (+{nat['v06']['pitch_fwd_2s']:.1f}/{nat['v06']['pitch_back_2s']:.1f}) "
              f"clear {nat['cand']['clear_mm']:.1f} ({nat['v06']['clear_mm']:.1f}) mm drag {nat['cand']['drag_share']:.2f} ({nat['v06']['drag_share']:.2f}) "
              f"travel {nat['cand']['travel_ratio']:.2f} ({nat['v06']['travel_ratio']:.2f}) | pi: walk_ok {pi['cand']['walk_ok']:.2f} ({pi['v06']['walk_ok']:.2f}) "
              f"stops {pi['cand']['stopped']:.2f} trips {pi['cand']['pi_trip']:.2f} pitch +{pi['cand']['pitch_fwd_2s']:.1f}/{pi['cand']['pitch_back_2s']:.1f} "
              f"(+{pi['v06']['pitch_fwd_2s']:.1f}/{pi['v06']['pitch_back_2s']:.1f}) travel {pi['cand']['travel_ratio']:.2f} ({pi['v06']['travel_ratio']:.2f})"
              + (f" | {'; '.join(rec['why'])}" if rec['why'] else ''), flush=True)
        if rec['verdict'] == 'SEVERE':
            self.stop, self.stop_kind = 'severe: ' + '; '.join(rec['why']), 'severe'
            return
        if rec['verdict'] == 'SAFE':
            self.state['bad_in_row'] = 0
            best = self.state['best_safe']
            if best is None or rec['score'] > best['score']:
                if best is None or rec['score'] > best['score'] + MON['plateau_eps']:
                    self.state['best_hist'].append({'steps': n, 'score': rec['score']})
                self.state['best_safe'] = {'checkpoint': rec['checkpoint'], 'score': rec['score'], 'steps': n}
                (self.dir / 'best_safe.json').write_text(json.dumps(self.state['best_safe'], indent=1) + '\n')
        else:
            self.state['bad_in_row'] += 1
            if self.state['bad_in_row'] >= MON['bad_in_row']:
                self.stop, self.stop_kind = f"{MON['bad_in_row']} consecutive non-SAFE checkpoints (last: {'; '.join(rec['why'])})", 'not_safe'
                return
        last = self.state['best_hist'][-1]['steps'] if self.state['best_hist'] else 0
        if n >= MON['plateau_after'] and n - last >= MON['plateau_window']:
            self.stop, self.stop_kind = f"plateau: no best-safe improvement > {MON['plateau_eps']} since {last // 1000}k", 'plateau'

    def _write(self):
        self.state.update({'stopped': self.stop, 'stop_kind': self.stop_kind, 'steps': int(self.num_timesteps), 'updated': time.time()})
        (self.dir / 'v7_state.json').write_text(json.dumps(self.state, indent=1, default=float) + '\n')
        if self.state['checkpoints']:
            with open(self.dir / 'monitor.csv', 'w', newline='') as f:
                cols = ['checkpoint', 'steps', 'verdict', 'score', 'score_v06']
                sub = ['walk_ok', 'walk_score', 'stopped', 'pi_trip', 'pitch_fwd_2s', 'pitch_back_2s', 'clear_mm', 'drag_share', 'travel_ratio', 'track_rms']
                w = csv.writer(f)
                w.writerow(cols + [f'{p}_{who}_{k}' for p in VE.PROFILES for who in ('cand', 'v06') for k in sub])
                for r in self.state['checkpoints']:
                    w.writerow([r[c] for c in cols] + [r[p][who][k] for p in VE.PROFILES for who in ('cand', 'v06') for k in sub])

    def _on_step(self):
        if self.health is not None and self.health.reason and not self.stop:
            self.stop, self.stop_kind = self.health.reason, 'ppo'
        for info in self.locals.get('infos', []):
            v = info.get('v06')
            if v:
                for k in ('fell', 'fell_window', 'surge06_mm', 'pitch_max', 'pitch_min', 'e_abs_mean', 'cost_e', 'cost_att', 'v_ep', 'vx_avg_end'):
                    x = v.get(k, float('nan'))
                    if np.isfinite(x):
                        self.logger.record_mean(f'v7_ep/{k}_{v["kind"]}', float(x))
        if not self.stop and self.num_timesteps >= self.next_ck:
            self.next_ck += MON['every']
            self._checkpoint()
            self._write()
        if not self.stop and self.num_timesteps >= self.max_steps:
            self.stop, self.stop_kind = f'maximum budget {self.max_steps // 1000}k reached', 'budget'
        if self.stop:
            print(f'[V7] STOPPING ({self.stop_kind}): {self.stop}', flush=True)
            self._write()
            return False
        return True

    def _on_training_end(self):
        self._write()
        if self.pool is not None:
            self.pool.close()
            self.pool.join()
            self.pool = None


def check_run_dir(p):
    rd = Path(p).resolve()
    if CM.RUNS.resolve() in rd.parents or rd == CM.RUNS.resolve() or CM.REPO.resolve() in rd.parents:
        raise SystemExit(f'{rd} is inside repo/ (existing walkers and runs are protected); use experiments/walk_v7/runs/...')
    return rd


def dry_run(seed=0):
    """build the full training setup (2 workers), step 400 env steps with the initial policy; no PPO update, nothing written."""
    from stable_baselines3.common.vec_env import DummyVecEnv
    model, venv, cfg_d, info = build(None, 2, DummyVecEnv, seed)
    w = venv.envs[0].env
    obs = venv.reset()
    fin, max_e = True, 0.0
    for _ in range(400):
        act, _ = model.predict(obs, deterministic=True)
        max_e = max(max_e, float(np.abs(act).max()))
        obs, r, d, infos = venv.step(act)
        fin &= bool(np.all(np.isfinite(obs)) and np.all(np.isfinite(r)))
    vs, kg, place = [], [], []
    import mujoco
    for k in range(160):
        w.reset(seed=700 + k)
        e = w.env
        if e.mode == 'goal':
            vs.append(round(float(e.v_ep), 4))
        kg.append(float(e.model.body_mass[1:].sum()))
        place.append(e.mass_info.get('variant'))
    vs, kg = np.array(vs), np.array(kg)
    parent = json.loads(CM.PARENT_FILES['b3a_config'].read_text())
    diff = sorted(k for k in set(cfg_d['robust']) | set(parent['robust']) if cfg_d['robust'].get(k) != parent['robust'].get(k))
    other = sorted(k for k in set(cfg_d) | set(parent) if k != 'robust' and cfg_d.get(k) != parent.get(k))
    std = float(np.exp(model.policy.log_std.detach().numpy()).mean())
    checks = {'finite': fin, 'max_abs_e_first_400_steps_deterministic': max_e,
              'speed_share_at_0.070': float(np.mean(np.abs(vs - CM.TARGET) < 1e-9)), 'speed_min_max': [float(vs.min()), float(vs.max())],
              'mass_kg_min_mean_max': [float(kg.min()), float(kg.mean()), float(kg.max())],
              'placements': {p: place.count(p) for p in set(place)}, 'config_robust_keys_changed_vs_v06b3a': diff,
              'config_other_keys_changed': other, 'k7': w.k7, 'startup_k': w.k_s, 'cruise_k': w.k_c, 'learner_std': std,
              'applied_std': std * w.k7, 'corner_p': w.env.v03['corner_p'], 'stage_target': w.b3['target'], 'speed_cap': w.env.speed_cap}
    ok = (fin and max_e == 0.0 and 0.5 <= checks['speed_share_at_0.070'] <= 0.7 and checks['speed_min_max'][1] <= CM.TARGET + 1e-9
          and checks['speed_min_max'][0] >= 0.05 - 1e-9 and diff == ['juan', 'v7'] and not other and abs(checks['applied_std'] - CM.PPO_STD_APPLIED) < 1e-6
          and 1.60 <= checks['mass_kg_min_mean_max'][0] and checks['mass_kg_min_mean_max'][2] <= 2.0
          and abs(checks['mass_kg_min_mean_max'][1] - CM.EVAL_KG) < 0.03 and set(place) == set(CM.MASS['placements']))
    venv.close()
    return ok, {'info': info, 'checks': checks}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--run-dir', required=True)
    ap.add_argument('--max-steps', type=int, default=MAX_DEFAULT)
    ap.add_argument('--n-envs', type=int, default=8)
    ap.add_argument('--workers', type=int, default=8)
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--dry-run', action='store_true')
    a = ap.parse_args()
    if not 100_000 <= a.max_steps <= 3_000_000:
        raise SystemExit('V7 is limited to 100k .. 3,000,000 steps')
    run_dir = check_run_dir(a.run_dir)
    if a.dry_run:
        ok, rep = dry_run(a.seed)
        print('V7 DRY RUN (no PPO update, nothing written):\n' + json.dumps(rep, indent=1, default=str))
        print('DRY RUN OK' if ok else 'DRY RUN FAILED')
        sys.exit(0 if ok else 1)
    if run_dir.exists() and any(run_dir.iterdir()):
        raise SystemExit(f'{run_dir} exists and is not empty (nothing is overwritten)')
    import importlib.util
    from stable_baselines3.common.vec_env import SubprocVecEnv
    run_dir.mkdir(parents=True, exist_ok=True)
    stamp = time.strftime('%Y%m%d_%H%M%S')
    model, venv, cfg_d, info = build(run_dir, a.n_envs, SubprocVecEnv, a.seed)
    (run_dir / 'config_v2.json').write_text(json.dumps(cfg_d, indent=2))
    (run_dir / f'run_info_{stamp}.json').write_text(json.dumps({**info, 'argv': sys.argv, 'cwd': os.getcwd(), 'pid': os.getpid(), 'started': stamp},
                                                               indent=2, default=str) + '\n')
    spec = importlib.util.spec_from_file_location('v4_train', CM.REPO / 'scripts' / 'v4_train.py')
    v4 = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(v4)
    sched = V7Schedule(run_dir, cfg_d, a.max_steps, workers=a.workers)
    sched.health = v4.PPOHealth(model, run_dir, kl_max=KL_MAX)
    print(f"V7: init {info['init']} -> {run_dir}; budget {a.max_steps // 1000}k; K7 {CM.K7}; mass {CM.MASS['heavy_kg']} kg", flush=True)
    t0 = time.time()
    try:
        model.learn(total_timesteps=a.max_steps, callback=[sched], reset_num_timesteps=True)
    finally:
        model.save(run_dir / 'final_model', exclude=['train'])
        venv.save(str(run_dir / 'vecnormalize.pkl'))
        try:
            venv.close()
        except Exception:                        # noqa: BLE001
            pass
        sched._write()
        done = {'stopped': sched.stop, 'stop_kind': sched.stop_kind, 'steps': int(model.num_timesteps), 'hours': (time.time() - t0) / 3600,
                'best_safe': sched.state['best_safe']}
        (run_dir / 'DONE.json').write_text(json.dumps(done, indent=1, default=float) + '\n')
        print(f'[V7] saved {run_dir}; {json.dumps(done, default=float)}', flush=True)


if __name__ == '__main__':
    main()
