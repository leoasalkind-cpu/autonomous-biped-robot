"""Goal V3 training callbacks (scripts/v2_train.py --goal-env --goal-version 3).

GoalV3Stats        after every PPO update -> TensorBoard goal/* (Goal V2 keys) + v3/*: velocity error, stopping distance,
                   stopped-phase drift, travel after stop, lateral drift rate, gait gate, gait quality while moving,
                   split by episode mode (goal / velocity) and success per distance.
GoalV3Checkpoints  every `every` NEW steps counted from a fixed BUDGET ORIGIN (the cumulative step count when the run
                   first started; kept in checkpoint_info.json, so continuing after an interruption keeps the names and
                   the budget): checkpoints/checkpoint_<N>k.zip + _vecnormalize.pkl + _curriculum.json (aggregated) +
                   _config.json + _eval.json; quick fixed-seed evaluation (goal3_eval) -> TensorBoard eval/* and vs_v2/*
                   (difference to the Goal V2 baseline, evaluated once on the same seeds) and progress.csv.
                   Checkpoints are never overwritten.
"""
import csv
import json
import multiprocessing as mp
from pathlib import Path

import numpy as np
from stable_baselines3.common.callbacks import BaseCallback

from blue_bot_rl.training import aggregate_curriculum
from blue_bot_rl.v2 import goal3_eval
from blue_bot_rl.v2.callbacks_goal import GoalStats

V3_KEYS = ('vel_rmse', 'vel_rmse_moving', 'dist_error_m', 'stop_drift_max_m', 'stop_speed_mean', 'travel_after_stop_m',
           'lat_rate_mm_s', 'gate_mean', 'moving_alt_per_s', 'mode_velocity')


class GoalV3Stats(GoalStats):
    def _on_rollout_end(self):
        eps = list(self._eps)
        super()._on_rollout_end()                      # Goal V2 keys (resets self._eps)
        if not eps:
            return
        for mode, sel in (('all', lambda e: True), ('goal', lambda e: e.get('mode_velocity', 0) < 0.5),
                          ('velocity', lambda e: e.get('mode_velocity', 0) >= 0.5)):
            es = [e for e in eps if sel(e)]
            if not es:
                continue
            for k in V3_KEYS:
                v = np.array([e.get(k, np.nan) for e in es], float)
                if k == 'lat_rate_mm_s':
                    v = np.abs(v)
                if np.isfinite(v).any():
                    self.logger.record(f'v3_{mode}/{k}', float(np.nanmean(v)))
            un = [max(e['fell'], e['broke'], e['stop_tilt'], e['stop_gyro'], e['stop_heading']) for e in es]
            self.logger.record(f'v3_{mode}/unsafe_rate', float(np.mean(un)))
            self.logger.record(f'v3_{mode}/episodes', len(es))


class GoalV3Checkpoints(BaseCallback):
    def __init__(self, run_dir, cfg_d, every=500_000, budget_new=25_000_000, baseline=None, n_goal_rand=4, n_goal_back=2,
                 n_vel=3, seed0=996000, workers=10):
        super().__init__()
        self.run_dir, self.cfg_d, self.every, self.budget_new = Path(run_dir), cfg_d, int(every), int(budget_new)
        self.baseline = baseline
        self.seeds = {'goal_rand': list(range(seed0, seed0 + n_goal_rand)), 'goal_back': list(range(seed0 + 500, seed0 + 500 + n_goal_back)),
                      'vel': list(range(seed0 + 800, seed0 + 800 + n_vel))}
        self.workers = workers
        self.ckdir, self.csv_path = self.run_dir / 'checkpoints', self.run_dir / 'progress.csv'
        self.info_path = self.run_dir / 'checkpoint_info.json'
        self.pool = self.origin = self.next_mark = None
        self.base_flat = {}

    def _eval(self, zp, vp, gate):
        return goal3_eval.evaluate(self.pool, str(zp), str(vp), self.cfg_d, self.seeds['goal_rand'], self.seeds['goal_back'],
                                   self.seeds['vel'], gate)

    def _on_training_start(self):
        self.ckdir.mkdir(parents=True, exist_ok=True)
        if self.info_path.exists():                    # continuing an interrupted run: keep origin, budget and seeds
            info = json.loads(self.info_path.read_text())
            self.origin, self.every, self.budget_new = int(info['budget_origin_total_timesteps']), int(info['checkpoint_every_new_steps']), int(info['budget_new_timesteps'])
            self.seeds = info['eval_seeds']
            info.setdefault('continued_at_total_timesteps', []).append(int(self.num_timesteps))
        else:
            self.origin = int(self.num_timesteps)
            info = {'budget_origin_total_timesteps': self.origin, 'budget_new_timesteps': self.budget_new,
                    'budget_end_total_timesteps': self.origin + self.budget_new, 'checkpoint_every_new_steps': self.every,
                    'eval_seeds': self.seeds, 'baseline': str(self.baseline) if self.baseline else None}
        self.info_path.write_text(json.dumps(info, indent=1) + '\n')
        done = (int(self.num_timesteps) - self.origin) // self.every
        self.next_mark = (done + 1) * self.every
        self.pool = mp.get_context('spawn').Pool(self.workers)
        bpath = self.run_dir / 'baseline_eval.json'
        if self.baseline and not bpath.exists():
            b = Path(self.baseline)
            r = self._eval(b / 'final_model.zip', b / 'vecnormalize.pkl', goal3_eval.policy_uses_gate(b))
            bpath.write_text(json.dumps({'baseline': str(b), 'results': r}, indent=1) + '\n')
            print(f'[baseline] {b}: 1 m success rand/backfall {r["goal_randomized_1.0"]["success"]:.2f}/'
                  f'{r["goal_backfall_1.0"]["success"]:.2f}', flush=True)
        if bpath.exists():
            self.base_flat = goal3_eval.headline(json.loads(bpath.read_text())['results'])

    def _on_step(self):
        new = int(self.num_timesteps) - self.origin
        while new >= self.next_mark and self.next_mark <= self.budget_new:
            self._checkpoint(self.next_mark)
            self.next_mark += self.every
        return True

    def _checkpoint(self, mark):
        name = f'checkpoint_{mark // 1000}k'
        zp, vp = self.ckdir / f'{name}.zip', self.ckdir / f'{name}_vecnormalize.pkl'
        if zp.exists():
            print(f'[{name}] exists - not overwritten, skipped', flush=True)
            return
        self.model.save(zp)
        self.model.get_vec_normalize_env().save(str(vp))
        states = self.training_env.env_method('curriculum_state')
        (self.ckdir / f'{name}_curriculum.json').write_text(json.dumps(aggregate_curriculum(states), indent=1) + '\n')
        (self.ckdir / f'{name}_config.json').write_text(json.dumps(self.cfg_d, indent=1, default=str) + '\n')
        r = self._eval(zp, vp, True)
        (self.ckdir / f'{name}_eval.json').write_text(json.dumps(r, indent=1) + '\n')
        flat = goal3_eval.headline(r)
        for k, v in flat.items():
            self.logger.record(f'eval/{k}', v)
            if k in self.base_flat and np.isfinite(v) and np.isfinite(self.base_flat[k]):
                self.logger.record(f'vs_v2/{k}', v - self.base_flat[k])
        mix = float(np.mean([s.get('mix_c', 0.0) for s in states]))
        phys = float(np.mean([s.get('physics_level', 0.0) for s in states]))
        row = {'checkpoint': name, 'new_steps': mark, 'total_steps': int(self.num_timesteps), 'path': str(zp),
               'mix_c_mean': mix, 'physics_level_mean': phys, 'selection_key': json.dumps(goal3_eval.selection_key(r)), **flat,
               **{f'v2_{k}': v for k, v in self.base_flat.items()}}
        new_file = not self.csv_path.exists()
        with open(self.csv_path, 'a', newline='') as f:
            w = csv.DictWriter(f, fieldnames=list(row.keys()))
            if new_file:
                w.writeheader()
            w.writerow(row)
        print(f'[{name}] total {int(self.num_timesteps):,}: 1 m success rand/backfall {r["goal_randomized_1.0"]["success"]:.2f}/'
              f'{r["goal_backfall_1.0"]["success"]:.2f}, unsafe {np.mean([v["unsafe"] for v in r.values()]):.2f}, vel RMSE '
              f'{r["vel_randomized"]["vel_rmse_moving"] * 1000:.1f} mm/s, stop drift {r["vel_randomized"]["stop_drift_m"] * 100:.1f} cm, '
              f'mix {mix:.2f}, physics {phys:.2f}', flush=True)

    def _on_training_end(self):
        if self.pool is not None:
            self.pool.close()
            self.pool.join()
