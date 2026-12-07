"""Goal-reaching training callbacks (scripts/v2_train.py --goal-env):

GoalStats       after every PPO update -> TensorBoard goal/*: curriculum level, success rate, final distance, forward /
                lateral displacement, heading deviation, left-right asymmetry, backward tilt, fall rate, floor-rule
                stops by reason, alternating steps/s, clearance, slip, impacts, joint-limit violations.
GoalCheckpoints every `every` NEW timesteps -> checkpoints/checkpoint_<N>k.zip (+ vecnormalize, curriculum), a quick
                held-out evaluation (blue_bot_rl/v2/goal_eval.py: fixed seeds, per target 0.25 / 0.5 / 1.0 m,
                randomized + real backward-fall physics) -> TensorBoard eval/* and progress.csv (new + total steps).
"""
import csv
import json
import multiprocessing as mp
from pathlib import Path

import numpy as np
from stable_baselines3.common.callbacks import BaseCallback

from blue_bot_rl.v2 import goal_eval

GOAL_KEYS = ('reached', 'final_distance_m', 'forward_disp_m', 'max_heading_dev_deg', 'lr_asym_deg', 'max_back_tilt_deg',
             'lim_viol_ticks', 'stop_tilt', 'stop_gyro', 'stop_heading', 'alt_steps_per_s', 'mean_step_clearance_mm',
             'mean_stance_slip_speed_mps', 'max_impact_bw', 'fell', 'broke', 'goal_level', 'time_to_target_s',
             'mix_c', 'physics_level', 'backfall_case', 'start_lean_eq_deg')


class GoalStats(BaseCallback):
    def __init__(self):
        super().__init__()
        self._eps = []

    def _on_step(self):
        for info in self.locals['infos']:
            m = info.get('episode_metrics')
            if m is not None and 'reached' in m:
                self._eps.append(m)
        return True

    def _on_rollout_end(self):
        lv = self.training_env.env_method('curriculum_state')
        self.logger.record('goal/curriculum_level_mean', float(np.mean([s.get('goal_level', 0) for s in lv])))
        self.logger.record('goal/curriculum_level_max', float(np.max([s.get('goal_level', 0) for s in lv])))
        if 'mix_c' in lv[0]:                                       # goal env version 2
            self.logger.record('goal/curriculum_mix_c', float(np.mean([s['mix_c'] for s in lv])))
            self.logger.record('goal/curriculum_physics_level', float(np.mean([s['physics_level'] for s in lv])))
            for d in ('0.25', '0.5', '1.0'):
                self.logger.record(f'goal/success_ema_{d}m', float(np.mean([s['success_ema'].get(d, 0.0) for s in lv])))
        if not self._eps:
            return
        col = lambda k: np.array([e[k] for e in self._eps], float)
        for k in GOAL_KEYS:
            v = col(k)
            self.logger.record(f'goal/{k}', float(np.nanmean(v)) if np.isfinite(v).any() else float('nan'))
        self.logger.record('goal/abs_lateral_m', float(np.mean(np.abs(col('lateral_disp_m')))))
        self.logger.record('goal/pure_fall_rate', float(np.mean(col('fell') * (1 - col('stop_tilt') - col('stop_gyro') - col('stop_heading')))))
        bf = col('backfall_case') > 0.5
        if bf.any():
            self.logger.record('goal/success_backfall_episodes', float(col('reached')[bf].mean()))
            self.logger.record('goal/unsafe_backfall_episodes', float(np.mean(np.maximum.reduce(
                [col(k)[bf] for k in ('fell', 'stop_tilt', 'stop_gyro', 'stop_heading')]))))
        for t in (0.25, 0.5, 1.0):
            sel = col('target_m') == t
            if sel.any():
                self.logger.record(f'goal/success_{t}m', float(col('reached')[sel].mean()))
                self.logger.record(f'goal/episodes_{t}m', int(sel.sum()))
        self._eps = []


class GoalCheckpoints(BaseCallback):
    def __init__(self, run_dir, cfg_d, every=250_000, eval_rand=6, eval_back=4, eval_seed0=996000, workers=10):
        super().__init__()
        self.run_dir, self.cfg_d, self.every = Path(run_dir), cfg_d, int(every)
        self.seeds_rand = list(range(eval_seed0, eval_seed0 + eval_rand))
        self.seeds_back = list(range(eval_seed0 + 500, eval_seed0 + 500 + eval_back))
        self.workers = workers
        self.ckdir = self.run_dir / 'checkpoints'
        self.csv_path = self.run_dir / 'progress.csv'
        self.pool, self.start, self.next_mark, self.rows = None, None, self.every, []

    def _on_training_start(self):
        self.ckdir.mkdir(parents=True, exist_ok=True)
        self.start = int(self.num_timesteps)          # resumed run: cumulative count before this run
        self.pool = mp.get_context('spawn').Pool(self.workers)
        info = {'resumed_from_total_timesteps': self.start, 'checkpoint_every_new_steps': self.every,
                'eval_seeds_randomized': self.seeds_rand, 'eval_seeds_backfall': self.seeds_back}
        (self.run_dir / 'checkpoint_info.json').write_text(json.dumps(info, indent=1) + '\n')

    def _on_step(self):
        new = int(self.num_timesteps) - self.start
        while new >= self.next_mark:
            self._checkpoint(self.next_mark)
            self.next_mark += self.every
        return True

    def _checkpoint(self, mark):
        name = f'checkpoint_{mark // 1000}k'
        zp, vp = self.ckdir / f'{name}.zip', self.ckdir / f'{name}_vecnormalize.pkl'
        if zp.exists():
            raise FileExistsError(f'{zp} exists: checkpoints are never overwritten')
        self.model.save(zp)
        self.model.get_vec_normalize_env().save(str(vp))
        states = self.training_env.env_method('curriculum_state')
        (self.ckdir / f'{name}_curriculum.json').write_text(json.dumps(states[0], indent=1) + '\n')
        level = float(np.mean([s.get('goal_level', 0) for s in states]))
        mix = float(np.mean([s.get('mix_c', 0.0) for s in states]))
        phys = float(np.mean([s.get('physics_level', 0.0) for s in states]))
        r = goal_eval.evaluate(self.pool, str(zp), str(vp), self.cfg_d, self.seeds_rand, self.seeds_back)
        (self.ckdir / f'{name}_eval.json').write_text(json.dumps(r, indent=1) + '\n')
        flat = goal_eval.headline(r)
        for k, v in flat.items():
            self.logger.record(f'eval/{k}', v)
        row = {'checkpoint': name, 'new_steps': mark, 'total_steps': int(self.num_timesteps), 'path': str(zp),
               'curriculum_level_mean': level, 'mix_c_mean': mix, 'physics_level_mean': phys, 'selection_key': json.dumps(goal_eval.selection_key(r)), **flat}
        self.rows.append(row)
        new_file = not self.csv_path.exists()
        with open(self.csv_path, 'a', newline='') as f:
            w = csv.DictWriter(f, fieldnames=list(row.keys()))
            if new_file:
                w.writeheader()
            w.writerow(row)
        s1 = [r[k]['success'] for k in ('randomized_1.0', 'backfall_1.0')]
        un = np.mean([v['unsafe'] for v in r.values()])
        print(f'[{name}] total {int(self.num_timesteps)}: 1 m success rand/backfall {s1[0]:.2f}/{s1[1]:.2f}, unsafe {un:.2f}, '
              f'0.25 m {r["randomized_0.25"]["success"]:.2f}, 0.5 m {r["randomized_0.5"]["success"]:.2f}, mix {mix:.2f}, '
              f'physics {phys:.2f}', flush=True)

    def _on_training_end(self):
        if self.pool is not None:
            self.pool.close()
            self.pool.join()
