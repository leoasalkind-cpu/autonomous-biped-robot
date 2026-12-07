"""Goal V3.1 training callbacks: protected evaluation gate against catastrophic forgetting + critic warm-up.

GoalV31Gate   every `every` NEW steps: checkpoints/checkpoint_<N>k.* (never overwritten), then a PROTECTED evaluation on
              fixed seeds and identical cells for policy and baseline (selection.QUICK_SEEDS: Goal V2's 1 m task with the
              gait gate OFF + the walk-stop-walk sequence with the gate ON). Goal V2 is evaluated once at the start on the
              same seeds. selection.check(QUICK_TOL) decides:
                PASS -> the introduction level rises by level_step (up to level_max) in every worker;
                FAIL -> the level falls by level_step; after `max_fails` CONSECUTIVE failures training STOPS
                        (catastrophic forgetting detected early, STOPPED.json written) instead of burning the budget.
              progress.csv: one row per checkpoint (pass, failures, level, core metrics); TensorBoard protected/*.
CriticWarmup  the first `steps` new steps update ONLY the value function (actor parameters frozen): the critic adapts
              to the changed reward before any policy gradient is applied (Goal V3: approx_kl 10x Goal V2's after the
              first Adam step, 92 % of updates beyond the early-stop threshold).
"""
import csv
import json
import multiprocessing as mp
from pathlib import Path

import numpy as np
from stable_baselines3.common.callbacks import BaseCallback

from blue_bot_rl.training import aggregate_curriculum
from blue_bot_rl.v2 import selection as S


class CriticWarmup(BaseCallback):
    def __init__(self, steps):
        super().__init__()
        self.steps, self.origin, self.frozen = int(steps), None, []

    def _actor_params(self):
        p = self.model.policy
        return list(p.mlp_extractor.policy_net.parameters()) + list(p.action_net.parameters()) + [p.log_std]

    def _on_training_start(self):
        self.origin = int(self.num_timesteps)
        if self.steps > 0:
            self.frozen = [q for q in self._actor_params() if q.requires_grad]
            for q in self.frozen:
                q.requires_grad_(False)
            print(f'[critic warm-up] actor frozen for the first {self.steps:,} new steps', flush=True)

    def _on_step(self):
        if self.frozen and int(self.num_timesteps) - self.origin >= self.steps:
            for q in self.frozen:
                q.requires_grad_(True)
            self.frozen = []
            print(f'[critic warm-up] done at {int(self.num_timesteps):,} total steps - actor updates enabled', flush=True)
        return True


class GoalV31Gate(BaseCallback):
    def __init__(self, run_dir, eval_cfg_d, baseline, every=100_000, budget_new=500_000, level0=0.0, level_step=0.1,
                 level_max=0.3, max_fails=2, workers=10, seeds=None, train_cfg_d=None):
        super().__init__()
        self.run_dir, self.cfg_d, self.baseline = Path(run_dir), eval_cfg_d, Path(baseline)
        self.train_cfg_d = train_cfg_d or {}
        self.every, self.budget_new, self.level, self.step_, self.level_max = int(every), int(budget_new), float(level0), float(level_step), float(level_max)
        self.max_fails, self.workers, self.seeds = int(max_fails), int(workers), seeds or S.QUICK_SEEDS
        self.ckdir, self.csv_path = self.run_dir / 'checkpoints', self.run_dir / 'progress.csv'
        self.pool = self.origin = self.next_mark = None
        self.base, self.fails, self.stop = None, 0, False

    def _broadcast(self):
        self.training_env.env_method('set_v31_level', self.level)
        self.logger.record('protected/level', self.level)

    def _eval(self, name, zp, vp):
        return S.evaluate(self.pool, {name: (str(zp), str(vp))}, self.cfg_d, self.seeds)[name]

    def _on_training_start(self):
        self.ckdir.mkdir(parents=True, exist_ok=True)
        self.origin = int(self.num_timesteps)
        self.next_mark = self.every
        self.pool = mp.get_context('spawn').Pool(self.workers)
        bpath = self.run_dir / 'baseline_protected_eval.json'
        if not bpath.exists():
            self.base = self._eval('baseline', self.baseline / 'final_model.zip', self.baseline / 'vecnormalize.pkl')
            bpath.write_text(json.dumps({'baseline': str(self.baseline), 'seeds': self.seeds, 'results': self.base}, indent=1) + '\n')
        else:
            self.base = json.loads(bpath.read_text())['results']
        b = self.base
        print(f'[protected gate] baseline {self.baseline}: core 1 m success {b["core_randomized_1.0"]["success"]:.2f}, unsafe '
              f'{b["core_randomized_1.0"]["unsafe"]:.2f}, alt/s {b["core_randomized_1.0"]["alt_per_s"]:.2f}; level starts at '
              f'{self.level:.2f}', flush=True)
        (self.run_dir / 'checkpoint_info.json').write_text(json.dumps({
            'budget_origin_total_timesteps': self.origin, 'budget_new_timesteps': self.budget_new, 'checkpoint_every_new_steps': self.every,
            'protected_seeds': self.seeds, 'baseline': str(self.baseline), 'level_start': self.level, 'level_step': self.step_,
            'level_max': self.level_max, 'max_consecutive_fails': self.max_fails, 'tolerances': S.QUICK_TOL}, indent=1) + '\n')
        self._broadcast()

    def _on_step(self):
        new = int(self.num_timesteps) - self.origin
        while not self.stop and new >= self.next_mark and self.next_mark <= self.budget_new:
            self._checkpoint(self.next_mark)
            self.next_mark += self.every
        return not self.stop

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
        (self.ckdir / f'{name}_config.json').write_text(json.dumps(self.train_cfg_d, indent=1, default=str) + '\n')
        level_used = self.level
        r = self._eval(name, zp, vp)
        chk = S.check(r, self.base, S.QUICK_TOL)
        sc = S.score(r)
        (self.ckdir / f'{name}_protected_eval.json').write_text(json.dumps({'results': r, **chk, 'score': sc, 'level': level_used}, indent=1) + '\n')
        if chk['eligible']:
            self.fails = 0
            self.level = min(self.level + self.step_, self.level_max)
        else:
            self.fails += 1
            self.level = max(self.level - self.step_, 0.0)
        self._broadcast()
        c, bc = r['core_randomized_1.0'], self.base['core_randomized_1.0']
        for k in ('success', 'unsafe', 'forward_m', 'alt_per_s', 'clear_mm', 'lim_episodes'):
            self.logger.record(f'protected/core_{k}', c[k])
            self.logger.record(f'protected/core_{k}_vs_v2', c[k] - bc[k])
        self.logger.record('protected/pass', float(chk['eligible']))
        sv = r.get('stop_vel_randomized', {})
        row = {'checkpoint': name, 'new_steps': mark, 'total_steps': int(self.num_timesteps), 'path': str(zp), 'level_used': level_used,
               'level_next': self.level, 'protected_pass': chk['eligible'], 'protected_score': sc, 'failures': ' | '.join(chk['failures']),
               **{f'core_{k}': c[k] for k in ('success', 'unsafe', 'forward_m', 'alt_per_s', 'clear_mm', 'lim_episodes')},
               **{f'v2_core_{k}': bc[k] for k in ('success', 'unsafe', 'forward_m', 'alt_per_s', 'clear_mm')},
               'backfall_success': r['core_backfall_1.0']['success'], 'backfall_unsafe': r['core_backfall_1.0']['unsafe'],
               'stopvel_unsafe': sv.get('unsafe', np.nan), 'stopvel_good_stops': sv.get('stop_ok', np.nan),
               'stopvel_vel_rmse_mm_s': 1000 * sv.get('vel_rmse_moving', np.nan)}
        new_file = not self.csv_path.exists()
        with open(self.csv_path, 'a', newline='') as f:
            w = csv.DictWriter(f, fieldnames=list(row.keys()))
            if new_file:
                w.writeheader()
            w.writerow(row)
        print(f'[{name}] total {int(self.num_timesteps):,}: PROTECTED {"PASS" if chk["eligible"] else "FAIL"} (level '
              f'{level_used:.2f} -> {self.level:.2f}); core 1 m success {c["success"]:.2f} (V2 {bc["success"]:.2f}), unsafe '
              f'{c["unsafe"]:.2f} (V2 {bc["unsafe"]:.2f}), forward {c["forward_m"]:.2f} m, alt/s {c["alt_per_s"]:.2f}, clear '
              f'{c["clear_mm"]:.1f} mm; stop-seq unsafe {sv.get("unsafe", np.nan):.2f}, good stops {sv.get("stop_ok", np.nan):.2f}'
              + ('' if chk['eligible'] else '\n    failures: ' + '; '.join(chk['failures'])), flush=True)
        if self.fails >= self.max_fails:
            self.stop = True
            msg = (f'{self.fails} consecutive protected-gate failures at {name}: catastrophic forgetting of Goal V2 - training '
                   'STOPPED (all checkpoints kept). Do not continue this configuration.')
            (self.run_dir / 'STOPPED.json').write_text(json.dumps({'checkpoint': name, 'reason': msg, 'failures': chk['failures']}, indent=1) + '\n')
            print('[protected gate] ' + msg, flush=True)

    def _on_training_end(self):
        if self.pool is not None:
            self.pool.close()
            self.pool.join()
