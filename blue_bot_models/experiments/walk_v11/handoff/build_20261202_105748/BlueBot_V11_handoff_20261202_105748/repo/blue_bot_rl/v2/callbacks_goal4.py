"""Goal V4 training callbacks: logging, protected gate, large evaluations, best-checkpoint tracking and ADAPTIVE
continuation. SIMULATION ONLY.

V4Stats        every rollout -> TensorBoard v4/* (torso pitch / roll / roll rate / CoM lateral velocity / introduction level /
               rehearsal share, raw posture & foot measurements) and v4_ep/* (per-episode means of every new reward
               term). Every reward / penalty term is ALSO logged by V2Stats as v2/rew/* and v2/pen/*, and PPO stats as
               train/*.
V4Adaptive     * every `quick_every` NEW steps (250k; 100k in the pilot): checkpoint (policy, VecNormalize, curriculum,
                 config; never overwritten) + QUICK protected evaluation vs Goal V2 x1.15 (v4_eval.QUICK_CELLS,
                 eligibility with quick tolerances). PASS -> introduction level +level_step (<= level_max); FAIL -> -step.
                 Consecutive FAILs (2 while the level is still ramping, 3 afterwards) STOP the run.
               * every `big_every` NEW steps (2.5M): LARGE evaluation (v4_eval.BIG_CELLS: 100 randomized 1 m trials, 24
                 backfall, 24 each at 0.25 / 0.5 m, 24 randomized + 8 nominal speed trials) of that checkpoint and once
                 of Goal V2 -> full assessment (eligibility, targets, score +- bootstrap SE). New BEST = eligible and
                 score > best + 2 * sqrt(se^2 + se_best^2) (Goal V2 itself starts as the best, score 0) -> copied to
                 best_policy_<checkpoint>/ and BEST.json (all checkpoints stay). Two consecutive INELIGIBLE large
                 evaluations (unsafe, collapse, joint limits) STOP.
               * adaptive budget: training may run to `milestone` (30M soft milestone). There, and at every further
                 `increment` (5M), it continues only if the BEST improved within the last `window` (10M at the
                 milestone, one increment afterwards); never beyond `cap` (60M). A plateau (no new best for `plateau`
                 new steps) STOPS at any time. At the cap the report says whether more training is justified (new best in
                 the last 10M) and prints the command to raise the cap.
               State in adaptive_state.json (resumable); decisions in decisions.log, progress.csv (quick), big_evals.csv.
"""
import csv
import json
import math
import multiprocessing as mp
import shutil
import time
from pathlib import Path

import numpy as np
from stable_baselines3.common.callbacks import BaseCallback

from blue_bot_rl.training import aggregate_curriculum
from blue_bot_rl.v2 import v4_eval as E


class V4Stats(BaseCallback):
    def __init__(self):
        super().__init__()
        self._s, self._n, self._eps = {}, 0, []

    def _on_step(self):
        for info in self.locals.get('infos', []):
            for k, v in info.items():
                if (k.startswith('v4/') or k.startswith('v4raw/')) and v is not None and math.isfinite(v):
                    self._s[k] = self._s.get(k, 0.0) + abs(v) if k in ('v4/roll_deg', 'v4/roll_rate_dps', 'v4/lat_v_mm_s') else self._s.get(k, 0.0) + v
            self._n += 1
            m = info.get('episode_metrics')
            if m:
                self._eps.append(m)
        return True

    def _on_rollout_end(self):
        n = max(self._n, 1)
        for k, v in self._s.items():
            self.logger.record(k if not k.startswith('v4raw/') else 'v4raw_mean/' + k[6:], v / n)
        if self._eps:
            for k in self._eps[0]:
                if k.startswith('v4_'):
                    self.logger.record(f'v4_ep/{k}', float(np.mean([e.get(k, 0.0) for e in self._eps])))
        self._s, self._n, self._eps = {}, 0, []


class V4Adaptive(BaseCallback):
    def __init__(self, run_dir, baseline, cand_spec, train_cfg_d, quick_every=250_000, big_every=2_500_000, level_step=0.1,
                 level_max=1.0, milestone=30_000_000, increment=5_000_000, cap=60_000_000, window=10_000_000, plateau=10_000_000,
                 ramp_fails=2, steady_fails=3, big_fails=2, workers=10, pilot=False, base_spec=None):
        super().__init__()
        self.run_dir, self.baseline, self.cand_spec, self.train_cfg_d = Path(run_dir), str(baseline), cand_spec, train_cfg_d
        self.base_spec = base_spec if base_spec is not None else {'stride': 1.15}
        self.p = dict(quick_every=int(quick_every), big_every=int(big_every), level_step=level_step, level_max=level_max,
                      milestone=int(milestone), increment=int(increment), cap=int(cap), window=int(window), plateau=int(plateau),
                      ramp_fails=ramp_fails, steady_fails=steady_fails, big_fails=big_fails, pilot=pilot)
        self.workers = workers
        self.ck = self.run_dir / 'checkpoints'
        self.state_path = self.run_dir / 'adaptive_state.json'
        self.pool, self.stop, self.st = None, False, None

    # ------------------------------------------------------------------ persistence / logging
    def _save(self):
        self.state_path.write_text(json.dumps(self.st, indent=1, default=float) + '\n')

    def _log(self, msg):
        line = f'[{time.strftime("%H:%M:%S")}] new {self._new():,}: {msg}'
        print('[V4] ' + line, flush=True)
        with open(self.run_dir / 'decisions.log', 'a') as f:
            f.write(line + '\n')

    def _new(self):
        return int(self.num_timesteps) - self.st['origin']

    def _stop(self, reason, **extra):
        self.stop = True
        self.st['stopped'] = {'reason': reason, 'new_steps': self._new(), **extra}
        (self.run_dir / 'STOPPED.json').write_text(json.dumps(self.st['stopped'], indent=1, default=float) + '\n')
        self._log('STOP: ' + reason)
        self._save()

    def _csv(self, name, row):
        path = self.run_dir / name
        new = not path.exists()
        with open(path, 'a', newline='') as f:
            w = csv.DictWriter(f, fieldnames=list(row.keys()), extrasaction='ignore')
            if new:
                w.writeheader()
            w.writerow(row)

    # ------------------------------------------------------------------ lifecycle
    def _on_training_start(self):
        self.ck.mkdir(parents=True, exist_ok=True)
        if self.state_path.exists():
            self.st = json.loads(self.state_path.read_text())
            self.st.setdefault('resumed_at', []).append(int(self.num_timesteps))
            self.st['params'].update({k: v for k, v in self.p.items() if k in ('cap',)})   # only the cap may be raised on resume
        else:
            lvl = float(self.training_env.env_method('curriculum_state')[0].get('v4_level', 0.0))
            self.st = {'origin': int(self.num_timesteps), 'params': self.p, 'level': lvl, 'quick_fails': 0, 'big_fails': 0,
                       'best': {'name': 'baseline (Goal V2)', 'score': 0.0, 'se': 0.0, 'new_steps': 0, 'path': self.baseline},
                       'allowed_end': min(self.p['milestone'], self.p['cap']), 'history': []}
        self.p = self.st['params']
        q = self.p['quick_every']
        self.next_quick = (self._new() // q + 1) * q
        self.pool = mp.get_context('spawn').Pool(self.workers)
        bq = self.run_dir / 'baseline_quick_eval.json'
        if not bq.exists():
            r = E.evaluate(self.pool, {'baseline': (self.baseline, self.base_spec)}, E.QUICK_CELLS)['baseline']
            bq.write_text(json.dumps(r, indent=1, default=float) + '\n')
        self.base_quick = json.loads(bq.read_text())
        self.base_big = None
        self.training_env.env_method('set_v4_level', self.st['level'])
        self._log(f'start: level {self.st["level"]:.2f}, allowed until {self.st["allowed_end"]:,} new steps (cap {self.p["cap"]:,}); '
                  f'Goal V2 x1.15 quick: 1 m success {self.base_quick["cells"]["goal_randomized_1.0"]["success"]:.2f}')
        self._save()

    def _on_step(self):
        while not self.stop and self._new() >= self.next_quick:
            self._checkpoint(self.next_quick)
            self.next_quick += self.p['quick_every']
        if not self.stop and not self.p['pilot'] and self._new() >= self.st['allowed_end']:
            self._budget_decision()
        return not self.stop

    def _on_training_end(self):
        self._save()
        if self.pool is not None:
            self.pool.close()
            self.pool.join()

    # ------------------------------------------------------------------ checkpoint + quick gate (+ big evaluation)
    def _checkpoint(self, mark):
        name = f'checkpoint_{mark // 1000}k'
        zp, vp = self.ck / f'{name}.zip', self.ck / f'{name}_vecnormalize.pkl'
        if zp.exists():
            self._log(f'{name} exists - not overwritten')
            return
        self.model.save(zp, exclude=['train'])          # PPOHealth's wrapper is not serializable
        self.model.get_vec_normalize_env().save(str(vp))
        states = self.training_env.env_method('curriculum_state')
        (self.ck / f'{name}_curriculum.json').write_text(json.dumps(aggregate_curriculum(states), indent=1) + '\n')
        (self.ck / f'{name}_config.json').write_text(json.dumps(self.train_cfg_d, indent=1, default=str) + '\n')
        lvl = self.st['level']
        r = E.evaluate(self.pool, {name: ((str(zp), str(vp)), self.cand_spec)}, E.QUICK_CELLS)[name]
        ok, fail = E.eligibility(r['cells'], self.base_quick['cells'], quick=True)
        ramping = lvl < self.p['level_max'] - 1e-9
        if ok:
            self.st['quick_fails'] = 0
            self.st['level'] = min(lvl + self.p['level_step'], self.p['level_max'])
        else:
            self.st['quick_fails'] += 1
            self.st['level'] = max(lvl - self.p['level_step'], 0.0)
        self.training_env.env_method('set_v4_level', self.st['level'])
        c, b = r['cells']['speed_randomized'], self.base_quick['cells']['speed_randomized']
        g = r['cells']['goal_randomized_1.0']
        for k in ('roll_rms_deg', 'pitch_back_peak_deg', 'pitch_mean_deg', 'fwd_lat_ratio', 'step_len_mm', 'stride_mm', 'slip_per_forward',
                  'com_lat_v_rms_mm_s', 'alt_per_s', 'clear_mm', 'speed_mm_s', 'unsafe', 'lim_episodes'):
            self.logger.record(f'quick/{k}', c.get(k, float('nan')))
            self.logger.record(f'quick_vs_v2/{k}', c.get(k, float('nan')) - b.get(k, float('nan')))
        for cell in E.QUICK_CELLS:
            if cell.startswith('goal_'):
                self.logger.record(f'quick/{cell}_success', r['cells'][cell]['success'])
                self.logger.record(f'quick/{cell}_unsafe', r['cells'][cell]['unsafe'])
        self.logger.record('quick/pass', float(ok))
        self.logger.record('v4/level_gate', self.st['level'])
        row = {'checkpoint': name, 'new_steps': mark, 'total_steps': int(self.num_timesteps), 'level_used': lvl, 'level_next': self.st['level'],
               'pass': ok, 'failures': ' | '.join(fail), 'goal1m_success': g['success'], 'goal1m_unsafe': g['unsafe'],
               **{k: c.get(k) for k in ('roll_rms_deg', 'pitch_back_peak_deg', 'fwd_lat_ratio', 'step_len_mm', 'stride_mm', 'slip_per_forward',
                                         'alt_per_s', 'clear_mm', 'lim_episodes')},
               **{f'v2_{k}': b.get(k) for k in ('roll_rms_deg', 'pitch_back_peak_deg', 'fwd_lat_ratio', 'step_len_mm')}}
        self._csv('progress.csv', row)
        (self.ck / f'{name}_quick_eval.json').write_text(json.dumps({'pass': ok, 'failures': fail, 'cells': r['cells']}, indent=1, default=float) + '\n')
        self._log(f'{name} quick {"PASS" if ok else "FAIL"} (level {lvl:.2f} -> {self.st["level"]:.2f}); 1 m {g["success"]:.2f}, roll '
                  f'{c["roll_rms_deg"]:.2f} (V2 {b["roll_rms_deg"]:.2f}), fwd/lat {c["fwd_lat_ratio"]:.2f} (V2 {b["fwd_lat_ratio"]:.2f})'
                  + ('' if ok else ' | ' + '; '.join(fail[:4])))
        lim = self.p['ramp_fails'] if ramping else self.p['steady_fails']
        if self.st['quick_fails'] >= lim:
            return self._stop(f'{self.st["quick_fails"]} consecutive protected-gate failures (sustained regression / collapse)', failures=fail)
        if not self.p['pilot'] and mark % self.p['big_every'] == 0:
            self._big_eval(name, zp, vp, mark)
        self._save()

    def _big_eval(self, name, zp, vp, mark):
        if self.base_big is None:
            bb = self.run_dir / 'baseline_big_eval.json'
            if not bb.exists():
                bb.write_text(json.dumps(E.evaluate(self.pool, {'baseline': (self.baseline, self.base_spec)}, E.BIG_CELLS)['baseline'],
                                         default=float) + '\n')
            self.base_big = json.loads(bb.read_text())
        r = E.evaluate(self.pool, {name: ((str(zp), str(vp)), self.cand_spec)}, E.BIG_CELLS)[name]
        a = E.assess(r, self.base_big)
        (self.ck / f'{name}_big_eval.json').write_text(json.dumps({'assessment': a, 'cells': r['cells']}, indent=1, default=float) + '\n')
        best = self.st['best']
        margin = 2 * math.sqrt(a['score_se'] ** 2 + best['se'] ** 2)
        new_best = a['eligible'] and a['score'] > best['score'] + margin
        self.st['big_fails'] = 0 if a['eligible'] else self.st['big_fails'] + 1
        if new_best:
            dst = self.run_dir / f'best_policy_{name}'
            dst.mkdir(exist_ok=True)
            shutil.copy(zp, dst / 'final_model.zip')
            shutil.copy(vp, dst / 'vecnormalize.pkl')
            shutil.copy(self.ck / f'{name}_curriculum.json', dst / 'curriculum.json')
            shutil.copy(self.ck / f'{name}_config.json', dst / 'config_v2.json')
            self.st['best'] = {'name': name, 'score': a['score'], 'se': a['score_se'], 'new_steps': mark, 'path': str(dst),
                               'improvement_verdict': a['improvement'], 'gains': a['meaningful_gains']}
            (self.run_dir / 'BEST.json').write_text(json.dumps(self.st['best'], indent=1, default=float) + '\n')
        t = a['targets']
        self.st['history'].append({'checkpoint': name, 'new_steps': mark, 'eligible': a['eligible'], 'score': a['score'], 'se': a['score_se'],
                                   'improvement': a['improvement'], 'best': self.st['best']['name'], **{k: v['cand'] for k, v in t.items()}})
        row = {'checkpoint': name, 'new_steps': mark, 'eligible': a['eligible'], 'improvement': a['improvement'], 'score': a['score'],
               'score_se': a['score_se'], 'new_best': new_best, 'best': self.st['best']['name'], 'best_score': self.st['best']['score'],
               'gains': ' '.join(a['meaningful_gains']), 'losses': ' '.join(a['meaningful_losses']), 'failures': ' | '.join(a['failures']),
               **{k: v['cand'] for k, v in t.items()}, **{f'v2_{k}': v['v2'] for k, v in t.items()},
               'goal1m_unsafe': r['cells']['goal_randomized_1.0']['unsafe'], 'backfall_success': r['cells']['goal_backfall_1.0']['success'],
               'success_0.25': r['cells']['goal_randomized_0.25']['success'], 'success_0.5': r['cells']['goal_randomized_0.5']['success']}
        self._csv('big_evals.csv', row)
        for k, v in t.items():
            self.logger.record(f'big/{k}', v['cand'])
        self.logger.record('big/score', a['score'])
        self.logger.record('big/best_score', self.st['best']['score'])
        self._log(f'{name} LARGE eval: {"eligible" if a["eligible"] else "NOT eligible"}, score {a["score"]:+.2f} +- {a["score_se"]:.2f}, '
                  f'gains {a["meaningful_gains"]}, losses {a["meaningful_losses"]}; best = {self.st["best"]["name"]}'
                  + (' (NEW BEST)' if new_best else '') + ('' if a['eligible'] else ' | ' + '; '.join(a['failures'][:4])))
        if self.st['big_fails'] >= self.p['big_fails']:
            return self._stop(f'{self.st["big_fails"]} consecutive ineligible large evaluations (unsafe / walking collapse / joint limits)',
                              failures=a['failures'])
        since = mark - self.st['best']['new_steps']
        if mark >= self.p['plateau'] and since >= self.p['plateau']:
            return self._stop(f'plateau: no new best for {since:,} new steps (best {self.st["best"]["name"]})')

    # ------------------------------------------------------------------ adaptive budget
    def _budget_decision(self):
        end, cap = self.st['allowed_end'], self.p['cap']
        win = self.p['window'] if end <= self.p['milestone'] else self.p['increment']
        improved = self._new() - self.st['best']['new_steps'] < win and self.st['best']['new_steps'] > 0
        if end >= cap:
            justified = self._new() - self.st['best']['new_steps'] < self.p['window'] and self.st['best']['new_steps'] > 0
            self.st['further_training_justified'] = bool(justified)
            return self._stop(f'cap {cap:,} reached; further training {"IS" if justified else "is NOT"} justified '
                              f'(best {self.st["best"]["name"]} at {self.st["best"]["new_steps"]:,})', further_training_justified=justified)
        if improved:
            self.st['allowed_end'] = min(end + self.p['increment'], cap)
            self._log(f'budget: best improved within the last {win:,} steps -> continue to {self.st["allowed_end"]:,} (cap {cap:,})')
            self._save()
        else:
            self._stop(f'budget checkpoint {end:,}: no meaningful improvement of the best within the last {win:,} steps (plateau)')
