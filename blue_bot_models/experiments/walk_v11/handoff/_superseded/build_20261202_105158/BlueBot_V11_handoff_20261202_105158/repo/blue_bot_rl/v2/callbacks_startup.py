"""Goal SU pilot callbacks (SIMULATION ONLY).

SUSchedule: introduction level lam = level_max x min(1, new_steps / (ramp_frac x total)) pushed to every worker after
each rollout; a checkpoint (model without the PPO-health wrapper + its VecNormalize + curriculum + config) every
`ckpt_every` new steps; at every checkpoint a QUICK guard (su_eval.QUICK_CELLS, Goal V2 on the same seeds) that STOPS
the pilot on collapse: unsafe stops > Goal V2 + 0.25, startup alternating touchdowns < 0.7 x Goal V2, or startup forward
travel < Goal V2 - 15 mm. A stop from the PPO-health monitor (health.reason) also ends the run. State in su_state.json.
"""
import json
import multiprocessing as mp
import time
from pathlib import Path

import numpy as np
from stable_baselines3.common.callbacks import BaseCallback

from blue_bot_rl.v2 import su_eval as E


class SUSchedule(BaseCallback):
    def __init__(self, run_dir, baseline, total, cfg_d, ckpt_every=50_000, level_max=0.6, ramp_frac=0.6, health=None,
                 quick=True):
        super().__init__()
        self.dir, self.baseline, self.total, self.cfg_d = Path(run_dir), str(baseline), int(total), cfg_d
        self.every, self.level_max, self.ramp_frac, self.health, self.quick = int(ckpt_every), level_max, ramp_frac, health, quick
        self.origin, self.next_ck, self.stop, self.state = None, None, None, {'checkpoints': [], 'guard': []}
        self._base_rows = None

    def _on_training_start(self):
        self.origin = int(self.num_timesteps)
        self.next_ck = self.origin + self.every
        (self.dir / 'checkpoints').mkdir(parents=True, exist_ok=True)
        self._set_level()

    def level(self):
        done = int(self.num_timesteps) - (self.origin or 0)
        return float(self.level_max * min(1.0, done / max(self.ramp_frac * self.total, 1)))

    def _set_level(self):
        lam = self.level()
        self.training_env.env_method('set_su_level', lam)
        self.logger.record('su/level', lam)

    def _on_rollout_end(self):
        self._set_level()

    def _save(self):
        k = (int(self.num_timesteps) - self.origin) // 1000
        stem = self.dir / 'checkpoints' / f'checkpoint_{k}k'
        self.model.save(str(stem) + '.zip', exclude=['train'])          # PPOHealth's wrapper is not serializable
        self.training_env.save(str(stem) + '_vecnormalize.pkl')
        cur = self.training_env.env_method('curriculum_state')[0]
        Path(str(stem) + '_curriculum.json').write_text(json.dumps(cur, indent=1))
        Path(str(stem) + '_config.json').write_text(json.dumps(self.cfg_d, indent=1))
        self.state['checkpoints'].append({'name': stem.name, 'new_steps': k * 1000, 'level': self.level(), 'time': time.time()})
        return stem

    def _guard(self, stem):
        with mp.get_context('spawn').Pool(8) as pool:
            pols = {'cand': (str(stem) + '.zip', str(stem) + '_vecnormalize.pkl')}
            if self._base_rows is None:
                pols['base'] = self.baseline
            r = E.evaluate(pool, pols, E.QUICK_CELLS, seconds=8.0)
        if self._base_rows is None:
            self._base_rows = r['base']
        c, b = r['cand']['randomized'], self._base_rows['randomized']
        m = lambda rows, k: float(np.nanmean([x[k] for x in rows]))
        g = {'checkpoint': stem.name, 'unsafe': m(c, 'unsafe'), 'unsafe_v2': m(b, 'unsafe'), 'su_alt': m(c, 'su_alt_steps'),
             'su_alt_v2': m(b, 'su_alt_steps'), 'su_fwd_mm': m(c, 'su_fwd_mm'), 'su_fwd_mm_v2': m(b, 'su_fwd_mm'),
             'su_roll_rms': m(c, 'su_roll_rms_deg'), 'su_roll_rms_v2': m(b, 'su_roll_rms_deg')}
        self.state['guard'].append(g)
        why = []
        if g['unsafe'] > g['unsafe_v2'] + 0.25:
            why.append(f'unsafe {g["unsafe"]:.2f} > Goal V2 {g["unsafe_v2"]:.2f} + 0.25')
        if g['su_alt'] < 0.7 * g['su_alt_v2']:
            why.append(f'startup alternating touchdowns {g["su_alt"]:.2f} < 0.7 x Goal V2 {g["su_alt_v2"]:.2f}')
        if g['su_fwd_mm'] < g['su_fwd_mm_v2'] - 15.0:
            why.append(f'startup forward {g["su_fwd_mm"]:.1f} mm < Goal V2 {g["su_fwd_mm_v2"]:.1f} - 15')
        print(f'[SU guard] {stem.name}: unsafe {g["unsafe"]:.2f} (V2 {g["unsafe_v2"]:.2f}), startup roll RMS '
              f'{g["su_roll_rms"]:.2f} (V2 {g["su_roll_rms_v2"]:.2f}) deg, alt {g["su_alt"]:.1f} (V2 {g["su_alt_v2"]:.1f}), '
              f'fwd {g["su_fwd_mm"]:.0f} (V2 {g["su_fwd_mm_v2"]:.0f}) mm' + (f'  -> STOP: {"; ".join(why)}' if why else ''), flush=True)
        if why:
            self.stop = 'collapse guard: ' + '; '.join(why)

    def _write(self):
        self.state.update({'stopped': self.stop, 'level_now': self.level(), 'origin': self.origin})
        (self.dir / 'su_state.json').write_text(json.dumps(self.state, indent=1, default=float) + '\n')

    def _on_step(self):
        if self.health is not None and self.health.reason and not self.stop:
            self.stop = self.health.reason
        if int(self.num_timesteps) >= self.next_ck:
            self.next_ck += self.every
            stem = self._save()
            if self.quick:
                self._guard(stem)
            self._write()
        if self.stop:
            print(f'[SU] STOPPING: {self.stop}', flush=True)
            self._write()
            return False
        return True

    def _on_training_end(self):
        self._write()
