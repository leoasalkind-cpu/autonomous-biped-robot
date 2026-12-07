"""TensorBoard logging for v2: per-step reward terms / penalties / safety signals (v2/*), whole-episode gait
statistics (episodes/*) and the curricula (curriculum/*). Writes episodes.jsonl and training_summary.json."""
import json
from pathlib import Path

import numpy as np
from stable_baselines3.common.callbacks import BaseCallback

STEP_KEYS = ('forward_velocity', 'vx_avg', 'penalty_scale', 'leg_contacts', 'clipped_joints', 'real_step', 'alt_step',
             'impact_bw', 'impact_raw_bw', 'peak_torque_stall', 'tilt_deg', 'knee_min')
CURRICULUM_KEYS = ('ref_amp', 'imitation_weight', 'speed_level')
EPISODE_KEYS = ('survived', 'fell', 'broke', 'seconds', 'command_mps', 'forward_m', 'forward_speed_mps', 'lateral_m',
                'real_steps', 'alternating_steps', 'alternating_share', 'alt_steps_per_s', 'mean_step_clearance_mm',
                'mean_airtime_s', 'mean_stance_slip_speed_mps', 'leg_contact_steps', 'max_tilt_deg', 'max_impact_bw',
                'clipping_pct', 'min_knee_deg', 'mean_abs_residual_rad', 'success')


def summarize(eps):
    if not eps:
        return {'episodes': 0}
    col = lambda k: np.array([e[k] for e in eps], float)
    secs = max(col('seconds').sum(), 1e-9)
    return {'episodes': len(eps), 'survival_rate': float(col('survived').mean()), 'fall_rate': float(col('fell').mean()),
            'hardware_stop_rate': float(col('broke').mean()), 'mean_seconds': float(col('seconds').mean()),
            'mean_forward_m': float(col('forward_m').mean()), 'forward_speed_mps': float(col('forward_m').sum() / secs),
            'mean_abs_lateral_m': float(np.abs(col('lateral_m')).mean()),
            'alt_steps_per_s': float(col('alternating_steps').sum() / secs),
            'mean_alternating_share': float(col('alternating_share').mean()),
            'mean_step_clearance_mm': float(col('mean_step_clearance_mm').mean()),
            'mean_slip_speed_mps': float(col('mean_stance_slip_speed_mps').mean()),
            'episodes_with_leg_contact': int((col('leg_contact_steps') > 0).sum()),
            'max_tilt_deg': float(col('max_tilt_deg').max()), 'success_rate': float(col('success').mean())}


class V2Stats(BaseCallback):
    def __init__(self, run_dir, check_finite=False):
        super().__init__()
        self.run_dir = Path(run_dir)
        self.check_finite = check_finite
        self._sums, self._n = {}, 0
        self._eps, self.all_eps = [], []
        self.nonfinite = 0
        self._log = None

    def _on_training_start(self):
        self._log = open(self.run_dir / 'episodes.jsonl', 'a')

    def _on_step(self):
        infos = self.locals['infos']
        if self.check_finite:
            for arr in (self.locals['new_obs'], self.locals['rewards'], self.locals['actions']):
                if not np.all(np.isfinite(arr)):
                    self.nonfinite += 1
                    raise FloatingPointError('non-finite value in obs/rewards/actions')
        for info in infos:
            for k, v in info.items():
                if k.startswith(('rew/', 'pen/')) or k in STEP_KEYS or k in CURRICULUM_KEYS:
                    self._sums[k] = self._sums.get(k, 0.0) + float(v)
            self._n += 1
            m = info.get('episode_metrics')
            if m is not None:
                rec = {'timestep': int(self.num_timesteps), **{k: float(v) for k, v in m.items()}}
                self._eps.append(rec)
                self.all_eps.append(rec)
                self._log.write(json.dumps(rec) + '\n')
        return True

    def _on_rollout_end(self):
        for k, v in self._sums.items():
            group = 'curriculum' if k in CURRICULUM_KEYS else 'v2'
            self.logger.record(f'{group}/{k}', v / max(self._n, 1))
        if self._eps:
            for k in EPISODE_KEYS:
                self.logger.record(f'episodes/{k}', float(np.mean([e[k] for e in self._eps])))
            self.logger.record('episodes/count', len(self._eps))
        self._sums, self._n, self._eps = {}, 0, []
        self._log.flush()

    def _on_training_end(self):
        if self._log:
            self._log.close()

    def summary(self):
        n = len(self.all_eps)
        return {'whole_run': summarize(self.all_eps), 'last_20pct_of_episodes': summarize(self.all_eps[int(0.8 * n):]),
                'nonfinite_events': self.nonfinite}
