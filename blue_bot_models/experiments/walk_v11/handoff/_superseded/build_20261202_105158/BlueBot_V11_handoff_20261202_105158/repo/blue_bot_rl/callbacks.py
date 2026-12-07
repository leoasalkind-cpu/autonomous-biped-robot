"""Training callbacks: per-step gait/safety averages and whole-episode walking statistics for
TensorBoard, a JSON training summary, and finiteness checks."""
import json
import math
from pathlib import Path

import numpy as np
from stable_baselines3.common.callbacks import BaseCallback

INFO_KEYS = ('forward_velocity', 'tracking', 'step_gate', 'leg_contacts', 'clipped_joints', 'double_support',
             'peak_force_bw', 'peak_torque_stall', 'max_joint_speed_ratio', 'knee_min', 'penalty_scale')
EPISODE_KEYS = ('survived', 'fell', 'broke', 'seconds', 'forward_m', 'lateral_m', 'touchdowns', 'alternating_steps',
                'alternating_share', 'stance_slip_m', 'leg_contact_steps', 'leg_contact_share', 'max_leg_overlap_mm',
                'clipping_pct', 'min_knee_deg', 'swings', 'mean_swing_clearance_mm', 'max_swing_clearance_mm')


def summarize(episodes):
    if not episodes:
        return {'episodes': 0}
    col = lambda k: np.array([e[k] for e in episodes], dtype=float)
    out = {'episodes': len(episodes),
           'survival_rate': float(col('survived').mean()), 'fall_rate': float(col('fell').mean()),
           'hardware_stop_rate': float(col('broke').mean()), 'mean_episode_seconds': float(col('seconds').mean()),
           'mean_forward_m': float(col('forward_m').mean()), 'max_forward_m': float(col('forward_m').max()),
           'mean_forward_speed_mps': float(col('forward_m').sum() / max(col('seconds').sum(), 1e-9)),
           'mean_abs_lateral_m': float(np.abs(col('lateral_m')).mean()),
           'mean_touchdowns': float(col('touchdowns').mean()),
           'mean_alternating_steps': float(col('alternating_steps').mean()),
           'alternating_steps_per_second': float(col('alternating_steps').sum() / max(col('seconds').sum(), 1e-9)),
           'mean_alternating_share': float(col('alternating_share').mean()),
           'mean_stance_slip_m': float(col('stance_slip_m').mean()),
           'stance_slip_per_forward_m': float(col('stance_slip_m').sum() / max(np.clip(col('forward_m'), 0, None).sum(), 1e-9)),
           'episodes_with_leg_contact': int((col('leg_contact_steps') > 0).sum()),
           'mean_leg_contact_share': float(col('leg_contact_share').mean()),
           'max_leg_overlap_mm': float(col('max_leg_overlap_mm').max()),
           'mean_clipping_pct': float(col('clipping_pct').mean()),
           'min_knee_deg': float(col('min_knee_deg').min())}
    if all('swings' in e for e in episodes):
        sw = col('swings')
        out['swings_per_episode'] = float(sw.mean())
        out['mean_swing_clearance_mm'] = float((col('mean_swing_clearance_mm') * sw).sum() / max(sw.sum(), 1))
        out['max_swing_clearance_mm'] = float(col('max_swing_clearance_mm').max())
    return out


class EpisodeStats(BaseCallback):
    """TensorBoard: blue_bot/* (per-step averages) and episodes/* (whole-episode walking statistics) each
    rollout. Writes summary_path (JSON) at the end. check_finite raises on NaN/Inf."""

    def __init__(self, check_finite=False, summary_path=None):
        super().__init__()
        self.check_finite = check_finite
        self.summary_path = Path(summary_path) if summary_path else None
        self.nonfinite = {'obs': 0, 'actions': 0, 'rewards': 0, 'infos': 0}
        self.steps_checked = 0
        self.episodes = {'fell': 0, 'broke': 0, 'survived': 0, 'lengths': []}
        self.episode_log = []          # every finished episode's metrics (+ timestep)
        self._rollout_eps = []
        self.train_values = []
        self._sums, self._n = {}, 0

    def _on_rollout_start(self):
        vals = {k: float(v) for k, v in self.model.logger.name_to_value.items() if k.startswith('train/')}
        if vals:
            self.train_values.append(vals)
        self._sums, self._n, self._rollout_eps = {}, 0, []

    def _on_step(self):
        loc = self.locals
        if self.check_finite:
            self.steps_checked += 1
            for key, arr in (('obs', loc.get('new_obs')), ('actions', loc.get('actions')), ('rewards', loc.get('rewards'))):
                if arr is not None and not np.all(np.isfinite(arr)):
                    self.nonfinite[key] += 1
        for info, done in zip(loc['infos'], loc['dones']):
            for k in INFO_KEYS:
                v = info.get(k)
                if v is not None:
                    if self.check_finite and not math.isfinite(float(v)):
                        self.nonfinite['infos'] += 1
                    self._sums[k] = self._sums.get(k, 0.0) + float(v)
            self._n += 1
            if done:
                ep = info.get('episode')
                if ep:
                    self.episodes['lengths'].append(int(ep['l']))
                if info.get('broke'):
                    self.episodes['broke'] += 1
                elif info.get('fell'):
                    self.episodes['fell'] += 1
                else:
                    self.episodes['survived'] += 1
                m = info.get('episode_metrics')
                if m:
                    m = {k: float(m[k]) for k in EPISODE_KEYS if k in m}
                    m['timestep'] = int(self.num_timesteps)
                    self.episode_log.append(m)
                    self._rollout_eps.append(m)
        if self.check_finite and any(self.nonfinite.values()):
            raise FloatingPointError(f'non-finite values during rollout: {self.nonfinite}')
        return True

    def _on_rollout_end(self):
        for k, v in self._sums.items():
            self.logger.record(f'blue_bot/{k}', v / max(self._n, 1))
        s = summarize(self._rollout_eps)
        for k, v in s.items():
            self.logger.record(f'episodes/{k}', v)

    def summary(self):
        n = len(self.episode_log)
        last = self.episode_log[int(0.8 * n):] if n else []
        return {'whole_run': summarize(self.episode_log), 'last_20pct_of_episodes': summarize(last),
                'episode_endings': {k: v for k, v in self.episodes.items() if k != 'lengths'}}

    def _on_training_end(self):
        self._on_rollout_start()
        if self.summary_path:
            self.summary_path.write_text(json.dumps({**self.summary(), 'train_losses_last': self.train_values[-1:]
                                                     if self.train_values else []}, indent=2) + '\n')
            (self.summary_path.parent / 'episodes.jsonl').write_text(
                ''.join(json.dumps(e) + '\n' for e in self.episode_log))
