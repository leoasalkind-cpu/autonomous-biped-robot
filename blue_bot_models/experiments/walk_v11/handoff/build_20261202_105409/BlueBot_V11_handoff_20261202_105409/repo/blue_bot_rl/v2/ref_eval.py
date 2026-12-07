"""Dynamic evaluation of a stepping reference: play it open loop (zero residual) through the full v1 servo
model under gravity and ground contact, and measure real stepping with the corrected GaitTracker."""
from __future__ import annotations

import numpy as np

from blue_bot_rl.v2.config_v2 import V2Config, default_config
from blue_bot_rl.v2.reference import ReferenceParams


def make_config(params: ReferenceParams | dict, seconds=10.0, robot=None, randomize=False) -> V2Config:
    cfg = default_config()
    cfg.reference = params if isinstance(params, ReferenceParams) else ReferenceParams.from_dict(params)
    c = cfg.base.command
    c.gait_period = c.gait_period_fast = cfg.reference.period
    c.swing_ratio = cfg.reference.swing_frac
    c.swing_height = cfg.reference.lift_m
    cfg.base.episode_seconds = seconds
    cfg.residual.reliance_curriculum = False
    cfg.residual.speed_curriculum = False
    for k, v in (robot or {}).items():
        setattr(cfg.base.robot, k, v)
    cfg.base.randomization.enabled = bool(randomize)
    return cfg


def rollout(params, seconds=10.0, seed=0, speed=0.0, robot=None, randomize=False, record=False, env=None):
    """Returns (episode metrics dict, trace dict or None)."""
    from blue_bot_rl.v2.env_v2 import BlueBotV2Env
    if env is None:
        env = BlueBotV2Env(make_config(params, seconds, robot, randomize))
    env.reset(seed=seed, options={'speed': speed})
    zero = np.zeros(env.nu)
    trace = {k: [] for k in ('t', 'loads', 'clear', 'tilt', 'q', 'q_ref', 'impact', 'xy')} if record else None
    while True:
        _, _, term, trunc, info = env.step(zero)
        if record:
            trace['t'].append(env.episode.t)
            trace['loads'].append(env.tracker.loads / env.weight)
            trace['clear'].append(env.tracker.clearance.copy())
            trace['tilt'].append(info['tilt_deg'])
            trace['q'].append(env.data.qpos[env.qpos_idx].copy())
            trace['q_ref'].append(env.v2.q_ref.copy())
            trace['impact'].append(info['impact_bw'])
            trace['xy'].append(env.data.qpos[0:2].copy())
        if term or trunc:
            return info['episode_metrics'], ({k: np.array(v) for k, v in trace.items()} if record else None)


def score(m, seconds):
    """Scalar for the reference search: repeated alternating real steps with clearance, staying up, upright,
    without slip, drift, collisions or hardware stops."""
    survived = m['seconds'] / seconds
    rate = min(m['alt_steps_per_s'] / max(m['scheduled_steps_per_s'], 1e-9), 1.0)
    clear = min(m['mean_step_clearance_mm'] / 14.0, 1.0) * (0.5 + 0.5 * min(m['min_step_clearance_mm'] / 7.0, 1.0))
    bal = (m['steps_left'] + 1) / (m['steps_right'] + 1)
    balance = min(bal, 1 / bal)
    tilt = np.exp(-max(m['max_tilt_deg'] - 8.0, 0.0) / 8.0)
    slip = np.exp(-m['mean_stance_slip_speed_mps'] / 0.03)
    drift = np.exp(-(abs(m['lateral_m']) + 0.5 * abs(m['forward_m'] - m['command_mps'] * m['seconds'])) / 0.15)
    yaw = np.exp(-abs(m['yaw_drift_deg']) / 45.0)
    safe = 0.2 if (m['broke'] or m['leg_contact_steps'] > 0) else 1.0
    impact = np.exp(-max(m['max_impact_bw'] - 2.0, 0.0)) * np.exp(-max(m['max_impact_raw_bw'] - 4.0, 0.0) / 2.0)
    return float(survived ** 2 * (0.1 + rate) * (0.2 + clear) * (0.5 + 0.5 * balance) * tilt * slip * drift * yaw
                 * safe * impact)
