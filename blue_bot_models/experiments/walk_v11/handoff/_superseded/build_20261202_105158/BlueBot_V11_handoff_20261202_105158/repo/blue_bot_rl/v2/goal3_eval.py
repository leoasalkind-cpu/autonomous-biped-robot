"""Goal V3 evaluation: identical fixed seeds and physics for every policy (used by callbacks_goal3.py during training and
by scripts/v3_select_goal.py afterwards). Cells, each reported separately (no average hides a failure):
  goal_<case>_<D>      goal reaching D = 0.25 / 0.5 / 1.0 m with Goal V2's evaluation profile (0.05 m/s, 0.01 m/s^2)
  vel_<case>           fixed walk-stop-walk command sequence (env_goal3.EVAL_SEQUENCE): speed tracking, stopping
  case = randomized (physics level 1) | backfall (fitted real backward-fall case, nominal physics)
Policies trained before Goal V3 (goal version <= 2) are evaluated with the gait gate OFF (they step in place at 0 m/s,
as trained); Goal V3 policies with the gate ON. Selection uses physical metrics only - never the reward."""
import json
from pathlib import Path

import numpy as np

TARGETS = (0.25, 0.5, 1.0)
CASES = ('randomized', 'backfall')
_CACHE = {}


def policy_uses_gate(policy_dir_or_cfg):
    """True for Goal V3 policies (config goal version 3)."""
    if isinstance(policy_dir_or_cfg, dict):
        cfg = policy_dir_or_cfg
    else:
        p = Path(policy_dir_or_cfg)
        p = p if p.is_dir() else p.parent.parent          # checkpoints/<name>.zip -> run dir
        cfg = json.loads((p / 'config_v2.json').read_text())
    return (cfg.get('robust', {}).get('goal', {}).get('version', 1)) >= 3


def run_episode(task):
    model_zip, vecnorm, cfg_d, kind, case, target, seed, gate = task
    from stable_baselines3 import PPO
    from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize
    from blue_bot_rl.v2.env_goal3 import BlueBotGoal3Env
    key = (model_zip, vecnorm)
    if key not in _CACHE:
        _CACHE.clear()
        vn = VecNormalize.load(vecnorm, DummyVecEnv([lambda: BlueBotGoal3Env(cfg_d)]))
        vn.training = False
        _CACHE[key] = (PPO.load(model_zip, device='cpu'), vn)
    model, vn = _CACHE[key]
    env = BlueBotGoal3Env(cfg_d)
    env.ref_amp = 0.7325
    env.eval_case, env.eval_mode, env.eval_gate, env.eval_distance = case, kind, gate, target
    env.cfg.randomization.enabled = case == 'randomized'
    obs, _ = env.reset(seed=seed, options={'target_m': target if kind == 'goal' else 0.25, 'mode': kind})
    while True:
        a, _ = model.predict(vn.normalize_obs(obs[None]), deterministic=True)
        obs, _, term, trunc, info = env.step(a[0])
        if term or trunc:
            m = info['episode_metrics']
            secs = max(m['seconds'], 1e-9)
            stop = next((k for k in ('tilt', 'gyro', 'heading') if m.get(f'stop_{k}')), '')
            return (kind, case, target), {
                'reached': m['reached'], 'final_distance_m': m['final_distance_m'], 'forward_m': m['forward_disp_m'],
                'abs_lateral_m': abs(m['lateral_disp_m']), 'heading_dev_deg': m['max_heading_dev_deg'], 'lr_asym_deg': m['lr_asym_deg'],
                'back_tilt_deg': m['max_back_tilt_deg'], 'alt_per_s': m['alternating_steps'] / secs, 'clear_mm': m['mean_step_clearance_mm'],
                'slip_mm_s': 1000 * m['stance_slip_m'] / secs, 'impact_bw': m['max_impact_bw'], 'lim_ticks': m['lim_viol_ticks'],
                'time_to_target_s': m['time_to_target_s'], 'vel_rmse': m['vel_rmse'], 'vel_rmse_moving': m['vel_rmse_moving'],
                'dist_error_m': m['dist_error_m'], 'stop_drift_m': m['stop_drift_max_m'], 'travel_after_stop_m': m['travel_after_stop_m'],
                'lat_rate_mm_s': abs(m['lat_rate_mm_s']), 'moving_alt_per_s': m['moving_alt_per_s'],
                'fell': float(m['fell'] and not stop), 'hw_stop': m['broke'], 'stop_tilt': float(stop == 'tilt'),
                'stop_gyro': float(stop == 'gyro'), 'stop_heading': float(stop == 'heading')}


def evaluate(pool, model_zip, vecnorm, cfg_d, seeds_goal_rand, seeds_goal_back, seeds_vel, gate, targets=TARGETS):
    tasks = [(model_zip, vecnorm, cfg_d, 'goal', 'randomized', t, s, gate) for t in targets for s in seeds_goal_rand]
    tasks += [(model_zip, vecnorm, cfg_d, 'goal', 'backfall', t, s, gate) for t in targets for s in seeds_goal_back]
    tasks += [(model_zip, vecnorm, cfg_d, 'velocity', c, 0.0, s, gate) for c in CASES for s in seeds_vel]
    res = pool.map(run_episode, tasks, chunksize=1)
    out = {}
    for kind, case, t in sorted({k for k, _ in res}):
        ms = [m for k, m in res if k == (kind, case, t)]
        mean = lambda k: float(np.nanmean([m[k] for m in ms])) if any(np.isfinite(m[k]) for m in ms) else float('nan')
        unsafe = [max(m['fell'], m['hw_stop'], m['stop_tilt'], m['stop_gyro'], m['stop_heading']) for m in ms]
        name = f'goal_{case}_{t}' if kind == 'goal' else f'vel_{case}'
        out[name] = {'n': len(ms), 'success': mean('reached'), 'unsafe': float(np.mean(unsafe)),
                     **{k: mean(k) for k in ms[0] if k not in ('reached',)}}
    return out


def selection_key(r):
    """Lower is better. (1) safety: falls + floor stops over ALL cells; (2) 1 m goal success; then a quality score of
    straight-line stability, stopping accuracy, velocity tracking and gait quality, with a hard penalty when walking
    quality collapses (an apparently good score must not hide shuffling / standing still)."""
    unsafe = float(np.mean([v['unsafe'] for v in r.values()]))
    one = [r[k] for k in ('goal_randomized_1.0', 'goal_backfall_1.0') if k in r]
    s1 = float(np.mean([v['success'] for v in one]))
    vel = [r[k] for k in ('vel_randomized', 'vel_backfall') if k in r]
    nz = lambda x, d=0.0: d if not np.isfinite(x) else x
    m = lambda cells, k: nz(float(np.nanmean([c[k] for c in cells])) if cells else float('nan'))
    straight = m(one, 'abs_lateral_m') / 0.10 + m(one, 'heading_dev_deg') / 20.0 + m(vel, 'lat_rate_mm_s') / 5.0
    stopping = m(one, 'final_distance_m') / 0.10 + m(vel, 'stop_drift_m') / 0.05 + abs(m(vel, 'travel_after_stop_m')) / 0.05
    tracking = m(vel, 'vel_rmse_moving') / 0.005
    alt, clear = m(vel, 'moving_alt_per_s'), m(vel, 'clear_mm')
    gait = -min(alt / 2.0, 1.0) - min(clear / 10.0, 1.0) + m(vel, 'slip_mm_s') / 20.0 + m(one + vel, 'lim_ticks') / 50.0
    collapse = 10.0 if (alt < 2.0 or clear < 8.0) else 0.0
    return (round(unsafe / 0.05), -round(s1 / 0.05), straight + stopping + 0.5 * tracking + 0.5 * gait + collapse)


def headline(r):
    flat = {}
    for k, v in r.items():
        flat[f'{k}_unsafe'] = v['unsafe']
        if k.startswith('goal_'):
            flat[f'{k}_success'] = v['success']
    for k in ('goal_randomized_1.0',):
        for q in ('final_distance_m', 'forward_m', 'abs_lateral_m', 'heading_dev_deg', 'alt_per_s', 'clear_mm', 'slip_mm_s', 'lim_ticks'):
            if k in r:
                flat[f'g1m_{q}'] = r[k][q]
    for k in ('vel_randomized', 'vel_backfall'):
        for q in ('vel_rmse_moving', 'stop_drift_m', 'travel_after_stop_m', 'lat_rate_mm_s', 'moving_alt_per_s', 'clear_mm', 'slip_mm_s'):
            if k in r:
                flat[f'{k}_{q}'] = r[k][q]
    return flat
