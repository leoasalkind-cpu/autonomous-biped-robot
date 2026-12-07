"""Held-out evaluation of goal-reaching checkpoints (used during training by callbacks_goal.py and afterwards by
scripts/v2_select_goal.py). Every checkpoint sees the SAME seeds and physics (goal env version 2 config):
  randomized : full-difficulty randomization (physics level 1: robust hardware model + capped CoM / ankle / IMU offsets),
               no fitted-case sampling
  backfall   : the real backward-fall case fitted on NOMINAL physics (env_goal.BACKFALL_FIT: CoM 30 mm behind, ankles
               +0.5 deg plantar, IMU 2 deg nose-down, servo kp x0.7 + 0.03 Nm friction; IMU static pitch -1.87 deg like
               the real -1.9, backward instability at 1.3-1.7 s) - no randomization stacked on top
Results are kept PER TARGET DISTANCE (0.25 / 0.5 / 1.0 m) - no combined average hides a failure at 1 m."""
import numpy as np

TARGETS = (0.25, 0.5, 1.0)
CASES = ('randomized', 'backfall')
_CACHE = {}


def run_episode(task):
    model_zip, vecnorm, cfg_d, target, seed, case = task
    from stable_baselines3 import PPO
    from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize
    from blue_bot_rl.v2.env_goal import BlueBotGoalEnv
    key = (model_zip, vecnorm)
    if key not in _CACHE:
        _CACHE.clear()
        vn = VecNormalize.load(vecnorm, DummyVecEnv([lambda: BlueBotGoalEnv(cfg_d)]))
        vn.training = False
        _CACHE[key] = (PPO.load(model_zip, device='cpu'), vn)
    model, vn = _CACHE[key]
    env = BlueBotGoalEnv(cfg_d)
    if not env.v2goal:
        raise ValueError('goal_eval needs a goal-env version-2 config (fitted backward-fall case)')
    env.ref_amp = 0.7325
    env.eval_distance = target
    env.eval_case = case
    env.cfg.randomization.enabled = case == 'randomized'
    obs, _ = env.reset(seed=seed, options={'target_m': target})
    while True:
        a, _ = model.predict(vn.normalize_obs(obs[None]), deterministic=True)
        obs, _, term, trunc, info = env.step(a[0])
        if term or trunc:
            m = info['episode_metrics']
            secs = max(m['seconds'], 1e-9)
            stop = next((k for k in ('tilt', 'gyro', 'heading') if m.get(f'stop_{k}')), '')
            return (case, target), {
                'reached': m['reached'], 'time_to_target_s': m['time_to_target_s'], 'final_distance_m': m['final_distance_m'],
                'forward_m': m['forward_disp_m'], 'abs_lateral_m': abs(m['lateral_disp_m']), 'heading_dev_deg': m['max_heading_dev_deg'],
                'lr_asym_deg': m['lr_asym_deg'], 'back_tilt_deg': m['max_back_tilt_deg'], 'alt_per_s': m['alternating_steps'] / secs,
                'clear_mm': m['mean_step_clearance_mm'], 'slip_mm_s': 1000 * m['stance_slip_m'] / secs, 'impact_bw': m['max_impact_bw'],
                'lim_ticks': m['lim_viol_ticks'], 'fell': float(m['fell'] and not stop), 'hw_stop': m['broke'],
                'stop_tilt': float(stop == 'tilt'), 'stop_gyro': float(stop == 'gyro'), 'stop_heading': float(stop == 'heading')}


def evaluate(pool, model_zip, vecnorm, cfg_d, seeds_randomized, seeds_backfall, targets=TARGETS):
    tasks = [(model_zip, vecnorm, cfg_d, t, s, 'randomized') for t in targets for s in seeds_randomized]
    tasks += [(model_zip, vecnorm, cfg_d, t, s, 'backfall') for t in targets for s in seeds_backfall]
    res = pool.map(run_episode, tasks, chunksize=1)
    out = {}
    for case in CASES:
        for t in targets:
            ms = [m for k, m in res if k == (case, t)]
            if not ms:
                continue
            mean = lambda k: float(np.nanmean([m[k] for m in ms])) if any(np.isfinite(m[k]) for m in ms) else float('nan')
            unsafe = [max(m['fell'], m['hw_stop'], m['stop_tilt'], m['stop_gyro'], m['stop_heading']) for m in ms]
            out[f'{case}_{t}'] = {'n': len(ms), 'success': mean('reached'), 'unsafe': float(np.mean(unsafe)),
                                  'falls': mean('fell'), 'hw_stops': mean('hw_stop'), 'stop_tilt': mean('stop_tilt'),
                                  'stop_gyro': mean('stop_gyro'), 'stop_heading': mean('stop_heading'),
                                  **{k: mean(k) for k in ('time_to_target_s', 'final_distance_m', 'forward_m', 'abs_lateral_m',
                                                          'heading_dev_deg', 'lr_asym_deg', 'back_tilt_deg', 'alt_per_s',
                                                          'clear_mm', 'slip_mm_s', 'impact_bw', 'lim_ticks')}}
    return out


def selection_key(r):
    """Lower is better. Priorities: (1) falls + floor safety stops, (2) 1 m success, (3) lateral drift + heading,
    (4) genuine steps + clearance, (5) slip + joint-limit violations, (6) stopping near the target."""
    cells = [v for v in r.values()]
    unsafe = float(np.mean([v['unsafe'] for v in cells]))
    one = [r[k] for k in ('randomized_1.0', 'backfall_1.0') if k in r]
    s1 = float(np.mean([v['success'] for v in one]))
    lat = float(np.mean([v['abs_lateral_m'] for v in one])) / 0.10 + float(np.mean([v['heading_dev_deg'] for v in one])) / 20.0
    steps = -min(float(np.mean([v['alt_per_s'] for v in one])) / 2.0, 1.0) - min(float(np.mean([v['clear_mm'] for v in one])) / 10.0, 1.0)
    slip = float(np.mean([v['slip_mm_s'] for v in one])) / 20.0 + float(np.mean([v['lim_ticks'] for v in one])) / 50.0
    stop = float(np.mean([v['final_distance_m'] for v in one])) / 0.10
    return (round(unsafe / 0.05), -round(s1 / 0.05), lat + 0.5 * steps + 0.3 * slip + 0.3 * stop)


def headline(r):
    """Flat dict for CSV / TensorBoard: success + unsafe per target and case, plus 1 m details."""
    flat = {}
    for k, v in r.items():
        flat[f'{k}_success'] = v['success']
        flat[f'{k}_unsafe'] = v['unsafe']
        flat[f'{k}_stop_tilt'] = v['stop_tilt']
        flat[f'{k}_stop_heading'] = v['stop_heading']
    one = r.get('randomized_1.0', {})
    for k in ('final_distance_m', 'forward_m', 'abs_lateral_m', 'heading_dev_deg', 'lr_asym_deg', 'back_tilt_deg', 'alt_per_s',
              'clear_mm', 'slip_mm_s', 'impact_bw', 'lim_ticks', 'time_to_target_s'):
        if k in one:
            flat[f'rand1m_{k}'] = one[k]
    return flat
