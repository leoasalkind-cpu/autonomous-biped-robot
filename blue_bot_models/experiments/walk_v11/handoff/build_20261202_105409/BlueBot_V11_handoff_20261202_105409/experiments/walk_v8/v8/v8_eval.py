"""V8 matched evaluation (EVALUATION ONLY, simulation).

Every policy runs in the SAME environment (env_v8.V8Env, 1.806 kg) on the SAME (placement, seed, grip) episodes: physics, randomization
draws, sensor noise, start state and floor friction are identical; only the walker differs.
  PARENT     the deployed V06-A2 400K composite (V8Env with e = 0: identical to the Pi walker, v8_preflight)
  V8:<zip>   a V8 checkpoint (deterministic)
Start: the Pi floor launcher (servos hold the crouch for 2.0 s = the static check, gait phase 0, no kick; a start that cannot hold the
crouch is re-drawn, as the Pi's static check would refuse it). Profiles: 'pi' (0 -> 0.025 m/s at 0.010 m/s^2, 250 ticks, then the
Pi return-to-crouch) and 'native' (V06-A2's 0.065 m/s, ramp 0.013 m/s^2, 10 s; regression check). Grip conditions: 'A' and 'B' (the
frozen probe levels) and 'N' (normal/high: mu ~ U(0.5, 1.2) per seed, V06-A2's own range, the same draw for every policy).
EVERY attempted episode is counted (a start still unstandable after the re-draws counts as a failed walk and a failed return).

Per-episode metrics (simulation truth): travel_m (torso along the start heading), travel_ratio (/ the profile's planned distance:
pi 93.75 mm, native 487.5 mm), slide_mm / slide_rate (planted-foot sliding, mm and mm/s of walking), steps (clean alternating steps),
clear_mm (median swing clearance), shuffle_frac (swings < 3 mm), drag_share, lat_m / head_deg (end) and their maxima, startup pitch /
roll peaks (0-1.5 s), stopped (protective stop: tilt 15 deg / rotation 3 rad/s / heading 20 deg / fall / 3 BW), completed (all walking
ticks), ret_success (Pi return completed without a trip; pi profile).
  walk_score = clip(travel_ratio, -0.5, 1.2) - 1.0 stopped - 0.5 shuffle_frac - min(1, max(0, slide_rate - 20) / 60) - drag_share
               - 0.03 max(0, max|startup pitch| - 5) - 0.5 [steps < 4]
               -> standing still ~ -0.5, sliding both feet (no clean steps, high slide) <= ~0, lunging and falling <= ~0
  walk_ok    = completed & steps >= 4 & travel_ratio >= 0.5 & slide_rate <= 40 mm/s & shuffle_frac <= 0.25 & drag_share <= 0.2
"""
import json
import math
import multiprocessing as mp
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as CM  # noqa: E402

PROFILES = ('pi', 'native')
GRIPS = ('A', 'B', 'N')
NORMAL_RANGE = (0.5, 1.2)
JOINTS = ['L_hip_roll', 'L_hip_pitch', 'L_knee', 'L_ankle', 'R_hip_roll', 'R_hip_pitch', 'R_knee', 'R_ankle']
KEYS = ['walk_ok', 'walk_score', 'completed', 'stopped', 'ret_success', 'travel_m', 'travel_ratio', 'slide_mm', 'slide_rate', 'steps',
        'clear_mm', 'shuffle_frac', 'drag_share', 'lat_m_abs', 'lat_max_m', 'head_deg', 'head_max_deg', 'pitch_fwd_15', 'pitch_back_15',
        'roll_abs_15', 'standable', 'e_abs_mean']
_W = {}


def seeds(block, n, offset=0):
    b = CM.SEEDS[block] + offset
    return list(range(b, b + n))


def grip_mu(grip, seed, fr):
    if grip == 'A':
        return float(fr['A']['mu'])
    if grip == 'B':
        return float(fr['B']['mu'])
    if grip == 'N':
        return float(np.random.default_rng([int(seed), 88]).uniform(*NORMAL_RANGE))
    return float(grip)                                   # a numeric grip (probe)


# --------------------------------------------------------------------------------------------------------- worker side
def _env():
    if 'env' not in _W:
        import torch as th
        th.set_num_threads(1)
        from env_v8 import V8Env
        env = V8Env(CM.v8_config('eval', {'kind': 'parent'}))
        CM.push_state(env)
        _W['env'] = env
    return _W['env']


def _policy(name):
    _W.setdefault('pol', {})
    if name not in _W['pol']:
        if name == 'PARENT':
            _W['pol'][name] = None
        elif name.startswith('V8:'):
            from stable_baselines3 import PPO
            _W['pol'][name] = PPO.load(name[3:], device='cpu')
        else:
            raise ValueError(name)
    return _W['pol'][name]


def run(task):
    """task: policy, profile, placement, kg, seed, mu, [trace, capture] -> row (+ trace / capture)."""
    import mujoco
    env = _env()
    env.set_eval(task['placement'], task['kg'], task['profile'], task['mu'], trace=bool(task.get('trace') or task.get('capture')))
    pol = _policy(task['policy'])
    cap, orig = [], None
    if task.get('capture'):
        orig = mujoco.mj_step
        e0 = env.env

        def step_cap(m, d, *a):
            orig(m, d, *a)
            if m is e0.model and int(round(d.time / m.opt.timestep)) % 4 == 0:
                cap.append((float(d.time), d.qpos.copy()))
        mujoco.mj_step = step_cap
    try:
        obs, info = env.reset(seed=int(task['seed']))
        e = env.env
        t_start = float(e.data.time)
        if task.get('capture'):
            cap.append((t_start, e.data.qpos.copy()))
        env.ret_trace = None
        while True:
            a = np.zeros(8) if pol is None else pol.predict(obs[None], deterministic=True)[0][0]
            obs, _, term, trunc, info = env.step(a)
            if term or trunc:
                break
    finally:
        if orig is not None:
            mujoco.mj_step = orig
    v = dict(info['v8'])
    row = {k: task[k] for k in ('policy', 'profile', 'placement', 'kg', 'seed', 'mu')}
    row['grip'] = task.get('grip', '')
    row.update(score(v))
    row['mass_kg'] = float(e.model.body_mass[1:].sum())
    if task.get('trace') or task.get('capture'):
        row['trace'] = env.trace
        row['ret_trace'] = getattr(env, 'ret_trace', None)
    if task.get('capture'):
        row['capture'] = {'t': [c[0] - t_start for c in cap], 'qpos': [c[1].tolist() for c in cap]}
    return row


def score(v):
    out = dict(v)
    walk_s = max(v['n_ticks'], 1) * 0.02
    out['slide_rate'] = v['slide_mm'] / walk_s
    out['shuffle_frac'] = v['shuffles'] / max(v['swings'], 1)
    out['lat_m_abs'] = abs(v['lat_m'])
    pk = max(abs(v['pitch_fwd_15']), abs(v['pitch_back_15']))
    out['walk_score'] = (float(np.clip(v['travel_ratio'], -0.5, 1.2)) - 1.0 * v['stopped'] - 0.5 * out['shuffle_frac']
                         - min(1.0, max(0.0, out['slide_rate'] - 20.0) / 60.0) - v['drag_share'] - 0.03 * max(0.0, pk - 5.0)
                         - 0.5 * float(v['steps'] < 4))
    out['walk_ok'] = float(v['completed'] > 0 and v['steps'] >= 4 and v['travel_ratio'] >= 0.5 and out['slide_rate'] <= 40.0
                           and out['shuffle_frac'] <= 0.25 and v['drag_share'] <= 0.2)
    if v['kind'] != 'pi':
        out['ret_success'] = float('nan')
    return out


# --------------------------------------------------------------------------------------------------------- driver side
def tasks_for(policies, profile, grip, seed_list, fr, placements=None):
    return [{'policy': p, 'profile': profile, 'placement': pl, 'kg': kg, 'seed': s, 'grip': grip, 'mu': grip_mu(grip, s, fr)}
            for s in seed_list for pl, kg in (placements or CM.EVAL_PLACEMENTS) for p in policies]


def evaluate(policies, profile, grip, seed_list, pool, fr, placements=None):
    return pool.map(run, tasks_for(policies, profile, grip, seed_list, fr, placements), chunksize=2)


def summarize(rows, policy):
    R = [r for r in rows if r['policy'] == policy]
    out = {'n': len(R)}
    for k in KEYS:
        vals = np.array([r[k] for r in R], float)
        vals = vals[np.isfinite(vals)]
        out[k] = float(vals.mean()) if len(vals) else float('nan')
    out['stop_reasons'] = {s: sum(1 for r in R if r['stop'] == s) for s in sorted({r['stop'] for r in R if r['stop']})}
    out['ret_reasons'] = {s: sum(1 for r in R if r.get('ret_reason') == s) for s in sorted({r.get('ret_reason') for r in R if r.get('ret_reason')})}
    return out


def paired(rows, a, b, key):
    """mean of (a - b) over identical episodes and a normal-approximation 95 % interval."""
    A = {(r['placement'], r['seed'], r['grip'], r['profile']): r[key] for r in rows if r['policy'] == a}
    Bm = {(r['placement'], r['seed'], r['grip'], r['profile']): r[key] for r in rows if r['policy'] == b}
    d = np.array([A[k] - Bm[k] for k in A if k in Bm and np.isfinite(A[k]) and np.isfinite(Bm[k])], float)
    if len(d) == 0:
        return {'mean': float('nan'), 'ci': [float('nan'), float('nan')], 'n': 0}
    se = float(d.std(ddof=1) / math.sqrt(len(d))) if len(d) > 1 else float('nan')
    return {'mean': float(d.mean()), 'ci': [float(d.mean() - 1.96 * se), float(d.mean() + 1.96 * se)], 'n': int(len(d))}


def pool(n=9):
    return mp.get_context('spawn').Pool(n)
