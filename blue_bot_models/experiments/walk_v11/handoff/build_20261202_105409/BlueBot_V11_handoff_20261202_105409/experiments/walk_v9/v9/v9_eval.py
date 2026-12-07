"""V9 matched evaluation (EVALUATION ONLY, simulation). Every policy runs the SAME episodes (placement, seed, grip -> friction mu,
start state, sensor noise); only the walker differs.
  V8C       frozen V8-C 8.5M (the Pi's checkpoint, deterministic) - the baseline
  V9:<zip>  a V9 checkpoint (deterministic)
Profile: the actual Pi launcher, 10 s from rest (2 s static hold in the crouch, gait phase 0, NO kick / external push),
0 -> 0.025 m/s at 0.010 m/s^2 (219 mm commanded), then the Pi return to crouch. Grips: low / medium / normal = V8-C's friction bands,
mu drawn per seed (identical for every policy). EVERY attempted episode counts (an unstandable start after V8's re-draws counts as a
walking failure).

Branch-neutral metrics (simulation truth, from the touchdown records):
  travel_m          torso displacement along the start heading
  clean_A / clean_B alternating touchdowns with clearance / unloaded time / forward swing travel >= 3 mm / 40 ms / 8 mm (A) or
                    6 mm / 80 ms / 16 mm (B), weight accepted (>= 0.5 BW) and opposite planted foot slip <= 8 mm during the swing
  productive_m      summed forward swing travel of alternating, lifted (>= 3 mm, >= 40 ms), weight-accepting, non-slipping steps
  slide_rate        planted-foot slide (mm per s of walking); drag_share = scraping-toe share of foot-ticks
  rev_per_swing, loop_frac (swings with a fore-aft reversal or lateral excursion > 6 mm), lat_dev_med_mm  (swing path, hip-relative)
  first_two         first two touchdowns alternate, each lifted (>= 3 mm, >= 40 ms), forward (>= 4 mm), weight-accepting, no lunge,
                    within 4 s
  head_max_deg, yaw_rate_max_dps, lat_max_m; stopped (walking failure: fall / tilt / rotation / heading stop); ret_success (separate)
  walk_score9 = 0.35 step_q + 0.30 prog_q + 0.15 grip_q + 0.15 straight_q + 0.05 first_two - 1.0 stopped   (the config shares)
      step_q = min(1, productive_m / (2 x 219 mm)); prog_q = clip(travel / 219 mm, 0, 1); grip_q = clip(1 - max(0, slide_rate - 5) / 40 - drag_share, 0, 1)
      straight_q = clip(1 - 0.5 head_max / 20 - 0.5 max(0, lat_max - (10 mm + 0.05 travel)) / 30 mm, 0, 1)
"""
import math
import multiprocessing as mp
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common9 as C9  # noqa: E402

GRIPS = ('low', 'medium', 'normal')
KEYS = ['walk_score9', 'stopped', 'completed', 'travel_m', 'travel_ratio', 'clean_A', 'clean_B', 'productive_m', 'step_q', 'slide_mm', 'slide_rate',
        'drag_share', 'rev_per_swing', 'loop_frac', 'lat_dev_med_mm', 'first_two', 'head_max_deg', 'head_end_deg', 'yaw_rate_max_dps', 'lat_max_m',
        'swings', 'clear_med_mm', 'air_med_ms', 'fwd_med_mm', 'pitch_fwd_15', 'ret_success', 'r_total', 'standable']
_W = {}


def seeds(block, n, offset=0):
    b = C9.SEEDS[block] + offset
    return list(range(b, b + n))


def grip_mu(grip, seed, cfg=None):
    bands = (cfg or C9.load_config())['friction']['bands']
    lo, hi = bands[grip]
    return float(np.random.default_rng([int(seed), 99, GRIPS.index(grip)]).uniform(lo, hi))


def _env():
    if 'env' not in _W:
        import torch as th
        th.set_num_threads(1)
        from env_v9 import V9Env
        env = V9Env(C9.v9_cfg_d('A'))
        C9.push_state(env)
        _W['env'] = env
    return _W['env']


def _policy(name):
    _W.setdefault('pol', {})
    if name not in _W['pol']:
        from stable_baselines3 import PPO
        path = str(C9.V8C) + '.zip' if name == 'V8C' else name[3:]
        _W['pol'][name] = PPO.load(path, device='cpu')
    return _W['pol'][name]


def run(task):
    import mujoco
    env = _env()
    env.set_eval(task['placement'], task['kg'], 'pi', task['mu'], trace=bool(task.get('trace') or task.get('capture')))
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
            a = pol.predict(obs[None], deterministic=True)[0][0]
            obs, _, term, trunc, info = env.step(a)
            if term or trunc:
                break
    finally:
        if orig is not None:
            mujoco.mj_step = orig
    v = dict(info['v9'])
    row = {k: task[k] for k in ('policy', 'placement', 'kg', 'seed', 'mu', 'grip')}
    row.update(metrics(v))
    if task.get('keep_tds'):
        row['tds'] = v['tds']
    if task.get('trace') or task.get('capture'):
        row['trace'] = env.trace
        row['trace9'] = env.trace9
        row['ret_trace'] = getattr(env, 'ret_trace', None)
    if task.get('capture'):
        row['capture'] = {'t': [c[0] - t_start for c in cap], 'qpos': [c[1].tolist() for c in cap]}
    return row


def clean(td, clear, air, fwd):
    return bool(td['alt'] and td['peak'] >= clear and td['air'] >= air - 1e-9 and td['fwd'] >= fwd and td['max_load'] >= 0.5 and td['opp_slide'] <= 0.008)


def metrics(v):
    out = {k: v[k] for k in v if k != 'tds' and not isinstance(v[k], (list, dict))}
    tds = v['tds']
    plan = v['planned_m']
    walk_s = max(v['n_ticks9'], 1) * 0.02
    out['clean_A'] = sum(clean(t, 0.003, 0.040, 0.008) for t in tds)
    out['clean_B'] = sum(clean(t, 0.006, 0.080, 0.016) for t in tds)
    prod = [max(0.0, t['fwd']) for t in tds if t['alt'] and t['peak'] >= 0.003 and t['air'] >= 0.04 - 1e-9 and t['max_load'] >= 0.5 and t['opp_slide'] <= 0.008]
    out['productive_m'] = float(sum(prod))
    out['swings'] = len(tds)
    out['clear_med_mm'] = 1000 * float(np.median([t['peak'] for t in tds])) if tds else 0.0
    out['air_med_ms'] = 1000 * float(np.median([t['air'] for t in tds])) if tds else 0.0
    out['fwd_med_mm'] = 1000 * float(np.median([t['fwd'] for t in tds])) if tds else 0.0
    out['rev_per_swing'] = float(np.mean([t['rev'] for t in tds])) if tds else 0.0
    out['loop_frac'] = float(np.mean([(t['rev'] > 0) or (t['lat_dev'] > 0.006) for t in tds])) if tds else 0.0
    out['lat_dev_med_mm'] = 1000 * float(np.median([t['lat_dev'] for t in tds])) if tds else 0.0
    f2 = False
    if len(tds) >= 2:
        a, b = tds[0], tds[1]
        ok = lambda t: t['peak'] >= 0.003 and t['air'] >= 0.04 - 1e-9 and t['fwd'] >= 0.004 and t['max_load'] >= 0.5 and t['lead'] <= 0.020 and t['t_td'] <= 4.0 + 1e-9
        f2 = bool(a['foot'] != b['foot'] and ok(a) and ok(b))
    out['first_two'] = float(f2)
    out['travel_m'] = float(v['travel_m'])
    out['travel_ratio'] = out['travel_m'] / plan
    out['slide_mm'] = float(v['slide9_mm'])
    out['slide_rate'] = out['slide_mm'] / walk_s
    out['drag_share'] = v['drag9_ticks'] / max(2 * v['n_ticks9'], 1)
    out['head_end_deg'] = float(v['head_deg'])
    out['lat_max_m'] = float(v['lat9_max_m'])
    out['step_q'] = min(1.0, out['productive_m'] / (2 * plan))
    prog_q = float(np.clip(out['travel_m'] / plan, 0.0, 1.0))
    grip_q = float(np.clip(1.0 - max(0.0, out['slide_rate'] - 5.0) / 40.0 - out['drag_share'], 0.0, 1.0))
    str_q = float(np.clip(1.0 - 0.5 * min(1.0, v['head_max_deg'] / 20.0) - 0.5 * min(1.0, max(0.0, out['lat_max_m'] - (0.010 + 0.05 * max(0.0, out['travel_m']))) / 0.030), 0.0, 1.0))
    out.update({'prog_q': prog_q, 'grip_q': grip_q, 'straight_q': str_q})
    out['walk_score9'] = 0.35 * out['step_q'] + 0.30 * prog_q + 0.15 * grip_q + 0.15 * str_q + 0.05 * out['first_two'] - 1.0 * v['stopped']
    return out


def tasks_for(policies, grip, seed_list, placements=None, **extra):
    return [{'policy': p, 'placement': pl, 'kg': kg, 'seed': s, 'grip': grip, 'mu': grip_mu(grip, s), **extra}
            for s in seed_list for pl, kg in (placements or C9.EVAL_PLACEMENTS) for p in policies]


def evaluate(policies, grip, seed_list, pool, placements=None, **extra):
    return pool.map(run, tasks_for(policies, grip, seed_list, placements, **extra), chunksize=2)


def summarize(rows, policy):
    R = [r for r in rows if r['policy'] == policy]
    out = {'n': len(R)}
    for k in KEYS:
        vals = np.array([r.get(k, float('nan')) for r in R], float)
        vals = vals[np.isfinite(vals)]
        out[k] = float(vals.mean()) if len(vals) else float('nan')
    out['stop_reasons'] = {s: sum(1 for r in R if r['stop'] == s) for s in sorted({r['stop'] for r in R if r['stop']})}
    out['ret_reasons'] = {s: sum(1 for r in R if r.get('ret_reason') == s) for s in sorted({r.get('ret_reason') for r in R if r.get('ret_reason')})}
    return out


def paired(rows, a, b, key):
    A = {(r['placement'], r['seed'], r['grip']): r[key] for r in rows if r['policy'] == a}
    Bm = {(r['placement'], r['seed'], r['grip']): r[key] for r in rows if r['policy'] == b}
    d = np.array([A[k] - Bm[k] for k in A if k in Bm and np.isfinite(A[k]) and np.isfinite(Bm[k])], float)
    if len(d) == 0:
        return {'mean': float('nan'), 'ci': [float('nan'), float('nan')], 'n': 0}
    se = float(d.std(ddof=1) / math.sqrt(len(d))) if len(d) > 1 else float('nan')
    return {'mean': float(d.mean()), 'ci': [float(d.mean() - 1.96 * se), float(d.mean() + 1.96 * se)], 'n': int(len(d))}


def pool(n=9):
    return mp.get_context('spawn').Pool(n)
