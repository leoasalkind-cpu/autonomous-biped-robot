"""V10 matched evaluation and the COMMON SCORECARD (EVALUATION ONLY, simulation; independent of every arm's training reward).

Every policy runs the SAME episodes (placement, seed, grip -> mu, start state, sensor noise). Policies: V9D (frozen V9-D 2000k, the warm
start), V8C (frozen V8-C 8500k), V10:<zip>. Profile: the Pi launcher, 10 s from rest, 0 -> 0.025 m/s at 0.010 m/s^2 (219 mm commanded),
no push, then the Pi return to crouch. Grips (effective mu drawn per seed, identical for every policy): vlow 0.20-0.40, low 0.40-0.50,
normal 0.725-1.20, high 1.20-1.80. Simulation grips only; 'parquet' / 'mat' are physical labels and never used here.
EVERY attempted episode counts; walking and the return to crouch are scored separately.

Per episode (simulation truth): travel_m (torso along the commanded start line), cmd_m (integrated command reached), exposure_s (walking
time before the end or a stop), completed / stopped / stop, xt_peak_m / xt_final_m (cross-track from the commanded line), head_max_deg /
head_end_deg, slip_rate (loaded-sole slip mm/s), drag_share, per foot L / R (physical): n_td, gap_med_mm (landing sole center minus other
sole center along the start line, at first sustained load-bearing touchdown), hip_med_mm (landing sole center minus its own hip-pitch
joint along the body's forward direction), width_med_mm, through_rate (share of alternating, load-bearing (>= 0.5 BW) touchdowns with
gap > 0 AND hip_rel > 0), swing_med_mm (V9 swing travel); bilateral = min(through_rate L, R); first_two (first two touchdowns alternate,
each lifted >= 3 mm / >= 40 ms, load-bearing, gap > 0, hip_rel > 0, no lunge, within 4 s); loop_frac, rev_per_swing; ret_success.
  score10 = 0.30 prog_q + 0.25 bilateral + 0.20 straight_q + 0.15 grip_q + 0.10 first_two - 1.0 stopped
     prog_q = clip(travel / 219 mm, 0, 1); straight_q = clip(1 - 0.4 min(1, xt_peak / 100 mm) - 0.4 min(1, |xt_final| / 100 mm)
     - 0.2 min(1, head_max / 20 deg), 0, 1); grip_q = clip(1 - max(0, slip_rate - 5) / 40 - drag_share, 0, 1)
"""
import math
import multiprocessing as mp
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common10 as C10  # noqa: E402

GRIPS = ('vlow', 'low', 'normal', 'high')
FOOT = C10.FOOT_NAMES
KEYS = (['score10', 'stopped', 'completed', 'exposure_s', 'travel_m', 'cmd_m', 'travel_ratio', 'xt_peak_m', 'xt_final_abs_m', 'xt_avg_peak_m', 'head_max_deg',
         'head_end_deg', 'yaw_rate_max_dps', 'slip_rate', 'drag_share', 'bilateral', 'first_two', 'loop_frac', 'rev_per_swing', 'ret_success', 'standable']
        + [f'{k}_{f}' for f in FOOT for k in ('n_td', 'gap_med_mm', 'hip_med_mm', 'width_med_mm', 'through_rate', 'swing_med_mm')])
_W = {}


def seeds(block, n, offset=0):
    b = C10.SEEDS[block] + offset
    return list(range(b, b + n))


def grip_mu(grip, seed, cfg=None):
    lo, hi = (cfg or C10.load_config())['friction']['eval_grips'][grip]
    return float(np.random.default_rng([int(seed), 101, GRIPS.index(grip)]).uniform(lo, hi))


def _env():
    if 'env' not in _W:
        import torch as th
        th.set_num_threads(1)
        from env_v10 import V10Env
        env = V10Env(C10.v10_cfg_d('B'))
        C10.push_state(env)
        _W['env'] = env
    return _W['env']


def _policy(name):
    _W.setdefault('pol', {})
    if name not in _W['pol']:
        from stable_baselines3 import PPO
        path = {'V9D': str(C10.V9D) + '.zip', 'V8C': str(C10.V8C) + '.zip'}.get(name) or name[4:]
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
        mu_eff = env.effective_mu()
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
    row['mu_eff'] = mu_eff
    row.update(metrics(v))
    if task.get('keep_tds') or task.get('trace'):
        row['tds'] = v['tds']
    if task.get('trace') or task.get('capture'):
        row['trace9'] = env.trace9
        row['ret_trace'] = getattr(env, 'ret_trace', None)
    if task.get('capture'):
        row['capture'] = {'t': [c[0] - t_start for c in cap], 'qpos': [c[1].tolist() for c in cap]}
    return row


def metrics(v):
    out = {k: v[k] for k in v if k != 'tds' and not isinstance(v[k], (list, dict))}
    tds = v['tds']
    plan = v['planned_m']
    expo = max(v['n_ticks9'], 1) * 0.02
    out['exposure_s'] = expo
    out['travel_m'] = float(v['travel_m'])
    out['cmd_m'] = float(v.get('cmd_dist_m', plan))
    out['travel_ratio'] = out['travel_m'] / plan
    out['xt_peak_m'] = float(v['xt_peak_m'])
    out['xt_final_abs_m'] = abs(float(v['xt_final_m']))
    out['head_max_deg'] = float(v['head_max10_deg'])
    out['head_end_deg'] = abs(float(v['head_deg']))
    out['slip_rate'] = float(v['slide9_mm']) / expo
    out['drag_share'] = v['drag9_ticks'] / max(2 * v['n_ticks9'], 1)
    thr = []
    for f in range(2):
        T = [t for t in tds if int(t['foot']) == f]
        LB = [t for t in T if t['alt'] and t['max_load'] >= 0.5]
        nm = FOOT[f]
        out[f'n_td_{nm}'] = len(LB)
        out[f'gap_med_mm_{nm}'] = 1000 * float(np.median([t['gap'] for t in LB])) if LB else float('nan')
        out[f'hip_med_mm_{nm}'] = 1000 * float(np.median([t['hip_rel'] for t in LB])) if LB else float('nan')
        out[f'width_med_mm_{nm}'] = 1000 * float(np.median([t['width'] for t in LB])) if LB else float('nan')
        out[f'swing_med_mm_{nm}'] = 1000 * float(np.median([t['fwd'] for t in LB])) if LB else float('nan')
        out[f'through_rate_{nm}'] = float(np.mean([t['gap'] > 0 and t['hip_rel'] > 0 for t in LB])) if LB else 0.0
        thr.append(out[f'through_rate_{nm}'])
    out['bilateral'] = float(min(thr))
    f2 = False
    if len(tds) >= 2:
        a, b = tds[0], tds[1]
        ok = lambda t: (t['peak'] >= 0.003 and t['air'] >= 0.04 - 1e-9 and t['max_load'] >= 0.5 and t['gap'] > 0 and t['hip_rel'] > 0
                        and t['lead'] <= 0.020 and t['t_td'] <= 4.0 + 1e-9)
        f2 = bool(int(a['foot']) != int(b['foot']) and ok(a) and ok(b))
    out['first_two'] = float(f2)
    out['loop_frac'] = float(np.mean([(t['rev'] > 0) or (t['lat_dev'] > 0.006) for t in tds])) if tds else 0.0
    out['rev_per_swing'] = float(np.mean([t['rev'] for t in tds])) if tds else 0.0
    prog_q = float(np.clip(out['travel_m'] / plan, 0.0, 1.0))
    str_q = float(np.clip(1 - 0.4 * min(1.0, out['xt_peak_m'] / 0.1) - 0.4 * min(1.0, out['xt_final_abs_m'] / 0.1) - 0.2 * min(1.0, out['head_max_deg'] / 20.0), 0, 1))
    grip_q = float(np.clip(1.0 - max(0.0, out['slip_rate'] - 5.0) / 40.0 - out['drag_share'], 0.0, 1.0))
    out.update({'prog_q': prog_q, 'straight_q': str_q, 'grip_q': grip_q})
    out['score10'] = 0.30 * prog_q + 0.25 * out['bilateral'] + 0.20 * str_q + 0.15 * grip_q + 0.10 * out['first_two'] - 1.0 * v['stopped']
    return out


def tasks_for(policies, grip, seed_list, placements=None, **extra):
    return [{'policy': p, 'placement': pl, 'kg': kg, 'seed': s, 'grip': grip, 'mu': grip_mu(grip, s), **extra}
            for s in seed_list for pl, kg in (placements or C10.EVAL_PLACEMENTS) for p in policies]


def evaluate(policies, grip, seed_list, pool, placements=None, **extra):
    return pool.map(run, tasks_for(policies, grip, seed_list, placements, **extra), chunksize=2)


def summarize(rows, policy):
    R = [r for r in rows if r['policy'] == policy]
    out = {'n': len(R), 'n_completed': int(sum(r['completed'] for r in R)), 'exposure_s_total': float(sum(r['exposure_s'] for r in R))}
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
