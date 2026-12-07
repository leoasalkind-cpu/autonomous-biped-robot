"""V16 evaluation (SIMULATION ONLY): identical episodes for every policy (seed, cover mass placement at 1.76 kg, grip -> mu, settled start, Pi profile
15 s to 0.025 m/s; ROBUST set = one matched pitch kick at a fixed gait phase). Every attempted episode counts, early stops included.
Walking metrics are the V14 ones (eval14); the V16 ankle-lift metrics come from the V16 tracker (env_v16): per foot, over COMPLETED swings, the mean of the
swing-mean ankle lifts (primary), the mean of the per-swing peaks, the toe clearance peak, the share meeting the target, swing duration; paired successive
left/right completed swings give the left-right difference."""
import math
import multiprocessing as mp
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common16 as C16  # noqa: E402
import eval14 as E14  # noqa: E402

GRIPS = ('low', 'normal')
LIFT_MARKS_MM = (10, 15, 20, 25, 30, 35, 40, 45, 50)
_W = {}


def seeds(cfg, block, n, offset=0):
    b = cfg['eval']['seeds'][block] + offset
    return list(range(b, b + n))


def grip_mu(cfg, grip, seed):
    lo, hi = cfg['eval']['grips'][grip]
    return float(np.random.default_rng([int(seed), 161, GRIPS.index(grip)]).uniform(lo, hi))


def _env(who, cfg_path, cal_path):
    key = ('env', who, cfg_path, cal_path)
    if key not in _W:
        import torch as th
        th.set_num_threads(1)
        from env_v16 import V16Env
        cfg = C16.load_config(cfg_path)
        cal = C16.calib(cal_path)
        env = V16Env(C16.cfg_d_for(cfg, who, cal, training=False, scorer_lane=None))
        C16.push_state(env)
        _W[key] = (env, cfg)
    return _W[key]


def _policy(z):
    _W.setdefault('pol', {})
    if z not in _W['pol']:
        from stable_baselines3 import PPO
        _W['pol'][z] = PPO.load(z, device='cpu')
    return _W['pol'][z]


def run(task):
    """task: name, zip, who (lane or parent key: whose parent config), target_m (for 'meets target'), placement, seed, grip, mu, push (None / list),
    set, cond, cfg (path), cal (path), optional capture / script (feasibility)."""
    import mujoco
    E14.E12.VE._W['cfg_path'] = str(C16.C14.C13.C12.RUNS / C16.C14.C13.load_config()['v12_run'] / 'config_used.json')
    env, cfg = _env(task['who'], task.get('cfg'), task.get('cal'))
    env.set_eval(task['placement'], C16.eval_kg(cfg), 'pi', task['mu'], trace=bool(task.get('capture')))
    env.set_cmd(0.025)
    env.set_push(task.get('push'))
    env.set_capture16(bool(task.get('capture') or task.get('keep_samples')))
    pol = _policy(task['zip'])
    cap, orig = [], None
    e0 = env.env
    if task.get('capture'):
        orig = mujoco.mj_step

        def step_cap(m, d, *a):
            orig(m, d, *a)
            if m is e0.model and int(round(d.time / m.opt.timestep)) % 4 == 0:
                cap.append((float(d.time), d.qpos.copy()))
        mujoco.mj_step = step_cap
    script = task.get('script')
    sat = [0, 0]
    try:
        obs, _ = env.reset(seed=int(task['seed']))
        e = env.env
        t_start = float(e.data.time)
        if task.get('capture'):
            cap.append((t_start, e.data.qpos.copy()))
        att, xs, track = [], [], []
        while True:
            a = pol.predict(obs[None], deterministic=True)[0][0]
            if script:
                a = scripted(env, a, script, sat)
            obs, _, term, trunc, info = env.step(a)
            g = e.gravity_robot()
            att.append((float(e.episode.t), math.degrees(math.atan2(g[0], -g[2])) - env._m['p0'], math.degrees(math.atan2(-g[1], -g[2])) - env._m['r0']))
            if env._m.get('ret') is None:
                xs.append((float(e.episode.t), env.r9.x))
                track.append((round(float(e.episode.t), 2), round(float(env.r9.x), 4), round(float(env.r9.y), 4), round(math.degrees(float(e.heading_error())), 2)))
            if term or trunc:
                break
    finally:
        if orig is not None:
            mujoco.mj_step = orig
    v = dict(info['v9'])
    row = {k: task.get(k) for k in ('name', 'who', 'placement', 'seed', 'mu', 'grip', 'set', 'cond', 'target_m')}
    row['seconds'] = 15.0
    cfg12 = E14.E12.VE._W['cfg_path']
    row.update(E14.E12.metrics(v, att, 15.0, cfg12))
    row.update(E14.E13.metrics13(v, xs, dict(task, parent='CL', cmd=0.025, seconds=15.0), env))
    row.update(E14.metrics14(v, xs, dict(task, seconds=15.0), cfg))
    row.update(metrics16(v['v16'], task.get('target_m')))
    row['pitch_trace'] = v.get('pitch_trace', [])
    row['track'] = track[::5]
    if script:
        row['sat_share'] = sat[0] / max(sat[1], 1)
    if task.get('capture') or task.get('keep_samples'):
        row['swings16'] = v['v16']['swings']
        row['trace16'] = v['v16']['trace']
    if task.get('capture'):
        row['tds'], row['swings'] = v['tds'], v['swings']
        row['trace9'] = env.trace9
        row['capture'] = {'t': [c[0] - t_start for c in cap], 'qpos': [c[1].tolist() for c in cap]}
    return row


def scripted(env, a, sc, sat):
    """feasibility probe: the walker's own action + a scripted swing-leg lift synergy (hip / knee raise the foot by L x the reference lift profile, ankle keeps
    the sole parallel), timed by the gait clock (optionally lead_s ahead to cover the servo delay), converted to action units and clipped to the policy's
    existing limits [-1, 1]. No sim-only lift; every protective stop on."""
    import blue_bot_rl.v2.reference as REF
    e = env.env
    ref = e.reference
    a = np.asarray(a, float).copy()
    ph = e.phase() + sc.get('lead_s', 0.0) / ref.p.period
    q = ref.targets(ph, speed=float(e.command.forward), t=float(e.episode.t), amplitude=e.ref_amp)
    amp = min(float(e.episode.t) / ref.p.ramp_s, 1.0) if ref.p.ramp_s > 0 else 1.0
    for f in (0, 1):
        u = ref.swing_u(ph % 1.0, f)
        if u is None:
            continue
        ir, ip, ik, ia = REF.LEGS[f]
        fwd, down = REF.leg_fk(q[ip], q[ik])
        hip, knee = REF.leg_ik(fwd, down - amp * sc['L'] * REF._lift_profile(u, sc.get('peak', ref.p.lift_peak)))
        dq = np.array([hip - q[ip], knee - q[ik], -((hip - q[ip]) + (knee - q[ik]))])
        for j, idx in enumerate((ip, ik, ia)):
            a[idx] += dq[j] / 0.25 / env.k8
    raw = np.clip(a, -1, 1)
    sat[0] += int(np.sum(np.abs(np.asarray(env._a_base) + env.k8 * raw) >= 1.0))
    sat[1] += 8
    return raw


def metrics16(s, H):
    out = {}
    sw = s['swings']
    C = [x for x in sw if x['completed']]
    out['n_swings'] = len(sw)
    out['n_completed'] = len(C)
    out['completed_share'] = len(C) / len(sw) if sw else float('nan')
    out['flickers'] = s['flickers']
    out['incomplete'] = int(sum(1 for x in sw if not x['completed']))
    out['incomplete_no_landing'] = int(sum(1 for x in sw if not x['landed']))
    out['scrape_swings'] = int(sum(1 for x in sw if x['scrape_ticks'] > 0))
    out['impact_bw_mean'] = float(np.mean([x['impact_bw'] for x in C])) if C else float('nan')
    for f, nm in enumerate('LR'):
        D = [x for x in C if x['foot'] == f]
        out[f'n_done16_{nm}'] = len(D)
        out[f'sum_mean_{nm}'] = float(sum(x['mean'] for x in D))
        out[f'sum_peak_{nm}'] = float(sum(x['peak'] for x in D))
        out[f'sum_toe_{nm}'] = float(sum(x['toe_peak'] for x in D))
        out[f'sum_dur_{nm}'] = float(sum(x['dur'] for x in D))
        out[f'n_meet_{nm}'] = int(sum(1 for x in D if H and x['mean'] >= H - 1e-12))
        out[f'lift_mean_{nm}'] = float(np.mean([x['mean'] for x in D])) if D else float('nan')
        out[f'lift_peak_{nm}'] = float(np.mean([x['peak'] for x in D])) if D else float('nan')
        out[f'toe_peak_{nm}'] = float(np.mean([x['toe_peak'] for x in D])) if D else float('nan')
        out[f'scrape_{nm}'] = int(sum(1 for x in sw if x['foot'] == f and x['scrape_ticks'] > 0))
        for mk in LIFT_MARKS_MM:
            out[f'n_lift{mk}_{nm}'] = int(sum(1 for x in D if x['mean'] >= mk / 1000.0 - 1e-12))
    P = s['pairs']
    out['n_pairs'] = len(P)
    out['sum_pair_diff'] = float(sum(p['L'] - p['R'] for p in P))
    out['sum_pair_absdiff'] = float(sum(abs(p['L'] - p['R']) for p in P))
    out['sum_pair_lower'] = float(sum(p['lower'] for p in P))
    out['kicks_fwd'] = s['kicks_fwd']
    out['recovered'] = s['recovered']
    return out


def tasks(policies, grips, seed_list, cfg, placements=None, pushes=None, set_name='nominal', cfg_path=None, cal=None, **extra):
    """policies: {name: {'zip', 'who', 'target_m'}}; pushes: None or {cond_name: spec}"""
    conds = pushes or {'none': None}
    return [{'name': n, 'zip': p['zip'], 'who': p['who'], 'target_m': p.get('target_m'), 'placement': pl, 'seed': s, 'grip': g, 'mu': grip_mu(cfg, g, s), 'push': spec,
             'set': set_name, 'cond': cn, 'cfg': cfg_path, 'cal': cal, **extra}
            for cn, spec in conds.items() for g in grips for s in seed_list for pl, _kg in (placements or C16.placements(cfg)) for n, p in policies.items()]


def robust_conditions(cfg, cal, which='full'):
    return E14.robust_conditions(cfg, cal, which)


def evaluate(task_list, pool):
    return pool.map(run, task_list, chunksize=1)


def pool(n=3):
    return mp.get_context('spawn').Pool(n)


# ------------------------------------------------------------------ summaries
def lift_summary(R, H=None):
    """pooled per-foot ankle-lift metrics over completed swings of the episodes R."""
    out = {}
    for nm in 'LR':
        n = int(sum(r[f'n_done16_{nm}'] for r in R))
        out[f'n_{nm}'] = n
        out[f'lift_mean_{nm}'] = sum(r[f'sum_mean_{nm}'] for r in R) / n if n else float('nan')
        out[f'lift_peak_{nm}'] = sum(r[f'sum_peak_{nm}'] for r in R) / n if n else float('nan')
        out[f'toe_peak_{nm}'] = sum(r[f'sum_toe_{nm}'] for r in R) / n if n else float('nan')
        out[f'dur_{nm}'] = sum(r[f'sum_dur_{nm}'] for r in R) / n if n else float('nan')
        out[f'meet_{nm}'] = sum(r[f'n_meet_{nm}'] for r in R) / n if n else float('nan')
        out[f'scrape_{nm}'] = int(sum(r[f'scrape_{nm}'] for r in R))
        for mk in LIFT_MARKS_MM:
            out.setdefault('meet_at', {}).setdefault(str(mk), {})[nm] = sum(r.get(f'n_lift{mk}_{nm}', 0) for r in R) / n if n else float('nan')
    out['lift_lower'] = min(out['lift_mean_L'], out['lift_mean_R']) if all(np.isfinite([out['lift_mean_L'], out['lift_mean_R']])) else float('nan')
    out['meet_lower'] = min(out['meet_L'], out['meet_R']) if all(np.isfinite([out['meet_L'], out['meet_R']])) else float('nan')
    npair = int(sum(r['n_pairs'] for r in R))
    out['n_pairs'] = npair
    out['pair_diff_LR'] = sum(r['sum_pair_diff'] for r in R) / npair if npair else float('nan')
    out['pair_absdiff'] = sum(r['sum_pair_absdiff'] for r in R) / npair if npair else float('nan')
    ns = int(sum(r['n_swings'] for r in R))
    out['n_swings'] = ns
    out['completed_share'] = sum(r['n_completed'] for r in R) / ns if ns else float('nan')
    out['incomplete'] = int(sum(r['incomplete'] for r in R))
    out['incomplete_no_landing'] = int(sum(r['incomplete_no_landing'] for r in R))
    out['scrape_swings'] = int(sum(r['scrape_swings'] for r in R))
    out['impact_bw_mean'] = float(np.nanmean([r['impact_bw_mean'] for r in R])) if R else float('nan')
    out['kicks_fwd'] = int(sum(r['kicks_fwd'] for r in R))
    out['recovered'] = int(sum(r['recovered'] for r in R))
    return out


def summarize(rows, name, set_name=None):
    R = [r for r in rows if r['name'] == name and (set_name is None or r['set'] == set_name)]
    out = E14.counts(R)
    for k in E14.SUMKEYS:
        a = np.array([r.get(k, np.nan) for r in R], float)
        a = a[np.isfinite(a)]
        out[k] = float(a.mean()) if len(a) else float('nan')
    out['lift'] = lift_summary(R)
    out['protective'] = {'k': int(sum(1 for r in R if r['stop'])), 'n': len(R)}
    out['stop_list'] = [{'seed': r['seed'], 'placement': r['placement'], 'grip': r['grip'], 'cond': r['cond'], 'stop': r['stop'], 't': r['stop_t']} for r in R if r['stop']]
    return out


def paired_rate(rows, a, b, key, set_name=None, n_boot=4000):
    return E14.paired_rate(rows, a, b, key, set_name, n_boot)
