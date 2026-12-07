"""V11 matched evaluation + common scorecard score11 (EVALUATION ONLY; simulation; independent of every branch's training reward).

Every policy runs the SAME episodes (placement, seed, grip -> mu, start state, sensor noise) in V11Env built from the run's frozen
parent config (all supported parents share the controller stack). Profile = the Pi launcher (0 -> 0.025 m/s at 0.010 m/s^2), 10 s or
20 s, then the Pi return to crouch. Grips: low 0.40-0.50, normal 0.725-1.20 (simulation only; parquet / mat friction unmeasured).
Every attempted episode counts.

Per episode (simulation truth):
  primary   travel_m = torso advance along the STARTING line before the end / fall / protective stop; stopped, stop (trigger), stop_t
  straight  xt_peak_m, xt_final_abs_m (cross-track from the starting line), head_max_deg, head_end_deg (yaw error), yaw_rate_max_dps
  clearance per foot L / R (physical): over EXPECTED swings (gait clock; missed lift-offs count): clear_med_mm, hit25 / hit50 (share of
            established swings, t >= 1 s, whose lowest sole point peaked >= 25 / 50 mm), toe_share (window ticks with the lowest sole
            point < 1 mm), kick_drag (share of swings that touched again after a > 4 mm peak inside the window)
  grip      slip_rate (loaded-foot slide mm/s), drag_share (swing-toe scraping)
  width     width_med_mm, width_ratio (touchdown width / standing W0), width_cost (band cost), frontal_deg, hip_roll_deg per foot
  steps     n_td, through_rate per foot (alternating load-bearing touchdowns ahead of the other foot and of the own hip); bilateral = min;
            alternation (share of touchdowns that alternate)
  balance   pitch_fwd_max / pitch_back_max / roll_max (deg), pitch rate before / after touchdown (mean, deg/s), arrest = share of touchdowns
            with forward pitch rate before that is lower after
  phases    startup (t < 2.5 s): travel_2p5, xt_2p5, stop_startup, hit25_startup; established (>= 2.5 s): travel_est, hit25_est;
            finishing: ret_success, ret_reason
  score11 = 0.25 prog_q + 0.20 clear_q + 0.15 straight_q + 0.10 width_q + 0.15 bilateral + 0.15 grip_q - 1.0 stopped   (config11 score11)
"""
import math
import multiprocessing as mp
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common11 as C11  # noqa: E402

GRIPS = ('low', 'normal')
FOOT = C11.FOOT
_W = {}
KEYS = (['score11', 'stopped', 'completed', 'exposure_s', 'travel_m', 'prog_q', 'xt_peak_m', 'xt_final_abs_m', 'head_max_deg', 'head_end_deg', 'yaw_rate_max_dps',
         'slip_rate', 'drag_share', 'bilateral', 'alternation', 'clear_q', 'straight_q', 'width_q', 'grip_q', 'pitch_fwd_max', 'pitch_back_max', 'roll_max',
         'pr_before', 'pr_after', 'arrest', 'travel_2p5', 'xt_2p5', 'stop_startup', 'travel_est', 'ret_success', 'W0_mm', 'r_walk', 'r11_pen_clear',
         'r11_pen_straight', 'r11_pen_width', 'r11_pen_lean', 'r11_pen_stance', 'align_q', 'width_q', 'lean_q', 'clean_step_share', 'stance_lift_share',
         'phase_startup_score', 'phase_steady_score', 'phase_finish_score']
        + [f'{k}_{f}' for f in FOOT for k in ('clear_med_mm', 'clear_q25', 'hit25', 'hit50', 'hitH', 'toe_share', 'kick_drag', 'width_med_mm', 'width_ratio', 'width_cost',
                                               'frontal_deg', 'lean_dev_deg', 'lean_absdev_deg', 'hip_roll_deg', 'n_td', 'through_rate', 'gap_med_mm', 'hip_med_mm',
                                               'hit25_startup', 'hit25_est', 'stance_lift', 'gate_fwd_share', 'no_landing_share')]
        + ['weak_hit25', 'weak_hit50', 'weak_toe_share', 'weak_clear_q25'])


def seeds(cfg, block, n, offset=0):
    b = cfg['eval']['seeds'][block] + offset
    return list(range(b, b + n))


def grip_mu(cfg, grip, seed):
    lo, hi = cfg['eval']['grips'][grip]
    return float(np.random.default_rng([int(seed), 111, GRIPS.index(grip)]).uniform(lo, hi))


def _env(parent_stem, H, seconds):
    key = ('env', str(parent_stem), float(H), float(seconds))
    if key not in _W:
        import torch as th
        th.set_num_threads(1)
        from env_v11 import V11Env
        cfg = C11.load_config(_W.get('cfg_path'))
        env = V11Env(C11.cfg_d_for(parent_stem, 'C1', cfg, clear_target=H, seconds=seconds))
        C11.push_state(env)
        _W[key] = env
    return _W[key]


def _policy(z):
    _W.setdefault('pol', {})
    if z not in _W['pol']:
        from stable_baselines3 import PPO
        _W['pol'][z] = PPO.load(z, device='cpu')
    return _W['pol'][z]


def run(task):
    import mujoco
    if task.get('cfg_path'):
        _W['cfg_path'] = task['cfg_path']
    env = _env(task['parent_stem'], task['H'], task['seconds'])
    env.set_eval(task['placement'], C11.EVAL_KG, 'pi', task['mu'], trace=bool(task.get('trace') or task.get('capture')))
    pol = _policy(task['zip'])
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
        obs, _ = env.reset(seed=int(task['seed']))
        e = env.env
        t_start = float(e.data.time)
        if task.get('capture'):
            cap.append((t_start, e.data.qpos.copy()))
        env.ret_trace = None
        att = []
        while True:
            obs, _, term, trunc, info = env.step(pol.predict(obs[None], deterministic=True)[0][0])
            g = e.gravity_robot()
            att.append((float(e.episode.t), math.degrees(math.atan2(g[0], -g[2])) - env._m['p0'], math.degrees(math.atan2(-g[1], -g[2])) - env._m['r0']))
            if term or trunc:
                break
    finally:
        if orig is not None:
            mujoco.mj_step = orig
    v = dict(info['v9'])
    row = {k: task[k] for k in ('name', 'placement', 'seed', 'mu', 'grip', 'seconds')}
    row['H'] = task['H']
    row.update(metrics(v, att, task['H'], task['seconds']))
    if task.get('keep') or task.get('trace'):
        row['tds'] = v['tds']
        row['swings'] = v['swings']
    if task.get('trace') or task.get('capture'):
        row['trace9'] = env.trace9
    if task.get('capture'):
        row['capture'] = {'t': [c[0] - t_start for c in cap], 'qpos': [c[1].tolist() for c in cap]}
    return row


def _med(x):
    return float(np.median(x)) if len(x) else float('nan')


def metrics(v, att, H, seconds):
    plan = C11._planned(0.025, 0.010, seconds)
    tds, sw = v['tds'], v['swings']
    expo = max(v['n_ticks9'], 1) * 0.02
    out = {'stopped': float(v['stopped']), 'completed': float(not v['stopped']), 'stop': v['stop'] or '', 'stop_t': float(v['stop_t']) if v['stopped'] else float('nan'),
           'walking_ticks': int(v['n_ticks9']), 'exposure_s': expo, 'travel_m': float(v['travel_m']), 'xt_peak_m': float(v['xt_peak_m']),
           'xt_final_abs_m': abs(float(v['xt_final_m'])), 'head_max_deg': float(v['head_max10_deg']), 'head_end_deg': abs(float(v['head_deg'])),
           'yaw_rate_max_dps': float(v.get('yaw_rate_max_dps', float('nan'))), 'slip_rate': float(v['slide9_mm']) / expo,
           'drag_share': v['drag9_ticks'] / max(2 * v['n_ticks9'], 1), 'ret_success': float(v.get('ret_success', 0.0)), 'ret_reason': v.get('ret_reason', ''),
           'W0_mm': 1000 * float(v['W0_m']), 'r_walk': float(v.get('r10_progress', 0) + v.get('r10_grip', 0) + v.get('r10_straight', 0) + v.get('r10_steps', 0) + v.get('r10_startup', 0)),
           'r11_pen_clear': float(v.get('r11_pen_clear', 0.0)), 'r11_pen_straight': float(v.get('r11_pen_straight', 0.0)), 'r11_pen_width': float(v.get('r11_pen_width', 0.0)),
           'r11_pen_lean': float(v.get('r11_pen_lean', 0.0)), 'r11_pen_stance': float(v.get('r11_pen_stance', 0.0))}
    sc, sl = v.get('stance_checked', [0, 0]), v.get('stance_lift', [0, 0])
    weak = {}
    for f in range(2):
        nm = FOOT[f]
        S = [s for s in sw if int(s['foot']) == f]
        est = [s for s in S if s['t0'] >= 1.0]
        hs = [s['h'] for s in S]
        out[f'clear_med_mm_{nm}'] = 1000 * _med(hs)
        out[f'hit25_{nm}'] = float(np.mean([s['h'] >= 0.025 for s in est])) if est else 0.0
        out[f'hit50_{nm}'] = float(np.mean([s['h'] >= 0.050 for s in est])) if est else 0.0
        out[f'hitH_{nm}'] = float(np.mean([s['h'] >= H for s in est])) if est else 0.0
        out[f'toe_share_{nm}'] = sum(s['toe'] for s in S) / max(1, sum(s['n'] for s in S))
        out[f'kick_drag_{nm}'] = float(np.mean([s['toe_after_peak_t'] is not None for s in S])) if S else 0.0
        su = [s for s in S if s['t0'] < 2.5]
        es = [s for s in S if s['t0'] >= 2.5]
        out[f'hit25_startup_{nm}'] = float(np.mean([s['h'] >= 0.025 * max(s['ramp'], 1e-6) for s in su])) if su else 0.0
        out[f'hit25_est_{nm}'] = float(np.mean([s['h'] >= 0.025 for s in es])) if es else 0.0
        g = lambda s: 1.0 if s.get('g') is None else float(s['g'])                     # noqa: E731  (unresolved at the very end: not charged)
        weak[f] = float(np.mean([min(1.0, s['h'] / (H * max(s['ramp'], 1e-6))) * g(s) for s in S])) if S else 0.0
        out[f'clear_q25_{nm}'] = float(np.mean([min(1.0, s['h'] / (0.025 * max(s['ramp'], 1e-6))) * g(s) for s in S])) if S else 0.0
        out[f'gate_fwd_share_{nm}'] = float(np.mean([s.get('gate') == 'forward step' for s in S])) if S else 0.0
        out[f'no_landing_share_{nm}'] = float(np.mean([s.get('gate') in ('no landing', 'stopped') for s in S])) if S else 0.0
        out[f'stance_lift_{nm}'] = sl[f] / max(1, sc[f])
        LB = [t for t in tds if int(t['foot']) == f and t['alt'] and t['max_load'] >= 0.5]
        out[f'n_td_{nm}'] = len(LB)
        out[f'gap_med_mm_{nm}'] = 1000 * _med([t['gap'] for t in LB])
        out[f'hip_med_mm_{nm}'] = 1000 * _med([t['hip_rel'] for t in LB])
        out[f'width_med_mm_{nm}'] = 1000 * _med([t['width'] for t in LB])
        out[f'width_ratio_{nm}'] = _med([t.get('width_ratio', float('nan')) for t in LB])
        out[f'width_cost_{nm}'] = float(np.mean([t.get('width_cost', 0.0) for t in LB])) if LB else 1.0
        out[f'frontal_deg_{nm}'] = _med([t.get('frontal_deg', float('nan')) for t in LB])
        out[f'lean_dev_deg_{nm}'] = _med([t.get('lean_dev_deg', float('nan')) for t in LB])
        out[f'lean_absdev_deg_{nm}'] = _med([abs(t.get('lean_dev_deg', float('nan'))) for t in LB])
        out[f'hip_roll_deg_{nm}'] = _med([t.get('hip_roll_deg', float('nan')) for t in LB])
        out[f'through_rate_{nm}'] = float(np.mean([t['gap'] > 0 and t['hip_rel'] > 0 for t in LB])) if LB else 0.0
    out['bilateral'] = min(out['through_rate_L'], out['through_rate_R'])
    out['alternation'] = float(np.mean([bool(t['alt']) for t in tds])) if tds else 0.0
    out['weak_hit25'] = min(out['hit25_L'], out['hit25_R'])
    out['weak_hit50'] = min(out['hit50_L'], out['hit50_R'])
    out['weak_toe_share'] = max(out['toe_share_L'], out['toe_share_R'])
    out['weak_clear_q25'] = min(out['clear_q25_L'], out['clear_q25_R'])
    out['clear_q'] = min(weak.values())
    LBall = [t for t in tds if t['alt'] and t['max_load'] >= 0.5]
    out['width_q'] = 1.0 - (float(np.mean([t.get('width_cost', 0.0) for t in LBall])) if LBall else 1.0)
    out['lean_q'] = 1.0 - (float(np.mean([t.get('lean_cost', 0.0) for t in LBall])) if LBall else 1.0)
    out['align_q'] = 0.5 * (out['width_q'] + out['lean_q'])
    out['clean_step_share'] = float(np.mean([bool(t.get('clean_step')) for t in tds])) if tds else 0.0
    out['stance_lift_share'] = sum(sl) / max(1, sum(sc))
    a = np.array(att) if att else np.zeros((1, 3))
    out['pitch_fwd_max'], out['pitch_back_max'], out['roll_max'] = float(a[:, 1].max()), float(-a[:, 1].min()), float(np.abs(a[:, 2]).max())
    pb = [t['pr_before'] for t in tds if np.isfinite(t.get('pr_before', np.nan))]
    pa = [t['pr_after'] for t in tds if np.isfinite(t.get('pr_after', np.nan))]
    out['pr_before'], out['pr_after'] = (float(np.mean(pb)) if pb else float('nan')), (float(np.mean(pa)) if pa else float('nan'))
    fw = [t for t in tds if t.get('pr_before', 0) > 0 and np.isfinite(t.get('pr_after', np.nan))]
    out['arrest'] = float(np.mean([t['pr_after'] < t['pr_before'] for t in fw])) if fw else float('nan')
    tr = v.get('travel_2p5_m')
    out['travel_2p5'] = float(tr) if tr is not None else float('nan')
    out['xt_2p5'] = float(v.get('xt_2p5_m', float('nan')))
    out['stop_startup'] = float(bool(v['stopped']) and float(v['stop_t']) < 2.5)
    out['travel_est'] = out['travel_m'] - (out['travel_2p5'] if np.isfinite(out['travel_2p5']) else 0.0)
    prog_q = float(np.clip(out['travel_m'] / plan, 0.0, 1.0))
    str_q = float(np.clip(1 - 0.4 * min(1.0, out['xt_peak_m'] / 0.1) - 0.4 * min(1.0, out['xt_final_abs_m'] / 0.1) - 0.2 * min(1.0, out['head_max_deg'] / 20.0), 0, 1))
    grip_q = float(np.clip(1.0 - max(0.0, out['slip_rate'] - 5.0) / 40.0 - out['drag_share'] - out['stance_lift_share'], 0.0, 1.0))
    out.update({'prog_q': prog_q, 'straight_q': str_q, 'grip_q': grip_q})
    W = C11.load_config(_W.get('cfg_path'))['score11']['w']
    out['score11'] = (W['prog'] * prog_q + W['clear'] * out['clear_q'] + W['straight'] * str_q + W['width'] * out['align_q'] + W['bilateral'] * out['bilateral']
                      + W['grip'] * grip_q - 1.0 * out['stopped'])
    # phases: startup (0 - 2.5 s), steady walking (2.5 s - end of walk), finishing (the Pi return to crouch)
    est_steps = [t for t in tds if t['t_td'] >= 2.5]
    su_ok = 0.0 if out['stop_startup'] else 1.0
    out['phase_startup_score'] = su_ok * (0.5 * float(np.clip((out['travel_2p5'] if np.isfinite(out['travel_2p5']) else 0.0) / C11._planned(0.025, 0.010, 2.5), 0, 1))
                                          + 0.25 * float(np.clip(1 - out['xt_2p5'] / 0.05, 0, 1)) + 0.25 * 0.5 * (out['hit25_startup_L'] + out['hit25_startup_R']))
    out['phase_steady_score'] = (0.0 if out['stopped'] else 1.0) * (
        0.4 * float(np.clip(out['travel_est'] / max(plan - C11._planned(0.025, 0.010, 2.5), 1e-6), 0, 1))
        + 0.3 * float(np.mean([bool(t.get('clean_step')) for t in est_steps]) if est_steps else 0.0) + 0.3 * out['weak_clear_q25'])
    out['phase_finish_score'] = out['ret_success'] if not out['stopped'] else 0.0
    return out


def tasks(policies, grip, seed_list, parent_stem, H, seconds, cfg, placements=None, cfg_path=None, **extra):
    """policies: {name: zip path}"""
    return [{'name': n, 'zip': z, 'parent_stem': str(parent_stem), 'H': float(H), 'seconds': float(seconds), 'placement': pl, 'seed': s, 'grip': grip,
             'mu': grip_mu(cfg, grip, s), 'cfg_path': cfg_path, **extra}
            for s in seed_list for pl, _kg in (placements or C11.EVAL_PLACEMENTS) for n, z in policies.items()]


def evaluate(policies, grip, seed_list, pool, parent_stem, H, seconds, cfg, cfg_path=None, **extra):
    return pool.map(run, tasks(policies, grip, seed_list, parent_stem, H, seconds, cfg, cfg_path=cfg_path, **extra), chunksize=1)


def summarize(rows, name):
    R = [r for r in rows if r['name'] == name]
    out = {'n': len(R)}
    for k in KEYS:
        vals = np.array([r.get(k, float('nan')) for r in R], float)
        vals = vals[np.isfinite(vals)]
        out[k] = float(vals.mean()) if len(vals) else float('nan')
    out['stops'] = {s: sum(1 for r in R if r['stop'] == s) for s in sorted({r['stop'] for r in R if r['stop']})}
    out['ret_reasons'] = {s: sum(1 for r in R if r.get('ret_reason') == s) for s in sorted({r.get('ret_reason') for r in R if r.get('ret_reason')})}
    return out


def paired(rows, a, b, key):
    A = {(r['placement'], r['seed'], r['grip'], r['seconds']): r[key] for r in rows if r['name'] == a}
    B = {(r['placement'], r['seed'], r['grip'], r['seconds']): r[key] for r in rows if r['name'] == b}
    d = np.array([A[k] - B[k] for k in A if k in B and np.isfinite(A[k]) and np.isfinite(B[k])], float)
    if len(d) == 0:
        return {'mean': float('nan'), 'ci': [float('nan'), float('nan')], 'n': 0}
    se = float(d.std(ddof=1) / math.sqrt(len(d))) if len(d) > 1 else float('nan')
    return {'mean': float(d.mean()), 'ci': [float(d.mean() - 1.96 * se), float(d.mean() + 1.96 * se)], 'n': int(len(d))}


def pool(n=9):
    return mp.get_context('spawn').Pool(n)
