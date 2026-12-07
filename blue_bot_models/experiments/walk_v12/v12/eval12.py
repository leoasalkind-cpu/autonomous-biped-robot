"""V12 matched evaluation (EVALUATION ONLY; simulation). Every policy runs the SAME episodes (seed, grip -> mu, mass placement 1.806 kg,
start, sensor noise, Pi profile 0 -> 0.025 m/s at 0.010 m/s^2, then the Pi return to crouch) in V12Env with the V12 scorer. A policy's own
swing lift (ff_m, 0 for the parent and the controls) is part of its controller and is applied in its episodes (reported).

Metrics = V11's (v11_eval.metrics: travel, stops, cross-track / heading, per-foot clearance / toe contact / kick-then-drag / landing gate,
loaded-foot slip, swing-toe drag, width, frontal lean at touchdown, balance, phases, return to crouch) on the COMMON 25 mm basis, plus:
  hit20 / hit25 / hit35 / hit50 per foot (established swings t >= 1 s) and the weaker foot; slip_mm (raw loaded-foot slide, mm);
  cm_lean (through-stance common-mode leg lean, deg: mean, |mean|, p90) and dm_lean (differential = weight transfer, |mean|);
  stance lean per leg (loaded single support, deg); align_q12 = 1 - mean(width cost12, lean cost12, cm cost12) / 3 (V12 bands);
  score12 = config12 score12 weights (clear_q at 25 mm, align_q12).
"""
import math
import multiprocessing as mp
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common12 as C12  # noqa: E402
import v11_eval as VE  # noqa: E402
from reward11 import width_cost, lean_cost  # noqa: E402

FOOT = C12.FOOT
GRIPS = ('low', 'normal')
MIL = (0.020, 0.025, 0.035, 0.050)
_W = {}
EXTRA = (['slip_mm', 'cm_lean_mean_deg', 'cm_lean_absmean_deg', 'cm_lean_p90_deg', 'dm_lean_absmean_deg', 'align_q12', 'width_q12', 'lean_q12', 'cm_q12', 'score12',
          'ff_mm', 'ff_peak_deg', 'broke', 'fell', 'r12_pen_cm']
         + [f'{k}_{f}' for f in FOOT for k in ('hit20', 'hit35', 'stance_lean_mean_deg', 'stance_lean_absmean_deg')]
         + ['weak_hit20', 'weak_hit35', 'weak_fwd_landing'])
KEYS = tuple(dict.fromkeys(list(VE.KEYS) + EXTRA))


def seeds(cfg, block, n, offset=0):
    b = cfg['eval']['seeds'][block] + offset
    return list(range(b, b + n))


def grip_mu(cfg, grip, seed):
    return VE.grip_mu(cfg, grip, seed)


def _env(arm, H, ff_m, seconds, cfg_path):
    key = ('env', arm, float(H), float(ff_m), float(seconds), cfg_path)
    if key not in _W:
        import torch as th
        th.set_num_threads(1)
        from env_v12 import V12Env
        cfg = C12.load_config(cfg_path)
        env = V12Env(C12.cfg_d_for(cfg, arm, H, ff_m, seconds=seconds))
        C12.push_state(env)
        _W[key] = env
    return _W[key]


def _policy(z):
    _W.setdefault('pol', {})
    if z not in _W['pol']:
        from stable_baselines3 import PPO
        _W['pol'][z] = PPO.load(z, device='cpu')
    return _W['pol'][z]


def run(task):
    """task: name, zip (None = zero correction: V05-A base + V06-A2 + reference only), H, ff_m, seconds, placement, seed, grip, mu, cfg_path,
    optional arm (scorer weights; None = evaluation scorer), capture (qpos for videos), keep (tds / swings)."""
    import mujoco
    cfg_path = task.get('cfg_path')
    VE._W['cfg_path'] = str(C12.CONFIG) if cfg_path is None else cfg_path
    env = _env(task.get('arm'), task['H'], task.get('ff_m', 0.0), task['seconds'], cfg_path)
    env.set_eval(task['placement'], C12.EVAL_KG, 'pi', task['mu'], trace=bool(task.get('capture')))
    pol = _policy(task['zip']) if task.get('zip') else None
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
        zero = np.zeros(env.action_space.shape)
        while True:
            a = pol.predict(obs[None], deterministic=True)[0][0] if pol is not None else zero
            obs, _, term, trunc, info = env.step(a)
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
    row.update(metrics(v, att, task['seconds'], cfg_path))
    row['ff_mm'] = 1000 * float(task.get('ff_m', 0.0))
    if task.get('keep') or task.get('capture'):
        row['tds'], row['swings'] = v['tds'], v['swings']
    if task.get('capture'):
        row['trace9'] = env.trace9
        row['capture'] = {'t': [c[0] - t_start for c in cap], 'qpos': [c[1].tolist() for c in cap]}
    return row


def metrics(v, att, seconds, cfg_path=None):
    out = VE.metrics(v, att, 0.025, seconds)                              # common 25 mm basis (clear_q, hitH = hit25)
    cfg = C12.load_config(cfg_path)
    W12 = cfg['width_v12']
    expo = max(v['n_ticks9'], 1) * 0.02
    out['slip_mm'] = float(v['slide9_mm'])
    out['broke'] = float(v.get('stop') == 'broke')
    out['fell'] = float(v.get('stop') == 'fell')
    for k in ('cm_lean_mean_deg', 'cm_lean_absmean_deg', 'cm_lean_p90_deg', 'dm_lean_absmean_deg', 'r12_pen_cm', 'ff_peak_deg'):
        out[k] = float(v.get(k, float('nan')))
    sw = v['swings']
    for f in range(2):
        nm = FOOT[f]
        est = [s for s in sw if int(s['foot']) == f and s['t0'] >= 1.0]
        out[f'hit20_{nm}'] = float(np.mean([s['h'] >= 0.020 for s in est])) if est else 0.0
        out[f'hit35_{nm}'] = float(np.mean([s['h'] >= 0.035 for s in est])) if est else 0.0
        out[f'stance_lean_mean_deg_{nm}'] = float(v.get(f'stance_lean_mean_deg_{f}', float('nan')))
        out[f'stance_lean_absmean_deg_{nm}'] = float(v.get(f'stance_lean_absmean_deg_{f}', float('nan')))
    out['weak_hit20'] = min(out['hit20_L'], out['hit20_R'])
    out['weak_hit35'] = min(out['hit35_L'], out['hit35_R'])
    out['weak_fwd_landing'] = min(out['gate_fwd_share_L'], out['gate_fwd_share_R'])
    LB = [t for t in v['tds'] if t['alt'] and t['max_load'] >= 0.5]
    W0 = float(v['W0_m'])
    wc = [width_cost(t['width'], W0, W12) for t in LB]
    lc = [lean_cost(t.get('lean_dev_deg', 0.0), W12['lean']) for t in LB]
    out['width_q12'] = 1.0 - (float(np.mean(wc)) if wc else 1.0)
    out['lean_q12'] = 1.0 - (float(np.mean(lc)) if lc else 1.0)
    cm = W12['cm']
    a = out['cm_lean_absmean_deg']
    out['cm_q12'] = 1.0 - (min(1.0, (max(0.0, a - cm['free_deg']) / (cm['full_deg'] - cm['free_deg'])) ** 2) if np.isfinite(a) else 1.0)
    out['align_q12'] = (out['width_q12'] + out['lean_q12'] + out['cm_q12']) / 3.0
    w = cfg['score12']['w']
    out['score12'] = (w['prog'] * out['prog_q'] + w['clear'] * out['clear_q'] + w['straight'] * out['straight_q'] + w['width'] * out['align_q12']
                      + w['bilateral'] * out['bilateral'] + w['grip'] * out['grip_q'] - 1.0 * out['stopped'])
    out['slip_rate_mmps'] = out['slip_rate']
    del expo
    return out


def tasks(policies, grip, seed_list, H, seconds, cfg, cfg_path=None, placements=None, **extra):
    """policies: {name: (zip or None, ff_m)}"""
    return [{'name': n, 'zip': z, 'ff_m': ff, 'H': float(H), 'seconds': float(seconds), 'placement': pl, 'seed': s, 'grip': grip, 'mu': grip_mu(cfg, grip, s),
             'cfg_path': cfg_path, **extra}
            for s in seed_list for pl, _kg in (placements or C12.EVAL_PLACEMENTS) for n, (z, ff) in policies.items()]


def evaluate(policies, grip, seed_list, pool, H, seconds, cfg, cfg_path=None, **extra):
    return pool.map(run, tasks(policies, grip, seed_list, H, seconds, cfg, cfg_path=cfg_path, **extra), chunksize=1)


def summarize(rows, name):
    R = [r for r in rows if r['name'] == name]
    out = {'n': len(R)}
    for k in KEYS:
        vals = np.array([r.get(k, float('nan')) if isinstance(r.get(k, float('nan')), (int, float)) else float('nan') for r in R], float)
        vals = vals[np.isfinite(vals)]
        out[k] = float(vals.mean()) if len(vals) else float('nan')
    out['stops'] = {s: sum(1 for r in R if r['stop'] == s) for s in sorted({r['stop'] for r in R if r['stop']})}
    return out


paired = VE.paired


def pool(n=4):
    return mp.get_context('spawn').Pool(n)
