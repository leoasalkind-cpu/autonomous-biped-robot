"""V06-C evaluation (SIMULATION ONLY): the official chain (a2_eval -> v06_eval -> v05_eval -> v04_eval -> ss_eval) plus ACCELERATION
episodes: task['schedule'] = (v_a, hold_s, accel, v_b) replaces the goal controller (2.0 m goal) with a speed schedule; the episode then
also reports (tr_ keys):
  tr_switched          the schedule reached its second speed segment before the episode ended
  tr_rate_p_pre/post   peak |pitch rate| over the 3 s before the switch / from the switch to ramp + 3 s after it (same for roll)
  tr_rate_ratio        post / pre pitch-rate peak            tr_overshoot   max 1.5 s window speed (CoM) in the 4 s after the ramp / v_b
  tr_settle_s          time from the switch until the 1.5 s window speed reaches 0.95 v_b
  tr_fail_after        the episode failed after the switch (unsafe and stop time >= switch)
Standard steady episodes are unchanged.
"""
import math
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
V6 = HERE.parent
for p in (str(V6), str(V6 / 'a2'), str(V6 / 'b'), str(V6 / 'b3'), str(HERE)):
    if p not in sys.path:
        sys.path.insert(0, p)
import a2_eval as AE  # noqa: E402
import b3_criteria as K  # noqa: E402

V5 = AE.VV.V5
_TR = {}
# V06-C seed sets (new; disjoint from every earlier set incl. V06-B3's 8.0-8.6M)
AE.C.SEEDS.update({'V06C_PROBE': 9_000_000, 'V06C_DEV': 9_100_000, 'V06C_SELECT': 9_300_000, 'V06C_FINAL': 9_600_000})
TR_KEYS = ['tr_switched', 'tr_rate_p_pre', 'tr_rate_p_post', 'tr_rate_r_pre', 'tr_rate_r_post', 'tr_rate_ratio', 'tr_overshoot', 'tr_settle_s', 'tr_fail_after']


def _install_schedule(sched):
    from c_env import make_schedule
    v_a, hold, accel, v_b = sched

    def set_target(env, v):
        D = 2.0
        env.goal['D'] = D
        env.target = env.start_xy + D * env.ahead
        env.goal['d_prev'] = float(np.linalg.norm(env.data.qpos[0:2] - env.target))
        env.ctrl = make_schedule(env.g, D, v_a, v_b, hold, accel)
        rec = {'t': [], 'rp': [], 'rr': [], 'x': []}
        step = env.step
        x0, fwd = env.data.subtree_com[env.root][:2].copy(), env.ahead.copy()

        def step_(a):
            res = step(a)
            gy = np.degrees(env.gyro_robot())
            rec['t'].append(env.episode.t); rec['rp'].append(float(gy[1])); rec['rr'].append(float(gy[0]))
            rec['x'].append(float((env.data.subtree_com[env.root][:2] - x0) @ fwd))
            return res
        env.step = step_
        _TR.update(env=env, rec=rec, sched=sched)
    return set_target


def _tr_metrics(row):
    env, rec, (v_a, hold, accel, v_b) = _TR['env'], _TR['rec'], _TR['sched']
    sw = env.ctrl.switch_t
    out = {k: float('nan') for k in TR_KEYS}
    out['tr_switched'] = float(bool(sw))
    if not sw or not rec['t']:
        out['tr_fail_after'] = 0.0
        return out
    t0 = sw[0]
    ramp = abs(v_b - v_a) / max(accel, 1e-9)
    t = np.array(rec['t']); rp, rr, x = np.abs(np.array(rec['rp'])), np.abs(np.array(rec['rr'])), np.array(rec['x'])
    pre, post = (t >= t0 - 3.0) & (t < t0), (t >= t0) & (t <= t0 + ramp + 3.0)
    if pre.any() and post.any():
        out.update({'tr_rate_p_pre': float(rp[pre].max()), 'tr_rate_p_post': float(rp[post].max()), 'tr_rate_r_pre': float(rr[pre].max()),
                    'tr_rate_r_post': float(rr[post].max())})
        out['tr_rate_ratio'] = out['tr_rate_p_post'] / max(out['tr_rate_p_pre'], 1e-6)
    W = int(round(1.5 / 0.02))                      # 1.5 s window speed from CoM displacement (~3 gait cycles: no stride ripple)
    if len(x) > W:
        ws = (x[W:] - x[:-W]) / (t[W:] - t[:-W])
        tw = t[W:]
        k = (tw >= t0 + ramp) & (tw <= t0 + ramp + 4.0)
        if k.any():
            out['tr_overshoot'] = float(ws[k].max() / v_b)
        reach = np.where((tw >= t0) & (ws >= 0.95 * v_b))[0]
        out['tr_settle_s'] = float(tw[reach[0]] - t0) if len(reach) else float('nan')
    out['tr_fail_after'] = float(row['unsafe'] > 0 and row['seconds'] >= t0)
    return out


def run_episode(task):
    sched = task.get('schedule')
    orig = V5.set_target
    _TR.clear()
    if sched:
        V5.set_target = _install_schedule(sched)
    try:
        row = AE.run_episode(task)
    finally:
        V5.set_target = orig
    if sched and _TR:
        row.update(_tr_metrics(row))
    return row


def evaluate(policies, seeds, pool, start='legacy', seconds_goal=32.0, schedule=None):
    """policies {name: (spec, ref, vmax)}; schedule = None (steady at vmax) or (v_a, hold, accel, v_b) applied to every policy (vmax = v_b)."""
    tasks = []
    for n, (pol, ref, v) in policies.items():
        for c in seeds:
            case, mass, stress, kind = AE.VV.CELLS[c]
            if kind != 'goal':
                continue
            for s in seeds[c]:
                t = dict(tag=n, policy=pol, ref=ref, arch='base', case=case, mass=mass, stress=stress, task=kind, seed=s, cell=c, target=1.0, vmax=float(v),
                         start=start, seconds=seconds_goal)
                if schedule:
                    t['schedule'] = tuple(schedule)
                tasks.append(t)
    rows = pool.map(run_episode, tasks, chunksize=1)
    res = {n: {c: sorted([r for r in rows if r['tag'] == n and r['cell'] == c], key=lambda r: r['seed']) for c in seeds if any(r['tag'] == n and r['cell'] == c for r in rows)}
           for n in policies}
    K.add_late(res)
    return res


def summarize(res, v_of):
    S = AE.summarize(res, v_of)
    for n, by in res.items():
        rows = [r for rows in by.values() for r in rows]
        for k in TR_KEYS:
            vals = [r[k] for r in rows if k in r and np.isfinite(r[k])]
            S[n][k] = float(np.mean(vals)) if vals else float('nan')
        if any('tr_overshoot' in r for r in rows):
            ov = [r['tr_overshoot'] for r in rows if np.isfinite(r.get('tr_overshoot', float('nan')))]
            S[n]['tr_overshoot_p90'] = float(np.percentile(ov, 90)) if ov else float('nan')
            st = [r['tr_settle_s'] for r in rows if np.isfinite(r.get('tr_settle_s', float('nan')))]
            S[n]['tr_settle_med'] = float(np.median(st)) if st else float('nan')
            S[n]['tr_ratio_med'] = float(np.nanmedian([r.get('tr_rate_ratio', float('nan')) for r in rows])) if rows else float('nan')
    return S
