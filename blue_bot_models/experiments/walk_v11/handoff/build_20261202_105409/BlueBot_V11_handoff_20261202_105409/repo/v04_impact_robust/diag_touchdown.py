#!/usr/bin/env python3
"""V04 diagnosis: TOUCHDOWN DISCRIMINATION STUDY (EVALUATION ONLY - no policy is updated).

Question: which measurable touchdown signals separate HARD landings (peak 5 ms-filtered foot force > 2.5 BW, the
precursor of the 3 BW 'broke' stop) from good ones? A reward term is only justified if its signal discriminates.

Physics-rate logging: env.foot_forces() is already called after every mj_step inside env_v2._actuate; it is wrapped to
ALSO read (never write) sole kinematics, CoM velocity and body rates. The simulation is bit-identical.

Per touchdown (foot unloaded >= 30 ms, then force > 0.05 BW):
  vz_pre_mm_s      sole vertical speed, mean of the 10 ms before contact (negative = downward)
  vxy_pre_mm_s     sole horizontal speed at contact (scuff / placement while moving)
  com_vz_mm_s      whole-body CoM vertical speed at contact (the body falling onto the foot)
  peak_bw          max 5 ms-filtered force in the 80 ms after contact (the label source)
  rate_bw_s        max load rate in the first 30 ms
  other_load_bw    the other foot's load at contact (weight still on the stance foot?)
  ds_ms            double support after contact until the other foot unloads (< 0.02 BW), capped 300 ms
  air_ms, clear_mm swing duration and peak sole clearance
  pitch_deg, pitch_rate_dps  torso pitch / pitch rate at contact;  tilt_deg  sole tilt from horizontal at contact
  place_mm         touchdown sole position ahead of the CoM ground projection (heading frame)
  t_s              time in the episode (startup <= 2 s)

    .venv/bin/python v04_impact_robust/diag_touchdown.py [--seeds 12] [--workers 10]
Seeds 2,700,000+ (diagnostic only; disjoint from every guard / gate / final set).
"""
import argparse
import json
import math
import multiprocessing as mp
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
for p in (str(ROOT), str(ROOT / 'juan_imitation'), str(ROOT / 'ss10m_exp'), str(ROOT / 'v03_balance_juan'), str(HERE)):
    if p not in sys.path:
        sys.path.insert(0, p)
OUT = HERE / 'results'
FEATURES = ['load_at_release_bw', 'vz_pre_mm_s', 'vxy_pre_mm_s', 'com_vz_mm_s', 'rate_bw_s', 'other_load_bw', 'ds_ms', 'air_ms', 'clear_mm',
            'pitch_deg', 'pitch_rate_dps', 'tilt_deg', 'place_mm']
CONDS = {'nominal': None, 'stiff_slow': {'kp': 1.15, 'dead_ms': 80.0}, 'slow_only': {'dead_ms': 80.0}}


def policies():
    import v03_eval as VE
    run = ROOT / 'runs_v2' / 'v03_att_v2_pilot' / 'checkpoints' / 'checkpoint_500k'
    return {'goal_v2': VE.BASELINES['goal_v2'], 'juan_500k': VE.BASELINES['juan_500k'],
            'v03_att_v2_500k': ((str(run) + '.zip', str(run) + '_vecnormalize.pkl'), 'juan', 'att')}


def run_one(task):
    import ss_eval as E
    import v03_eval as VE
    from blue_bot_rl.v2 import gait_lab as G
    VE._install(task['arch'])
    env, obs, cfg_d = E._make(dict(policy=task['policy'], ref=task['ref'], case='randomized', mass=E.SHELL, stress=task['stress'],
                                   task='goal', target=1.0, seconds=task['seconds'], seed=task['seed']))
    model, vn = G.load_policy(task['policy'], cfg_d)
    import mujoco
    m, d = env.model, env.data
    log = []
    orig = env.foot_forces

    def spy():
        f = orig()
        pts, vel = env.soles()
        mujoco.mj_subtreeVel(m, d)                       # derived quantity only (no state change)
        tilt = [math.degrees(math.acos(min(1.0, abs(d.xmat[b].reshape(3, 3)[2, 2])))) for b in env.foot_bodies]
        g = env.gravity_robot()
        log.append(np.concatenate([[d.time], f, pts[:, 2], vel[:, 2], np.hypot(vel[:, 0], vel[:, 1]), pts[:, :2].ravel(),
                                   d.subtree_com[env.root][:2], [d.subtree_linvel[env.root][2]], [math.degrees(math.atan2(g[0], -g[2]))],
                                   [math.degrees(env.gyro_robot()[1])], tilt]))
        return f
    env.foot_forces = spy
    stop = None
    while True:
        a = model.predict(vn.normalize_obs(obs[None]), deterministic=True)[0][0]
        obs, _, term, trunc, info = env.step(a)
        if term or trunc:
            stop = 'broke' if info.get('broke') else ('fell' if term else 'time')
            break
    L = np.array(log)
    ahead = np.asarray(env.ahead, float)
    return {'tag': task['tag'], 'cond': task['cond'], 'seed': task['seed'], 'stop': stop, 'seconds': float(env.episode.t),
            'events': events(L, env.weight, m.opt.timestep, ahead), 'break': break_info(L, env.weight, m.opt.timestep) if stop == 'broke' else None}


def break_info(L, W, h):
    """for a 'broke' stop: which foot carried the peak, how long after that foot's touchdown, the other foot's load."""
    F = L[:, 1:3] / W
    n5 = max(1, int(round(0.005 / h)))
    tail = F[-int(0.02 / h):]
    leg = int(np.argmax(tail.max(0)))
    j = len(F) - 1
    while j > 0 and F[j, leg] >= 0.02:
        j -= 1
    since = (len(F) - 1 - j) * h
    first_air = j > 0
    return {'leg': leg, 'peak_bw': float(np.convolve(F[:, leg], np.ones(n5) / n5, 'same')[-int(0.02 / h):].max()),
            'ms_since_touchdown': float(1000 * since) if first_air else None, 'other_load_bw': float(F[-1, 1 - leg]),
            'other_unloaded': bool(F[-1, 1 - leg] < 0.02), 't_s': float(L[-1, 0] - L[0, 0])}


def events(L, W, h, ahead):
    t0 = L[0, 0]
    t, F = L[:, 0] - t0, L[:, 1:3] / W
    sz, vz, vxy = L[:, 3:5], L[:, 5:7], L[:, 7:9]
    sxy = L[:, 9:13].reshape(-1, 2, 2)
    cxy, cvz, pitch, prate, tilt = L[:, 13:15], L[:, 15], L[:, 16], L[:, 17], L[:, 18:20]
    n5, n10, n30, n80 = (max(1, int(round(x / h))) for x in (0.005, 0.010, 0.030, 0.080))
    Ff = np.stack([np.convolve(F[:, i], np.ones(n5) / n5, mode='same') for i in (0, 1)], 1)
    out = []
    for leg in (0, 1):
        o = 1 - leg
        air = F[:, leg] < 0.02
        i = 0
        N = len(t)
        while i < N:
            if not air[i]:
                i += 1
                continue
            j = i
            while j < N and F[j, leg] < 0.05:
                j += 1
            if j >= N:
                break
            if (j - i) * h >= 0.030 and j - n10 >= 0 and j + n80 < N:
                peak = float(Ff[j:j + n80, leg].max())
                seg = Ff[j:j + n30 + n5, leg]
                rate = float(np.max((seg[n5:] - seg[:-n5]) / (n5 * h))) if len(seg) > n5 else float('nan')
                k = j
                while k < min(N, j + int(0.3 / h)) and F[k, o] >= 0.02:
                    k += 1
                out.append({'leg': leg, 't_s': float(t[j]), 'peak_bw': peak, 'load_at_release_bw': float(F[min(k, N - 1), leg]), 'vz_pre_mm_s': float(1000 * vz[j - n10:j, leg].mean()),
                            'vxy_pre_mm_s': float(1000 * vxy[j - n10:j, leg].mean()), 'com_vz_mm_s': float(1000 * cvz[j]),
                            'rate_bw_s': rate, 'other_load_bw': float(F[j, o]), 'ds_ms': float(1000 * (k - j) * h),
                            'air_ms': float(1000 * (j - i) * h), 'clear_mm': float(1000 * sz[i:j, leg].max()),
                            'pitch_deg': float(pitch[j]), 'pitch_rate_dps': float(prate[j]), 'tilt_deg': float(tilt[j, leg]),
                            'place_mm': float(1000 * ahead @ (sxy[j, leg] - cxy[j]))})
            i = j + 1
    return out


def auc(x, y):
    """P(score of a hard touchdown > score of a good one); 0.5 = no discrimination. Ties count 1/2."""
    x, y = np.asarray(x, float), np.asarray(y, bool)
    ok = np.isfinite(x)
    x, y = x[ok], y[ok]
    if y.sum() == 0 or (~y).sum() == 0:
        return float('nan')
    r = np.argsort(np.argsort(x, kind='mergesort'), kind='mergesort').astype(float)
    for v in np.unique(x):                                     # average ranks for ties
        s = x == v
        if s.sum() > 1:
            r[s] = r[s].mean()
    n1, n0 = y.sum(), (~y).sum()
    return float((r[y].sum() - n1 * (n1 - 1) / 2) / (n1 * n0))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--seeds', type=int, default=12)
    ap.add_argument('--seconds', type=float, default=16.0)
    ap.add_argument('--workers', type=int, default=10)
    ap.add_argument('--policies', default='')
    ap.add_argument('--tag', default='')
    a = ap.parse_args()
    P = policies()
    if a.policies:
        P = {k: v for k, v in P.items() if k in a.policies.split(',')}
    tasks = [dict(tag=n, policy=p, ref=r, arch=ar, cond=c, stress=st, seed=2_700_000 + 1000 * ci + s, seconds=a.seconds)
             for n, (p, r, ar) in P.items() for ci, (c, st) in enumerate(CONDS.items()) for s in range(a.seeds)]
    with mp.get_context('spawn').Pool(a.workers) as pool:
        eps = pool.map(run_one, tasks, chunksize=1)
    ev = [dict(e, tag=x['tag'], cond=x['cond'], seed=x['seed'], ep_stop=x['stop']) for x in eps for e in x['events']]
    hard = np.array([e['peak_bw'] > 2.5 for e in ev])
    res = {'n_episodes': len(eps), 'n_touchdowns': len(ev), 'groups': {}, 'auc_pooled': {}, 'auc_within_juan': {}, 'auc_within_late': {}}
    for n in P:
        for c in CONDS:
            g = [e for e in ev if e['tag'] == n and e['cond'] == c]
            ge = [x for x in eps if x['tag'] == n and x['cond'] == c]
            pk = np.array([e['peak_bw'] for e in g])
            res['groups'][f'{n}/{c}'] = {'episodes': len(ge), 'broke_eps': sum(x['stop'] == 'broke' for x in ge), 'touchdowns': len(g),
                                         'peak_med': float(np.median(pk)), 'peak_p90': float(np.percentile(pk, 90)), 'hard_frac': float(np.mean(pk > 2.5)),
                                         **{f'{k}_med': float(np.nanmedian([e[k] for e in g])) for k in FEATURES}}
    juan = np.array([e['tag'] != 'goal_v2' for e in ev])
    late = np.array([e['t_s'] > 2.0 for e in ev])
    for k in FEATURES:
        x = np.array([e[k] for e in ev])
        res['auc_pooled'][k] = auc(x, hard)
        res['auc_within_juan'][k] = auc(x[juan], hard[juan])
        res['auc_within_late'][k] = auc(x[late], hard[late])
    # a candidate penalty must ALSO separate good from bad: hard-vs-good medians, and the share of hard touchdowns
    # that a threshold on the signal would catch while flagging few good ones (90th percentile of good touchdowns)
    res['hard_vs_good'] = {}
    for k in FEATURES:
        x = np.array([e[k] for e in ev])
        res['hard_vs_good'][k] = {'hard_med': float(np.nanmedian(x[hard])), 'good_med': float(np.nanmedian(x[~hard]))}
    OUT.mkdir(parents=True, exist_ok=True)
    res['breaks'] = [dict(x['break'], tag=x['tag'], cond=x['cond'], seed=x['seed']) for x in eps if x['break']]
    (OUT / f'diag_touchdown{a.tag}.json').write_text(json.dumps(res, indent=1))
    (OUT / f'diag_touchdown{a.tag}_events.json').write_text(json.dumps(ev))
    for b in res['breaks']:
        print('BREAK', b)
    print(f"{len(eps)} episodes, {len(ev)} touchdowns, hard (>2.5 BW) {hard.sum()}")
    for g, v in res['groups'].items():
        print(f"{g:28s} eps {v['episodes']:3d} broke {v['broke_eps']:2d} td {v['touchdowns']:4d} peak med {v['peak_med']:.2f} p90 {v['peak_p90']:.2f} hard {100 * v['hard_frac']:4.1f}%"
              f" vz {v['vz_pre_mm_s_med']:6.0f} ds {v['ds_ms_med']:4.0f} other {v['other_load_bw_med']:.2f} comvz {v['com_vz_mm_s_med']:5.0f}")
    print('feature            AUC pooled  within-Juan  within-late   hard med   good med')
    for k in FEATURES:
        print(f"{k:18s} {res['auc_pooled'][k]:9.3f} {res['auc_within_juan'][k]:11.3f} {res['auc_within_late'][k]:12.3f} "
              f"{res['hard_vs_good'][k]['hard_med']:10.1f} {res['hard_vs_good'][k]['good_med']:10.1f}")


if __name__ == '__main__':
    main()
