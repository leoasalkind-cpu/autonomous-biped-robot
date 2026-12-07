#!/usr/bin/env python3
"""V06-A2 diagnosis of the remaining startup lunge (EVALUATION ONLY - no training; protective stops untouched).

    .venv/bin/python v06_stable_start/a2/diag_a2.py --n 12 --workers 8
Seeds: V06A2_PROBE (6.0M+, never used before). Robot start (settled, phase 0); unstandable starts excluded.
Parts
  T  per-tick traces 0-2.5 s for V05-A 450K, V06-A 350K, reference only: CoM x / v / a, x - x_cmd, pitch / roll and rates,
     loads, contact / double support, sagittal joints (actual, commanded, applied-after-delay), a_V05A, delta, w(t),
     V06-A's per-step startup costs and whether the surge cost was saturated.
  X  ablations of V06-A 350K's correction (8 s episodes so hand-over failures count): authority x {0, 0.5, 1, 1.5, 2, 3};
     timing: correction delayed 0.1 / 0.2 s, window ending at 0.6 / 1.0 s, extended to 3.5 s; per joint group: correction
     only on hips / knees / ankles / hip-roll; and a reference check: V05-A's own sagittal residual cancelled for 0.6 s.
Writes results/diag_a2.json (+ traces) and results/diag_a2.md; plots: plot_diag_a2.py (anaconda python has matplotlib).
"""
import argparse
import json
import math
import multiprocessing as mp
import os
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
V6 = HERE.parent
sys.path.insert(0, str(V6))
import v06_common as C  # noqa: E402
import v06_startup as S  # noqa: E402

ROOT = V6.parent
V06A = ROOT / 'runs_v2' / 'v06_A_startup' / 'checkpoints' / 'checkpoint_350k.zip'
CELLS = ['m_shell', 'm_cad', 'com_fwd15', 'com_back15', 'stiff_slow', 'fric_low', 'lean_back', 'backfall']
PROBE = 6_000_000
HIP, KNEE, ANK, HROLL = [1, 5], [2, 6], [3, 7], [0, 4]
ABL = {
    'v05a': dict(scale=0.0), 'v06a': dict(scale=1.0),
    'auth_0.5': dict(scale=0.5), 'auth_1.5': dict(scale=1.5), 'auth_2': dict(scale=2.0), 'auth_3': dict(scale=3.0),
    'delay_0.1': dict(scale=1.0, t_on=0.1), 'delay_0.2': dict(scale=1.0, t_on=0.2),
    'end_0.6': dict(scale=1.0, end=(0.3, 0.6)), 'end_1.0': dict(scale=1.0, end=(0.6, 1.0)), 'end_3.5': dict(scale=1.0, end=(2.5, 3.5)),
    'only_hip': dict(scale=1.0, joints=HIP), 'only_knee': dict(scale=1.0, joints=KNEE), 'only_ankle': dict(scale=1.0, joints=ANK),
    'only_hroll': dict(scale=1.0, joints=HROLL), 'no_ankle': dict(scale=1.0, joints=HIP + KNEE + HROLL),
    'cancel_sag_0.6': dict(scale=0.0, cancel=0.6),
}
T_TRACE = 2.5


def wfun(t, ab):
    if t < ab.get('t_on', 0.0):
        return 0.0
    if 'end' in ab:
        a, b = ab['end']
        return 1.0 if t <= a else 0.0 if t >= b else 0.5 * (1 + math.cos(math.pi * (t - a) / (b - a)))
    return S.window(t)


def seeds(n):
    names = C.CELL_ORDER
    return {c: list(range(PROBE + 1000 * names.index(c), PROBE + 1000 * names.index(c) + n)) for c in CELLS}


def run(task):
    try:
        os.nice(5)
    except OSError:
        pass
    from blue_bot_rl.v2 import gait_lab as G
    import mujoco  # noqa: F401
    ab = ABL.get(task['abl'], {}) if task['abl'] != 'ref' else None
    env, obs, cfg_d = C.make(dict(ref='v2', cell=task['cell'], seed=task['seed'], seconds=task['seconds'] + 1.0, start='robot', target=0.065))
    env._max_steps = int(round((task['seconds'] + 1.0) / env.dt))
    standable = bool(getattr(env, '_v06_standable', True))
    base_model, vn = G.load_policy((str(C.V05A) + '.zip', str(C.V05A) + '_vecnormalize.pkl'), cfg_d)
    mod = S.StartupModule(str(V06A)) if ab is not None and (ab.get('scale', 0) > 0) else None
    rec = C.attach_recorder(env, 3.0)
    d, tr, m = env.data, env.tracker, env.model
    soles = [next(g for g in gs if 'sole' in m.geom(g).name) for gs in env.foot_geoms]
    h0 = env.yaw()
    fwd0 = np.array([math.cos(h0), math.sin(h0)])
    com0 = d.subtree_com[env.root][:2].copy()
    p0, r0 = C.pitch_roll(env)
    keep = task.get('trace', False)
    T = {k: [] for k in ('t', 'x', 'xc', 'pitch', 'roll', 'rate_p', 'rate_r', 'load_l', 'load_r', 'w', 'q', 'cmd_tgt', 'applied', 'a_base', 'delta',
                         'c_surge', 'c_att', 'sat', 'foot_x_l', 'foot_x_r')}
    stop, info = None, {}
    from v06_env import V06
    v = V06
    while True:
        t0 = env.episode.t
        bn = vn.normalize_obs(obs[None])
        a_b = base_model.predict(bn, deterministic=True)[0][0]
        if ab is None:
            a, dl, w = np.zeros(8), np.zeros(8), 0.0
        else:
            w = wfun(t0, ab)
            dl = mod.delta(S.learner_obs(bn, t0, a_b[None]))[0] if (mod is not None and w > 0) else np.zeros(8)
            mask = np.zeros(8)
            mask[ab.get('joints', list(range(8)))] = 1.0
            a = np.clip(a_b + ab.get('scale', 0.0) * S.K * w * dl * mask, -1.0, 1.0)
            if ab.get('cancel') and t0 < ab['cancel']:
                a = a.copy()
                a[C.SAG] = 0.0                                    # V05-A's sagittal residual removed (reference + roll only)
        obs, _, term, trunc, info = env.step(a)
        t = env.episode.t
        if keep and t <= T_TRACE + 1e-9:
            x = float((d.subtree_com[env.root][:2] - com0) @ fwd0)
            xc = float(getattr(env.ctrl, 'est', 0.0))
            p, r = C.pitch_roll(env)
            gy = np.degrees(env.gyro_robot())
            surge_x = max(0.0, x - xc - v['surge_free_m']) / v['surge_scale_m']
            c_s = v['w_surge_f'] * min(1.0, surge_x ** 2)
            dp, dr = p - p0, r - r0
            c_a = v['w_att'] * min(1.0, (max(0.0, abs(dp) - 2) / 4) ** 2 + (max(0.0, abs(gy[1]) - 25) / 40) ** 2
                                   + 0.5 * ((max(0.0, abs(dr) - 2) / 4) ** 2 + (max(0.0, abs(gy[0]) - 40) / 60) ** 2))
            loads = np.asarray(tr.loads, float) / env.weight
            q = d.qpos[env.qpos_idx] - env.servo.joint_offset
            for k, val in (('t', t), ('x', x), ('xc', xc), ('pitch', dp), ('roll', dr), ('rate_p', gy[1]), ('rate_r', gy[0]),
                           ('load_l', loads[0]), ('load_r', loads[1]), ('w', w), ('q', np.degrees(q - env.home_joint).tolist()),
                           ('cmd_tgt', np.degrees(env.episode.target_buf[-1] - env.home_joint).tolist()),
                           ('applied', np.degrees(env.applied - env.home_joint).tolist()), ('a_base', a_b.tolist()),
                           ('delta', (S.K * w * dl).tolist()), ('c_surge', c_s), ('c_att', c_a), ('sat', float(surge_x >= 1.0)),
                           ('foot_x_l', float((d.geom_xpos[soles[0]][:2] - com0) @ fwd0)), ('foot_x_r', float((d.geom_xpos[soles[1]][:2] - com0) @ fwd0))):
                T[k].append(val)
        if term or trunc or t >= task['seconds'] - 1e-9:
            if term:
                mm = info.get('episode_metrics', {})
                stop = next((k for k in ('tilt', 'gyro', 'heading') if mm.get(f'stop_{k}')), '') or ('fell' if mm.get('fell') else 'broke' if mm.get('broke') else 'term')
            break
    out = dict(task)
    out.update(C.st_row(rec))
    out.update({'standable': standable, 'stop': stop or '', 'unsafe': float(bool(stop)), 'stop_t': float(env.episode.t) if stop else float('nan'),
                'forward_m': float((d.subtree_com[env.root][:2] - com0) @ fwd0)})
    if keep:
        out['trace'] = T
    return out


def tasks(n):
    sd, T = seeds(n), []
    for c in CELLS:
        for i, s in enumerate(sd[c]):
            for name in ['ref'] + list(ABL):
                T.append(dict(abl=name, cell=c, seed=s, seconds=8.0, trace=(name in ('ref', 'v05a', 'v06a'))))
    return T


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--n', type=int, default=12)
    ap.add_argument('--workers', type=int, default=8)
    a = ap.parse_args()
    T = tasks(a.n)
    print(f'{len(T)} episodes', flush=True)
    t0 = time.time()
    with mp.get_context('spawn').Pool(a.workers) as pool:
        rows = []
        for i, r in enumerate(pool.imap_unordered(run, T, chunksize=2)):
            rows.append(r)
            if (i + 1) % 400 == 0:
                print(f'  {i + 1}/{len(T)} {time.time() - t0:.0f}s', flush=True)
    bad = {(r['cell'], r['seed']) for r in rows if not r['standable']}
    rows = [r for r in rows if (r['cell'], r['seed']) not in bad]
    out = V6 / 'results'
    traces = {k: [r['trace'] for r in rows if r['abl'] == k and 'trace' in r] for k in ('ref', 'v05a', 'v06a')}
    slim = [{k: v for k, v in r.items() if k != 'trace'} for r in rows]
    (out / 'diag_a2_traces.json').write_text(json.dumps(traces))
    (out / 'diag_a2.json').write_text(json.dumps({'rows': slim, 'unstandable': sorted(bad), 'seconds': time.time() - t0}, default=float))
    print(f'done {time.time() - t0:.0f}s, {len(slim)} standable rows, {len(bad)} unstandable starts excluded')


if __name__ == '__main__':
    main()
