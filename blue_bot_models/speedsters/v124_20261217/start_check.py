#!/usr/bin/env python3
"""SIMULATION ONLY (12-17 15:20, user: "should we add a loss function that tells the policy it should start slow, then gradually increase
its speed"): where and why do V124 standing (ramp) starts fail? Per episode: failure time, scheduled vs actual speed at the failure,
how far the robot ran AHEAD of the speed schedule before it (over-speed), pitch error and body rotation at the failure.
    start_check.py <checkpoint stem> [--n 48] [--weak 0|1]"""
import json
import math
import multiprocessing as mp
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
STEM = sys.argv[1]
N = int(sys.argv[sys.argv.index('--n') + 1]) if '--n' in sys.argv else 48
WEAK = int(sys.argv[sys.argv.index('--weak') + 1]) if '--weak' in sys.argv else 0
PACE = sys.argv[sys.argv.index('--pace') + 1] if '--pace' in sys.argv else 'time'   # 'self' = speed_gov governor (16:55)


def one(seed):
    sys.path.insert(0, str(HERE))
    import imit124 as J
    import speed  # noqa: F401  (repo paths for the policy class)
    import common132  # noqa: F401
    import common13  # noqa: F401
    from stable_baselines3 import PPO
    from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize
    m = PPO.load(STEM + '.zip', device='cpu', custom_objects={'learning_rate': 1e-4, 'lr_schedule': lambda _: 1e-4, 'clip_range': lambda _: 0.2})
    vn = VecNormalize.load(STEM + '_vecnormalize.pkl', DummyVecEnv([J.make_env(0, 1)]))
    vn.training = False
    st = json.loads(Path(STEM + '_state.json').read_text())
    mon = J.make_env(0, seed, v_top=float(st.get('v_top', 0.45)))()
    e = mon.env
    e.c['p_ramp'] = 1.0
    e.c['p_weak_r'] = float(WEAK)
    e.c['pace'] = PACE
    obs, _ = mon.reset(seed=seed)
    T = []
    done = False
    while not done:
        a, _ = m.predict(vn.normalize_obs(obs[None])[0], deterministic=True)
        obs, r, te, tr, info = mon.step(a)
        done = te or tr
        g = e.gravity_robot()
        w = e.gyro_robot()
        pitch = math.atan2(g[0], -g[2])
        T.append((e.t_now(), e.v_tgt, float(e.stats['v_ema']), math.degrees(pitch - e.X['pitch_rad']),
                  math.degrees(math.atan2(-g[1], -g[2])), math.hypot(float(w[0]), float(w[1]))))
    T = np.array(T)
    im = info['imit']
    out = {'seed': seed, 'stop': im['stop'], 'len_s': float(T[-1, 0]), 'accel': im['accel'], 't_reach_s': im.get('t_reach_s'), 'v_end': im.get('v_end')}
    over = T[:, 2] - T[:, 1]
    k2 = T[:, 0] <= 2.0
    out['over_max_first2s'] = float(over[k2].max())          # m/s ahead of the schedule (max, first 2 s)
    out['over_mean_1to3s'] = float(over[(T[:, 0] > 1.0) & (T[:, 0] <= 3.0)].mean()) if np.any(T[:, 0] > 1.0) else None
    if im['stop']:
        j = max(0, len(T) - 15)                               # 0.3 s before the end
        out.update({'v_sched_at_fail': float(T[-1, 1]), 'v_at_fail': float(T[j, 2]), 'over_at_fail': float(over[j]),
                    'pitch_err_at_fail': float(T[j, 3]), 'roll_at_fail': float(T[j, 4]), 'w_at_fail': float(T[j, 5])})
    return out


if __name__ == '__main__':
    with mp.get_context('spawn').Pool(4) as p:
        R = p.map(one, [8_800_000 + 37 * k for k in range(N)])
    name = Path(STEM).name
    (HERE / 'results' / f'start_{name}{"_weak" if WEAK else ""}{"_self" if PACE == "self" else ""}.json').write_text(json.dumps(R, indent=1, default=float))
    F = [r for r in R if r['stop']]
    print(f'{name}: {len(R) - len(F)}/{len(R)} full 12 s runs (weak right servo {"on" if WEAK else "off"}, pace {PACE}) | end speed '
          f'{np.mean([r["v_end"] for r in R if r.get("v_end") is not None]):.3f} m/s | reached 0.9 x top in '
          f'{sum(r["t_reach_s"] is not None for r in R)}/{len(R)}, median {np.median([r["t_reach_s"] for r in R if r["t_reach_s"] is not None] or [np.nan]):.1f} s')
    bins = [(0, 1.0), (1.0, 2.0), (2.0, 4.0), (4.0, 8.0), (8.0, 12.1)]
    for lo, hi in bins:
        b = [r for r in F if lo <= r['len_s'] < hi]
        if b:
            print(f'  fails {lo:>4.1f}-{hi:<4.1f} s: {len(b):2d} | stop types {dict((s, sum(r["stop"] == s for r in b)) for s in set(r["stop"] for r in b))} | '
                  f'sched v {np.mean([r["v_sched_at_fail"] for r in b]):.2f} | actual v {np.mean([r["v_at_fail"] for r in b]):.2f} | '
                  f'ahead of schedule {np.mean([r["over_at_fail"] for r in b]):+.3f} m/s | pitch err {np.mean([r["pitch_err_at_fail"] for r in b]):+.1f} deg | '
                  f'|roll| {np.mean([abs(r["roll_at_fail"]) for r in b]):.1f} deg')
    ok = [r for r in R if not r['stop']]
    for lab, rr in (('full runs', ok), ('failed runs', F)):
        if rr:
            print(f'  {lab}: max ahead of schedule in first 2 s {np.mean([r["over_max_first2s"] for r in rr]):+.3f} m/s, '
                  f'mean ahead 1-3 s {np.nanmean([r["over_mean_1to3s"] if r["over_mean_1to3s"] is not None else np.nan for r in rr]):+.3f} m/s, '
                  f'accel {np.mean([r["accel"] for r in rr]):.3f} m/s2')
