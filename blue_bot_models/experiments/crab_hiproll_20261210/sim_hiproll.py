#!/usr/bin/env python3
"""Hip-roll offset -> crab sensitivity (SIMULATION ONLY), 2026-12-10. Real floor logs (v13_line_tilt_6258k): measured minus commanded
hip roll, mean over the walk: LEFT +0.6 deg, RIGHT -1.3 deg (both walks), every other joint < 0.8 deg; real crab ~ -24 deg (travel
21 deg right with the nose ~3 deg left, untrimmed). Question: does a hip-roll offset of this size make the sim walker crab like that?
Mechanisms (joint index 0 L hip roll, 4 R hip roll, physical order):
  'track'  the servo holds the joint at target + delta and the ENCODER SEES IT (what the real logs show: load sag / weak servo)
  'calib'  hidden zero offset: the joint sits at target + delta but the encoder reports the commanded frame (sim joint_offset)
Eval harness = eval_line.walk (evalc.run13, 1.839 kg, Pi rules), parquet, HELD seeds 30200000.., 30 s. Per walk: signed travel angle
(fit after 2 s, + = left), mean nose angle after 2 s (+ = left), crab = travel - nose. Writes results_hiproll.json."""
import json
import math
import multiprocessing as mp
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
LINE = HERE.parent / 'v13_line_20261209'
sys.path.insert(0, str(LINE))
import line as L  # noqa: E402

ZIP = str(L.RUNS / 'v13_line30p_slope/final/ln_final_6258k.zip')
CONDS = {'none': ('track', {}), 'track R -1.3': ('track', {4: -1.3}), 'track R +1.3': ('track', {4: 1.3}),
         'track replica L+0.6 R-1.3': ('track', {0: 0.6, 4: -1.3}), 'track R -3': ('track', {4: -3.0}),
         'calib R -1.3': ('calib', {4: -1.3}), 'calib R +1.3': ('calib', {4: 1.3}), 'calib replica L+0.6 R-1.3': ('calib', {0: 0.6, 4: -1.3})}
N = 12


def walk(task):
    import eval_line as EL
    import evalc as E
    env = E._env13()
    base = env.env
    mech, off = CONDS[task['cond_name']]
    delta = np.zeros(8)
    for i, v in off.items():
        delta[i] = math.radians(v)
    if not hasattr(base, '_hr_wrapped'):
        from blue_bot_rl.env import BlueBotEnv          # the base servo model: the robust env's bus-delayed target ends here (super())
        orig_torque = BlueBotEnv.servo_torque
        orig_reset = env.reset

        def servo_torque(self, target, slack, inv_speed):
            return orig_torque(self, target + getattr(self, '_hr_track', 0.0), slack, inv_speed)

        def reset(*a, **k):
            o, i = orig_reset(*a, **k)
            base.servo.joint_offset = base.servo.joint_offset + base._hr_calib     # on top of the seed's own random offsets
            return o, i
        BlueBotEnv.servo_torque = servo_torque
        env.reset = reset
        base._hr_wrapped = True
    base._hr_track = delta if mech == 'track' else np.zeros(8)
    base._hr_calib = delta if mech == 'calib' else np.zeros(8)
    t2 = {k: v for k, v in task.items() if k != 'cond_name'}
    row = EL.walk(t2)
    M = E.Meter.last
    t, x, y = (np.asarray(M.T[k]) for k in ('t', 'x', 'y'))
    h = np.asarray(M.T['h'])
    sel = t > 2.0
    ang = math.degrees(math.atan(np.polyfit(x[sel], y[sel], 1)[0])) if sel.sum() > 50 and np.ptp(x[sel]) > 0.05 else None
    nose = float(np.mean(h[sel])) if sel.sum() else None
    return {'cond': task['cond_name'], 'seed': task['seed'], 'completed': row['completed'], 'stop': row['stop'], 'travel_deg': ang,
            'nose_deg': nose, 'crab_deg': (ang - nose) if (ang is not None and nose is not None) else None, 'dist_m': row['dist_m'],
            'lat_end_cm': 100 * row['lat_end_m'], 'seed_joint_offset_deg': None}


def main():
    T = [{'label': 'tilt', 'zip': ZIP, 'family': 'v13', 'seed': L.SEEDS['HELD'] + i, 'surface': 'parquet', 'placement': 'v7_cad', 'cond': 'nominal',
          'set': 'X', 'mass': '1.839', 'cond_name': c} for c in CONDS for i in range(N)]
    out = []
    with mp.get_context('spawn').Pool(10, maxtasksperchild=20) as p:
        for r in p.imap_unordered(walk, T, chunksize=1):
            out.append(r)
    (HERE / 'results_hiproll.json').write_text(json.dumps(out, indent=1, default=float))
    base = {r['seed']: r for r in out if r['cond'] == 'none'}
    print(f"{'condition':28s} {'travel':>8} {'nose':>7} {'crab':>7}  {'crab change vs none (median, per seed)':>12}  completed")
    for c in CONDS:
        R = [r for r in out if r['cond'] == c and r['crab_deg'] is not None]
        dc = [r['crab_deg'] - base[r['seed']]['crab_deg'] for r in R if base.get(r['seed'], {}).get('crab_deg') is not None]
        print(f"{c:28s} {np.median([r['travel_deg'] for r in R]):+8.1f} {np.median([r['nose_deg'] for r in R]):+7.1f} {np.median([r['crab_deg'] for r in R]):+7.1f}"
              f"  {np.median(dc):+8.1f} (IQR {np.percentile(dc, 25):+.1f}..{np.percentile(dc, 75):+.1f})  {sum(r['completed'] for r in out if r['cond'] == c)}/{N}")


if __name__ == '__main__':
    main()
