#!/usr/bin/env python3
"""Focused follow-ups to track_reference.py: which joints each reference clips, and 4 more randomized seeds."""
import sys, numpy as np, multiprocessing as mp
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / 'juan_imitation'))
import track_reference as T, juan_reference as JR

def clipping():
    from blue_bot_rl.v2 import gait_lab as G
    from blue_bot_rl.v2.env_goal3 import BlueBotGoal3Env
    names = ['L_roll', 'L_pitch', 'L_knee', 'L_ankle', 'R_roll', 'R_pitch', 'R_knee', 'R_ankle']
    for v in ('ref_v2', 'ref_juan'):
        env = BlueBotGoal3Env(G.variant_config({}))
        if v == 'ref_juan':
            JR.install(env)
        G.reset_episode(env, 'nominal', 'speed', speed=0.05, seed=0)      # limits are set at reset
        ref, cl, q = env.reference, np.zeros(8), []
        for ph in np.linspace(0, 1, 200, endpoint=False):
            q.append(ref.targets(ph, speed=0.05, t=10.0, amplitude=0.7325)); cl += ref.last_clipped
        q = np.degrees(np.array(q))
        print(v, 'clipped share per joint:', {n: round(c / 200, 2) for n, c in zip(names, cl) if c},
              '| ankle', q[:, 3].min().round(1), '..', q[:, 3].max().round(1), '(lo', np.degrees(ref.lo[3]).round(1), ')')

if __name__ == '__main__':
    clipping()
    if '--clip-only' in sys.argv:
        sys.exit()
    tasks = [(v, 'randomized', s) for v in ('ref_v2', 'ref_juan') for s in range(7103, 7107)]
    with mp.get_context('spawn').Pool(8) as p:
        rows = p.map(T.episode, tasks)
    for v in ('ref_v2', 'ref_juan'):
        R = [r for r in rows if r['variant'] == v]
        print(v, 'randomized x4: falls', sum(r['fell'] for r in R), '| s', [round(r['seconds'], 1) for r in R],
              '| fwd mm', [round(r['forward_mm']) for r in R], '| alt', [r['alt_steps'] for r in R],
              '| slip/fwd', [round(r['slip_per_forward'], 2) for r in R], '| stops', [r['stop'] for r in R])
