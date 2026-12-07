#!/usr/bin/env python3
"""Which ankle floor does the simulator enforce on the servo TARGET, and how often would the robot's -19.8 deg deploy
clip cut the trained policy's ankle commands? 3 short episodes (Goal V2 policy, V2 ref / Juan ref / Juan crouch 9 mm)."""
import sys, math, numpy as np
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / 'juan_imitation'))
import stage25 as S
FLOOR = math.radians(-19.8)
if __name__ == '__main__':
    for c in ('v2ref', 'juan', 'juan_c9'):
        env, obs, act, _ = S.make(c, 'randomized', 7102)
        rs = env.cfg2.residual.residual_scale
        below, deficit, n = 0, [], 0
        while True:
            obs, _, term, trunc, _ = env.step(act(obs))
            raw = env.v2.q_ref + rs * env.v2.res_f
            tgt = np.clip(raw, env.joint_lo, env.joint_hi)
            b = [math.degrees(FLOOR - tgt[i]) for i in S.ANK if tgt[i] < FLOOR - 1e-9]
            below += bool(b); deficit += b; n += 1
            if term or trunc:
                break
        print(f'{c:8s} sim joint_lo ankle {math.degrees(env.joint_lo[3]):+.1f} deg, reference lo {math.degrees(env.reference.lo[3]):+.1f}; '
              f'ticks with an ankle TARGET below -19.8: {100 * below / n:.0f} % (mean {np.mean(deficit) if deficit else 0:.2f} deg, max {max(deficit) if deficit else 0:.2f})')
