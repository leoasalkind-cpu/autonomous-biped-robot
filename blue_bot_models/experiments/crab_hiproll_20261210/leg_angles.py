#!/usr/bin/env python3
"""Leg angle vs the floor, per leg, during its OWN stance (SIMULATION + real floor log), user 12-10 ~14:50:
"is it possible the strong leg is extended outward while the weak leg is retracted inward beneath the robot?"
Convention (robot.py): hip roll + = leg swings to the robot's RIGHT (right leg outward, left leg inward). Reported as OUTWARD angles
(+ = foot further out from the body's midline than the hip, - = tucked in under the body).
SIM: the tilt-fix walker v13_line_tilt_6258k (the one walked on the floor) in the training env, deterministic, 20 s, 6 seeds, robots
nominal and weakR (right hip-roll servo x0.45). Per tick: leg angle vs the world vertical in the robot's frontal plane = angle of
(foot - hip) projected on (robot left axis made horizontal, world up); stance = foot load > 0.3 body weight; also each foot's sideways
distance from the torso, the hip-roll joint angle and its target.
REAL: floor log ppo_floor_v13_line_tilt_6258k_20261210_002716 (no trim): measured / commanded hip roll during each leg's ESTIMATED
stance (controller phase: left foot in swing for |phase - 0.25| < swing/2 -> right single support; right swing |phase - 0.75| < swing/2),
IMU torso roll in the same windows."""
import json
import math
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / 'v13_line_20261209'))
import line as L  # noqa: E402


def sim(hw, seeds):
    cd = L.cfg_d(20.0)
    import common132  # noqa: F401
    from stable_baselines3 import PPO
    import blue_bot_rl.robot as R
    m = PPO.load(L.TILT_FINAL + '.zip', device='cpu')
    W = dict(L.FOOT, wd_file='/nonexistent')
    env = L.make_env(cd, 'foot', W, 0, 31000000, True, hw)()
    inner = env.env
    out = {'L': {'out_deg': [], 'foot_side_cm': [], 'hip_q': [], 'hip_t': []}, 'R': {'out_deg': [], 'foot_side_cm': [], 'hip_q': [], 'hip_t': []}}
    for sd in seeds:
        o, _ = env.reset(seed=sd)
        e = inner.env
        mdl = e.model
        roots = [mdl.body(n).id for n in R.LEG_ROOTS]
        done = False
        while not done:
            a, _ = m.predict(o, deterministic=True)
            o, r, te, tr, info = env.step(a)
            done = te or tr
            d = e.data
            Rr = e.root_rot()
            left = Rr[:, 1].copy()
            left[2] = 0.0
            left /= np.linalg.norm(left)
            load = e.foot_forces() / max(float(e.weight), 1e-6)
            q = d.qpos[e.qpos_idx]
            tgt = np.asarray(e.episode.target, float)
            for f, side, sgn, j in ((0, 'L', 1.0, 0), (1, 'R', -1.0, 4)):
                if load[f] > 0.3 and e.episode.t > 2.0:
                    v = d.xpos[e.foot_bodies[f]] - d.xpos[roots[f]]
                    ang = math.degrees(math.atan2(float(v @ left), float(-v[2])))      # + = foot to the robot's left of its hip
                    out[side]['out_deg'].append(sgn * ang)                               # outward positive for both legs
                    out[side]['foot_side_cm'].append(sgn * 100 * float((d.xpos[e.foot_bodies[f]] - d.qpos[0:3]) @ left))
                    out[side]['hip_q'].append(math.degrees(q[j]))
                    out[side]['hip_t'].append(math.degrees(tgt[j]))
    return {s: {k: float(np.mean(v)) for k, v in D.items()} for s, D in out.items()}


def real():
    f = HERE.parent / 'physical_campaign/floor_logs/ppo_floor_v13_line_tilt_6258k_20261210_002716.json'
    Lg = json.loads(f.read_text())
    T = [x for x in Lg['ticks'] if x['t'] - Lg['ticks'][0]['t'] > 2.0]
    sw = 0.3967
    res = {}
    for side, center, j, sgn in (('R stance (left foot in swing)', 0.25, 4, 1.0), ('L stance (right foot in swing)', 0.75, 0, -1.0)):
        S = [x for x in T if abs(((x['phase'] - center + 0.5) % 1.0) - 0.5) < sw / 2]
        qm = np.degrees([x['q_meas'][j] for x in S])
        qc = np.degrees([x['q_cmd'][j] for x in S])
        res[side] = {'ticks': len(S), 'stance_leg_hip_roll_meas_outward_deg': float(sgn * qm.mean()), 'stance_leg_hip_roll_cmd_outward_deg': float(sgn * qc.mean()),
                     'torso_roll_deg': float(np.mean([x['roll_deg'] for x in S]))}
    return res


if __name__ == '__main__':
    seeds = [31000001 + i for i in range(6)]
    for name, hw in (('nominal', {'L': (1.0, 1.0), 'R': (1.0, 1.0)}), ('weakR x0.45', {'L': (1.0, 1.0), 'R': (0.45, 0.45)})):
        r = sim(hw, seeds)
        print(f"SIM {name:12s} " + ' | '.join(f"{s} leg in its stance: outward {v['out_deg']:+5.2f} deg, foot {v['foot_side_cm']:+5.2f} cm out from torso, "
                                              f"hip roll joint {v['hip_q']:+5.2f} (target {v['hip_t']:+5.2f})" for s, v in r.items()), flush=True)
    for k, v in real().items():
        print(f"REAL {k}: {json.dumps({a: round(b, 2) if isinstance(b, float) else b for a, b in v.items()})}", flush=True)
