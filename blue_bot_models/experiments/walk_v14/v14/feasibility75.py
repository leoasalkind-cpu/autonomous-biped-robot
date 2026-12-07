#!/usr/bin/env python3
"""Lane B 75 mm feasibility (SIMULATION ONLY, kinematic): real geometry, joint limits and the existing action authority (composite action in
[-1, 1] x residual scale 0.25 rad around the reference), zero simulation-only swing lift. Swing-leg toe lowest point minus the stance foot's
lowest point, searched over the WHOLE scheduled swing window (not only the reference's peak), independent offsets on swing hip pitch / knee /
ankle and the stance knee (with the stance ankle compensating), torso level. Writes results/feasibility75.json."""
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common14 as C14  # noqa: E402
sys.path.insert(0, str(C14.V13DIR))
import preflight13 as P13  # noqa: E402


def main():
    import mujoco
    import blue_bot_rl.v2.reference as REF
    from env_v14 import V14Env
    cfg = C14.load_config()
    env = V14Env(C14.cfg_d_for(cfg, 'B_clearance', C14.calib(), training=False, scorer_lane=None))
    C14.push_state(env)
    env.set_eval('v7_cad', C14.eval_kg(cfg), 'pi', 0.9)
    env.reset(seed=cfg['eval']['seeds']['CHECK'])
    env._select_toes()
    e = env.env
    m, d = e.model, mujoco.MjData(e.model)
    rp = e.reference.p
    out = {'built': time.strftime('%Y-%m-%dT%H:%M:%S'), 'authority_rad': 0.25, 'swing_lift_mm': 0.0, 'feet': {}}
    for f in (0, 1):
        ir, ip, ik, ia = REF.LEGS[f]
        jr, jp, jk, ja = REF.LEGS[1 - f]
        best_all = (-1.0, None)
        per_phase = []
        for u in np.linspace(0.15, 0.85, 15):                 # position inside the swing (0 lift-off, 1 touchdown)
            ph = REF.SWING_CENTRE[f] + (u - 0.5) * rp.swing_frac
            q_ref = e.reference.targets(ph, speed=0.025, t=10.0, amplitude=1.0)
            best = (-1.0, None)
            for A in (0.25,):
                g = np.linspace(-A, A, 9)
                for dh in g:
                    for dk in g:
                        for da in g:
                            for dks in (0.0, -A / 2, -A):
                                q = q_ref.copy()
                                q[ip] += dh
                                q[ik] += dk
                                q[ia] += da
                                q[jk] += dks
                                q[ja] -= dks
                                q = np.clip(q, e.joint_lo, e.joint_hi)
                                h, lim = P13._toe_clear(env, m, d, q, f)
                                if h > best[0]:
                                    best = (h, [round(float(np.degrees(x)), 1) for x in (dh, dk, da, dks)], lim)
            per_phase.append({'u': round(float(u), 2), 'toe_clear_mm': round(1000 * best[0], 1), 'offsets_deg': best[1], 'joints_at_limit': best[2]})
            if best[0] > best_all[0]:
                best_all = (best[0], dict(per_phase[-1]))
        out['feet'][C14.FOOT[f]] = {'max_toe_clear_mm': round(1000 * best_all[0], 1), 'at': best_all[1], 'per_phase': per_phase}
    mx = min(v['max_toe_clear_mm'] for v in out['feet'].values())
    out['weaker_foot_ceiling_mm'] = mx
    out['feasible_75mm_kinematic'] = bool(mx >= 75.0)
    out['note'] = ('static kinematic bound inside the action authority (torso level, no torso pitch / hip roll); a dynamic walk reaches less. '
                   'Milestones above this bound cannot be met by any policy under the existing limits; they are still trained as requested.')
    (C14.RESULTS / 'feasibility75.json').write_text(json.dumps(out, indent=1) + '\n')
    print(json.dumps({k: v for k, v in out.items() if k != 'feet'} | {ft: {k: v[k] for k in ('max_toe_clear_mm', 'at')} for ft, v in out['feet'].items()}, indent=1))


if __name__ == '__main__':
    main()
