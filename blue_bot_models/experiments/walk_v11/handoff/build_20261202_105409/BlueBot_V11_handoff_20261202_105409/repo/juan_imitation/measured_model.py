#!/usr/bin/env python3
"""Describe the measured-mass variants (1.711 kg, covers on) vs the model as built. No simulation stepping."""
import sys, json
from pathlib import Path
HERE = Path(__file__).resolve().parent; sys.path.insert(0, str(HERE.parent)); sys.path.insert(0, str(HERE))
import mujoco, numpy as np
from blue_bot_rl import robot as R
from blue_bot_rl.v2 import gait_lab as G
from blue_bot_rl.v2.env_goal3 import BlueBotGoal3Env
import mass_variants as MV
out = {}
for v in ('model', 'cad_scaled', 'cover_shell'):
    env = BlueBotGoal3Env(G.variant_config({}))
    info = MV.apply(env, v, MV.MEASURED_KG) if v != 'model' else {'variant': 'model'}
    m, d = env.model, env.data
    mujoco.mj_forward(m, d)
    whole = R.BODY_FROM_ROBOT.T @ (d.subtree_com[env.root] - d.xpos[env.root])
    out[v] = {'mass_kg': round(float(m.body_mass[1:].sum()), 4), 'torso_kg': round(float(m.body_mass[env.root]), 4),
              'whole_com_robot_mm': (1000 * whole).round(1).tolist(), 'torso_inertia_gm2': (1000 * m.body_inertia[env.root]).round(3).tolist(),
              'inertia_valid': info.get('inertia_valid', True)}
    print(v, out[v])
(HERE / 'out' / 'measured_model.json').write_text(json.dumps(out, indent=1))
