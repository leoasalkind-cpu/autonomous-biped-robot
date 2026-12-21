"""Pitch-sign check (simulation): rotate the settled robot nose-down about its own left axis and read the Pi formula from the sim IMU."""
import json
import math
import sys

import numpy as np

import common132 as C
import train21
import mujoco
from env_v22 import V22Env

E = V22Env(train21.cfg_d(), pattern='V13', mode='eval', cmd=0.025)
E.rank = 0
E.set_eval('v7_shell', 1.76, 'pi', 0.6)
E.reset(seed=1)
e = E.env
m, d = e.model, e.data
g0 = e.gravity_robot()
base = {'pitch_deg': math.degrees(math.atan2(g0[0], -g0[2])), 'tilt_deg': math.degrees(math.acos(-g0[2]))}
q0 = d.qpos[3:7].copy()
out = {'settled': base, 'rotations': []}
for th in (5.0, -5.0):
    left_world = e.root_rot()[:, 1]                     # robot +y (left) in world
    qr = np.zeros(4)
    mujoco.mju_axisAngle2Quat(qr, left_world, math.radians(th))
    q = np.zeros(4)
    mujoco.mju_mulQuat(q, qr, q0)
    d.qpos[3:7] = q
    mujoco.mj_forward(m, d)
    g = e.gravity_robot()
    fwd_world = e.root_rot()[:, 0]
    out['rotations'].append({'rot_about_left_deg': th, 'nose_z_change_sign': float(np.sign(fwd_world[2])), 'pitch_deg': math.degrees(math.atan2(g[0], -g[2])),
                             'pitch_change_deg': math.degrees(math.atan2(g[0], -g[2])) - base['pitch_deg']})
    d.qpos[3:7] = q0
    mujoco.mj_forward(m, d)
print(json.dumps(out, indent=1))
