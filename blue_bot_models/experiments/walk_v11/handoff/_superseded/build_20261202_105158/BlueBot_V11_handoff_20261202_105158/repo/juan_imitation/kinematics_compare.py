#!/usr/bin/env python3
"""Juan vs Blue Bot leg kinematics from the two MuJoCo models (no simulation stepping). Read-only.
    .venv/bin/python juan_imitation/kinematics_compare.py  -> juan_imitation/out/kinematics.json"""
import json, math, sys
from pathlib import Path
import mujoco, numpy as np
HERE = Path(__file__).resolve().parent
JUAN = Path.home() / 'Downloads/juan_learns_to_walk-main/juan/rl_scene.xml'
BB = HERE.parent / 'models/blue_bot_rl.xml'
JOINTS = ['hip_roll', 'hip_pitch', 'knee', 'ankle']


def legs(m):
    """joint ids per leg, by name; foot body = child of the ankle joint's body."""
    names = [m.joint(i).name for i in range(m.njnt)]
    out = {}
    for side in ('left', 'right'):
        ids = [next(i for i, n in enumerate(names) if side in n and j in n) for j in JOINTS]
        out[side] = ids
    return out


def analyse(path, home=None):
    m = mujoco.MjModel.from_xml_path(str(path)); d = mujoco.MjData(m)
    L = legs(m)
    root = m.jnt_bodyid[[i for i in range(m.njnt) if m.jnt_type[i] == mujoco.mjtJoint.mjJNT_FREE][0]]
    mujoco.mj_resetData(m, d); mujoco.mj_forward(m, d)       # legs straight (all 0)
    R = d.xmat[root].reshape(3, 3); p0 = d.xpos[root]
    tf = lambda x: R.T @ (x - p0)                              # world -> torso frame
    res = {'mass_kg': float(m.body_subtreemass[root]), 'legs': {}}
    for side, ids in L.items():
        anchors = [tf(d.xanchor[i]) for i in ids]
        axes = [R.T @ d.xaxis[i] for i in ids]
        foot = m.jnt_bodyid[ids[3]]
        geoms = [g for g in range(m.ngeom) if m.geom_bodyid[g] == foot]
        lows = []
        for g in geoms:                                       # lowest point of the foot geoms (straight legs)
            if m.geom_type[g] == mujoco.mjtGeom.mjGEOM_BOX:
                c = tf(d.geom_xpos[g]); Rg = R.T @ d.geom_xmat[g].reshape(3, 3); hs = m.geom_size[g]
                corners = [c + Rg @ (hs * np.array(s)) for s in np.array(np.meshgrid([-1, 1], [-1, 1], [-1, 1])).T.reshape(-1, 3)]
                lows.append((min(cc[2] for cc in corners), 2 * hs, c))
        sole = min(lows, key=lambda x: x[0]) if lows else (float('nan'), [np.nan] * 3, [np.nan] * 3)
        rng = [[math.degrees(x) for x in m.jnt_range[i]] for i in ids]
        # sign: foot displacement (torso frame) for +0.05 rad of each joint, straight legs
        eff = []
        for k, i in enumerate(ids):
            mujoco.mj_resetData(m, d); d.qpos[m.jnt_qposadr[i]] = 0.05; mujoco.mj_forward(m, d)
            eff.append((R.T @ (d.xpos[foot] - p0) - tf(0 * p0 + p0) - (np.array(anchors[3]) * 0)).tolist())
        mujoco.mj_resetData(m, d); mujoco.mj_forward(m, d)
        base = tf(d.xpos[foot])
        dfoot = [(np.array(e) - base) / 0.05 for e in eff]
        res['legs'][side] = {'joint_names': [m.joint(i).name for i in ids],
            'anchors_mm': [(1000 * a).round(1).tolist() for a in anchors], 'axes': [a.round(3).tolist() for a in axes],
            'thigh_mm': float(1000 * np.linalg.norm(anchors[2] - anchors[1])), 'shin_mm': float(1000 * np.linalg.norm(anchors[3] - anchors[2])),
            'ankle_to_sole_mm': float(1000 * (anchors[3][2] - sole[0])), 'hip_pitch_to_sole_mm': float(1000 * (anchors[1][2] - sole[0])),
            'foot_box_mm': (1000 * np.asarray(sole[1])).round(1).tolist(), 'foot_center_mm': (1000 * np.asarray(sole[2])).round(1).tolist(),
            'range_deg': [[round(a, 1), round(b, 1)] for a, b in rng],
            'foot_motion_per_rad_mm': {JOINTS[k]: (1000 * v).round(0).tolist() for k, v in enumerate(dfoot)}}
    if home is not None:
        mujoco.mj_resetData(m, d)
        if home == 'key':
            mujoco.mj_resetDataKeyframe(m, d, 0)
        else:
            for side, ids in L.items():
                for k, i in enumerate(ids):
                    d.qpos[m.jnt_qposadr[i]] = home[side][k]
        mujoco.mj_forward(m, d)
        R = d.xmat[root].reshape(3, 3); p0 = d.xpos[root]
        res['home_deg'] = {s: [round(math.degrees(d.qpos[m.jnt_qposadr[i]]), 2) for i in ids] for s, ids in L.items()}
        com = R.T @ (d.subtree_com[root] - p0)
        hip = R.T @ (d.xanchor[L['left'][1]] - p0)
        foot = R.T @ (d.xpos[m.jnt_bodyid[L['left'][3]]] - p0)
        res['home'] = {'com_torso_mm': (1000 * com).round(1).tolist(), 'hip_pitch_above_ankle_mm': float(1000 * (hip[2] - foot[2]))}
    return res


if __name__ == '__main__':
    cfg = json.loads((HERE.parent / 'deploy/walk_v2_goal2_homing_stage/artifacts/deploy_config.json').read_text())
    phys = cfg['joint_order_physical']; h = cfg['home_rad']
    # MJCF names are swapped for Blue Bot (MJCF left_* = physical RIGHT); home is symmetric so the side does not matter
    bb_home = {'left': [h[phys.index('left_' + j)] for j in JOINTS], 'right': [h[phys.index('right_' + j)] for j in JOINTS]}
    out = {'juan': analyse(JUAN, 'key'), 'blue_bot': analyse(BB, bb_home),
           'blue_bot_deploy_limits_deg': {'training_limits': np.degrees(np.array(cfg['training_limits_rad'])).round(1).tolist(),
                                          'controller_limits': np.degrees(np.array(cfg['controller_limits_rad'])).round(1).tolist(),
                                          'order': phys}}
    (HERE / 'out').mkdir(exist_ok=True)
    (HERE / 'out/kinematics.json').write_text(json.dumps(out, indent=1))
    for r in ('juan', 'blue_bot'):
        a = out[r]; l = a['legs']['left']
        print(f"== {r}: mass {a['mass_kg']:.2f} kg  joints {l['joint_names']}")
        print(f"   thigh {l['thigh_mm']:.1f} mm  shin {l['shin_mm']:.1f} mm  ankle->sole {l['ankle_to_sole_mm']:.1f} mm  hip pitch->sole {l['hip_pitch_to_sole_mm']:.1f} mm  foot box {l['foot_box_mm']}")
        print(f"   anchors (torso frame, mm) roll/pitch/knee/ankle {l['anchors_mm']}")
        print(f"   axes {l['axes']}")
        print(f"   ranges deg {l['range_deg']}")
        print(f"   foot motion per +1 rad (mm, torso x fwd/y left/z up): {l['foot_motion_per_rad_mm']}")
        print(f"   home {a.get('home_deg')}  {a.get('home')}")
