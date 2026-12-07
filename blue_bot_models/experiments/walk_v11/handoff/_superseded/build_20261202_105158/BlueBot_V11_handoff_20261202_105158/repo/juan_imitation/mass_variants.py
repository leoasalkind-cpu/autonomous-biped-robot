"""Heavier-robot simulation variants (2.05 kg, the previously REPORTED physical weight) applied IN MEMORY to an
environment's MuJoCo model. models/*.xml, calibration and every checkpoint stay untouched.

Model as built (models/blue_bot_rl.xml, generated from the CAD export): 1.686 kg = torso 841.5 g (one lumped body: shell,
pelvis, LiDAR bracket geometry, inertia from CAD), hip carriers 2 x 90 g, thighs 2 x 65 g, shins 2 x 130 g, feet 2 x 137 g.
The project documents a Raspberry Pi 4 and 8 Hiwonder HTD-35H servos; nothing records whether the CAD torso mass contains
the Pi, battery, LiDAR, servo bus adapter, BNO055, wiring or fasteners, and no component masses or positions are
measured. So the missing 364 g is represented by a few PLAUSIBLE placements (assumptions documented per variant):

  torso_mid     +364 g as a 90 x 60 x 40 mm block at the torso's own CoM (battery + electronics inside the shell)
  torso_high    +150 g at the LiDAR bracket (top of torso, z 0.461 m: LiDAR + mount) and +214 g at the torso CoM
                (battery / Pi) - raises the CoM
  high_back     torso_high with both blocks 15 mm toward the robot's BACK (the real-floor backward-fall hypothesis)
  proportional  every body x 1.216 with unchanged CoM (CAD under-counts cables / screws / horns everywhere, legs included)

Blocks are solid boxes (inertia (m/12)(b^2 + c^2) ...), merged into the torso by the parallel-axis theorem; the merged
inertia is re-diagonalised (new body_inertia + body_iquat). env.nominal is updated so the environment's own mass / CoM
randomization then scales the HEAVIER robot; the weight-based gait thresholds are rescaled.
"""
import mujoco
import numpy as np

from blue_bot_rl import robot as R

TARGET_KG = 2.05
BACK = -R.BODY_FROM_ROBOT[:, 0]                 # robot -x (backward) in the torso body frame


def _full_inertia(m, b):
    q = m.body_iquat[b]
    Rm = np.zeros(9)
    mujoco.mju_quat2Mat(Rm, q)
    Rm = Rm.reshape(3, 3)
    return Rm @ np.diag(m.body_inertia[b]) @ Rm.T


def _box_inertia(mass, size):
    a, b, c = size
    return mass / 12.0 * np.diag([b * b + c * c, a * a + c * c, a * a + b * b])


def _merge(m, b, blocks):
    """blocks: [(mass, pos_in_body_frame (3,), box size (3,))] merged into body b."""
    M, c, I = float(m.body_mass[b]), m.body_ipos[b].copy(), _full_inertia(m, b)
    tot = M + sum(x[0] for x in blocks)
    cn = (M * c + sum(x[0] * np.asarray(x[1]) for x in blocks)) / tot
    par = lambda mass, d: mass * (np.dot(d, d) * np.eye(3) - np.outer(d, d))
    In = I + par(M, c - cn)
    for mass, p, size in blocks:
        In += _box_inertia(mass, size) + par(mass, np.asarray(p) - cn)
    w, V = np.linalg.eigh(In)
    if np.linalg.det(V) < 0:
        V[:, 0] *= -1
    q = np.zeros(4)
    mujoco.mju_mat2Quat(q, V.flatten())
    m.body_mass[b], m.body_ipos[b], m.body_inertia[b], m.body_iquat[b] = tot, cn, w, q


def variant_blocks(m, root, name, extra):
    c = m.body_ipos[root].copy()
    lidar = np.array([0.0, -0.0068, 0.461458])            # torso_lidar_bracket geom position (body frame)
    if name == 'torso_mid':
        return [(extra, c, (0.09, 0.06, 0.04))]
    if name in ('torso_high', 'high_back'):
        sh = 0.015 * BACK if name == 'high_back' else np.zeros(3)
        return [(0.150, lidar + sh, (0.10, 0.06, 0.04)), (extra - 0.150, c + sh, (0.09, 0.06, 0.035))]
    raise ValueError(name)


# ---------------------------------------------------------------- MEASURED robot (2026-11-21): 1,711 g with torso covers
# (1,569 g without; covers 142 g; no LiDAR / camera mount / camera). Two readings of the CAD torso (841.5 g, shells
# modelled as geometry 'torso_torso_shell' 156x116x148 mm at z 0.393 m and 'torso_pelvis_shell' 161x83x67 mm at z 0.291 m):
#   cad_scaled   CAD INCLUDES the covers: model 1.686 vs 1.711 with covers AND 1.544 vs 1.569 without -> the same 25 g
#                deficit both ways (the more consistent reading); the 25 g is spread over the torso (mass + inertia scaled)
#   cover_shell  CAD EXCLUDES the covers: the torso core is reduced by 117 g (1.686 - 1.569) and the 142 g covers are
#                added as 2 mm thin-walled shells on the two shell boxes (mass by surface area) -> larger torso inertia
MEASURED_KG = 1.711
COVER_KG = 0.142
SHELLS = [((0.0, -0.0085, 0.393109), (0.1556, 0.1158, 0.1476)), ((0.0, -0.01475, 0.29095), (0.1610, 0.0825, 0.0665))]


def _shell_inertia(mass, size, t=0.002):
    a, b, c = size
    outer = a * b * c
    inner = max(a - 2 * t, 1e-6) * max(b - 2 * t, 1e-6) * max(c - 2 * t, 1e-6)
    rho = mass / (outer - inner)
    I = lambda m_, x, y, z: m_ / 12.0 * np.diag([y * y + z * z, x * x + z * z, x * x + y * y])
    return I(rho * outer, a, b, c) - I(rho * inner, a - 2 * t, b - 2 * t, c - 2 * t)


def _merge_shells(m, b, shells):
    """shells: [(mass, center, size)] merged into body b as thin-walled boxes (parallel-axis theorem)."""
    M, c, I = float(m.body_mass[b]), m.body_ipos[b].copy(), _full_inertia(m, b)
    tot = M + sum(s[0] for s in shells)
    cn = (M * c + sum(s[0] * np.asarray(s[1]) for s in shells)) / tot
    par = lambda mass, d: mass * (np.dot(d, d) * np.eye(3) - np.outer(d, d))
    In = I + par(M, c - cn)
    for mass, p, size in shells:
        In += _shell_inertia(mass, size) + par(mass, np.asarray(p) - cn)
    w, V = np.linalg.eigh(In)
    if np.linalg.det(V) < 0:
        V[:, 0] *= -1
    q = np.zeros(4)
    mujoco.mju_mat2Quat(q, V.flatten())
    m.body_mass[b], m.body_ipos[b], m.body_inertia[b], m.body_iquat[b] = tot, cn, w, q


def _measured(m, root, name, target_kg, base_total):
    if name == 'cad_scaled':
        k = (m.body_mass[root] + (target_kg - base_total)) / m.body_mass[root]
        m.body_mass[root] *= k
        m.body_inertia[root] *= k
    elif name == 'cover_shell':
        core = m.body_mass[root] - (COVER_KG - (target_kg - base_total))     # torso without covers
        k = core / m.body_mass[root]
        m.body_mass[root] *= k
        m.body_inertia[root] *= k
        area = [2 * (s[0] * s[1] + s[1] * s[2] + s[0] * s[2]) for _, s in SHELLS]
        _merge_shells(m, root, [(COVER_KG * a / sum(area), np.array(c), np.array(s)) for (c, s), a in zip(SHELLS, area)])
    else:
        raise ValueError(name)


def apply(env, name, target_kg=TARGET_KG):
    """Make env's robot `target_kg` with placement `name` (also for future resets). Returns a description dict."""
    if name in (None, 'none', 'model'):
        return {'variant': 'model', 'mass_kg': float(env.model.body_subtreemass[env.root])}
    m, d, root = env.model, env.data, env.root
    m.body_mass[:], m.body_inertia[:], m.body_ipos[:] = env.nominal['mass'], env.nominal['inertia'], env.nominal['ipos']
    if not hasattr(env, '_iquat0'):
        env._iquat0 = m.body_iquat.copy()
    m.body_iquat[:] = env._iquat0
    base = float(m.body_mass[1:].sum())
    extra = target_kg - base
    if name == 'proportional':
        k = target_kg / base
        m.body_mass[1:] *= k
        m.body_inertia[1:] *= k
    elif name in ('cad_scaled', 'cover_shell'):
        _measured(m, root, name, target_kg, base)
    else:
        _merge(m, root, variant_blocks(m, root, name, extra))
    mujoco.mj_setConst(m, d)
    old_w = env.weight
    env.weight = float(m.body_subtreemass[root] * -m.opt.gravity[2])
    k = env.weight / old_w
    tr = env.tracker
    tr.unload, tr.load, tr.slip_load = tr.unload * k, tr.load * k, tr.slip_load * k
    env.nominal.update({'mass': m.body_mass.copy(), 'inertia': m.body_inertia.copy(), 'ipos': m.body_ipos.copy()})
    com = R.BODY_FROM_ROBOT.T @ (m.body_ipos[root])          # torso CoM in the robot frame (x fwd, y left, z up)
    mujoco.mj_forward(m, d)
    whole = R.BODY_FROM_ROBOT.T @ (d.subtree_com[root] - d.xpos[root])
    return {'variant': name, 'mass_kg': float(m.body_subtreemass[root]), 'torso_kg': float(m.body_mass[root]),
            'torso_com_robot_mm': (1000 * com).round(1).tolist(), 'whole_com_robot_mm': (1000 * whole).round(1).tolist(),
            'torso_inertia_diag': m.body_inertia[root].round(6).tolist(),
            'inertia_valid': bool(np.all(m.body_inertia[root] > 0) and all(
                m.body_inertia[root][i] <= m.body_inertia[root][(i + 1) % 3] + m.body_inertia[root][(i + 2) % 3] + 1e-12 for i in range(3)))}
