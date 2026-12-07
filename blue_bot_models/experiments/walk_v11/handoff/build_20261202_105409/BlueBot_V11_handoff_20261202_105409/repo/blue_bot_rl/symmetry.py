"""Left-right mirror symmetry for the policy (actor symmetric by construction) and its checks.

Adapted from "Juan learns to walk" (biped_rl/symmetry.py), Copyright 2026 Isaac Velez Aguirre,
Apache-2.0. Blue Bot changes: the observation is already in the robot frame (x forward, y left), so
Juan's observation mirror applies unchanged; the model check mirrors across the robot's sagittal
plane, which is the model's X = 0 plane (left = +X), and reports the mismatch per body pair.
"""
import mujoco
import numpy as np
from stable_baselines3.common.running_mean_std import RunningMeanStd

from blue_bot_rl import robot as R


def joint_mirror(env):
    perm, sign = np.arange(env.nu), np.ones(env.nu)
    for left, right, s in zip(env.mirror_l, env.mirror_r, env.mirror_sign):
        perm[left], perm[right] = right, left
        sign[left] = sign[right] = s
    if len(env.mirror_l) * 2 != env.nu:
        raise ValueError('every actuated joint needs a mirror partner')
    return perm, sign


def mirror_maps(env):
    """(obs_perm, obs_sign, act_perm, act_sign): mirrored[i] = sign[i] * x[perm[i]].
    Per history frame: gravity (x,-y,z), gyro (-x,y,-z), joint angles/speeds/actions -> partner*sign;
    then command (vx,-vy,-wz), gait clock (-sin,-cos) (= half a cycle: the legs swap), heading error
    (-sin, cos). The privileged part is left as is (the actor never sees it)."""
    jp, js = joint_mirror(env)
    perm, sign = [], []

    def block(p, s):
        base = len(perm)
        perm.extend(base + np.asarray(p))
        sign.extend(s)

    for _ in range(env.cfg.history):
        block([0, 1, 2], [1, -1, 1])
        block([0, 1, 2], [-1, 1, -1])
        for _ in range(3):
            block(jp, js)
    block([0, 1, 2], [1, -1, -1])
    block([0, 1], [-1, -1])
    block([0, 1], [-1, 1])
    assert len(perm) == env.actor_obs_dim, (len(perm), env.actor_obs_dim)
    total = env.observation_space.shape[0]
    perm.extend(range(env.actor_obs_dim, total))
    sign.extend([1.0] * (total - env.actor_obs_dim))
    return [int(i) for i in perm], [float(s) for s in sign], [int(i) for i in jp], [float(s) for s in js]


def mirror(x, perm, sign):
    return np.asarray(sign) * np.asarray(x)[..., perm]


class SymmetricRunningMeanStd(RunningMeanStd):
    """Observation statistics updated with every sample and its mirror image (Juan)."""

    def __init__(self, perm, sign, epsilon=1e-4, shape=()):
        super().__init__(epsilon=epsilon, shape=shape)
        self.perm, self.sign = np.asarray(perm), np.asarray(sign)

    def update(self, arr):
        super().update(np.concatenate([arr, mirror(arr, self.perm, self.sign)]))


def check_robot_mirror(env, trials=20, seed=0):
    """Bend the joints by d from home and by M d: every body's centre of mass must sit at the mirror
    image (robot frame, lateral axis flipped) of its twin's. Returns (worst mismatch m, per pair)."""
    m = env.model
    d = mujoco.MjData(m)
    jp, js = joint_mirror(env)
    names = [m.body(i).name for i in range(m.nbody)]
    twin = {}
    for i, n in enumerate(names):
        if n.startswith('left_') and 'right_' + n[5:] in names:
            j = names.index('right_' + n[5:])
            twin[i], twin[j] = j, i

    def part_coms(delta):
        d.qpos[:] = env.data.qpos
        d.qpos[0:7] = [0, 0, 0, 1, 0, 0, 0]
        d.qpos[env.qpos_idx] = env.home_joint + delta
        mujoco.mj_kinematics(m, d)
        return d.xipos @ R.BODY_FROM_ROBOT          # robot-frame coordinates (rows)

    rng = np.random.default_rng(seed)
    flip = np.array([1.0, -1.0, 1.0])
    worst, per_pair = 0.0, {}
    for t in range(trials + 1):
        delta = rng.uniform(-0.3, 0.3, env.nu) if t else np.zeros(env.nu)
        a, b = part_coms(delta), part_coms(mirror(delta, jp, js))
        for i, j in twin.items():
            err = float(np.abs(b[i] - flip * a[j]).max())
            per_pair[names[i]] = max(per_pair.get(names[i], 0.0), err)
            worst = max(worst, err)
    return worst, per_pair
