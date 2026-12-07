"""Reward terms for Blue Bot. One function per term, named like its weight in RewardWeights.

    reward = (alive + tracking * step_gate * sum(task terms)) * exp(-sum(penalties))  [+ termination]

Adapted from "Juan learns to walk" (biped_rl/tasks/locomotion/mdp/rewards.py), Copyright 2026 Isaac
Velez Aguirre, Apache-2.0. Blue Bot changes:
  * tracking uses the speed error RELATIVE to the command (floor tracking_speed_floor), so a slow
    0.05 m/s command is not satisfied by standing still (an absolute kernel gives standing ~0.9);
  * every task term is also multiplied by the stepping gate (env._measure): forward motion without
    real, alternating footsteps (sliding, shuffling, scooting) earns at most step_gate_min of it;
  * new penalties: lateral_velocity, joint_speed, leg_collision; knee_hyperextension is stronger;
  * joint_limits is measured against the symmetric TRAINING limits.
"""
import numpy as np


# --------------------------------------------------------------------- task terms (x tracking x gate)
def tracking_vel(env, s, w):
    return w.tracking_vel


def tracking_lat_yaw(env, s, w):
    return w.tracking_lat_yaw * np.exp(-((s.vy - s.cmd[1]) ** 2 + 0.25 * (s.ang_world[2] - s.cmd[2]) ** 2) / 0.02)


def heading(env, s, w):
    return w.heading * np.exp(-(s.yaw_err ** 2) / 0.05)


def gait_contact(env, s, w):
    """Stance foot on the ground and swing foot in the air, as the alternating gait clock says."""
    return w.gait_contact * np.mean(env.episode.contact == ~s.swing)


def feet_clearance(env, s, w):
    c = env.cfg.command
    return w.feet_clearance * np.mean(s.swing * np.exp(-(((env.episode.clearance - c.swing_height) / (0.5 * c.swing_height)) ** 2)))


TASK_TERMS = (tracking_vel, tracking_lat_yaw, heading, gait_contact, feet_clearance)


# --------------------------------------------------------------------- penalties
def path_offset(env, s, w):
    return w.path_offset * min(s.offset ** 2, 1.0)


def lateral_velocity(env, s, w):
    return w.lateral_velocity * (s.vy - s.cmd[1]) ** 2


def orientation(env, s, w):
    return w.orientation * np.sum(s.grav[:2] ** 2)


def ang_vel_xy(env, s, w):
    return w.ang_vel_xy * np.sum(env.gyro_robot()[:2] ** 2)


def lin_vel_z(env, s, w):
    return w.lin_vel_z * env.data.qvel[2] ** 2


def base_height(env, s, w):
    return w.base_height * min(env.com_height() - env.home_height, 0.0) ** 2


def knee_hyperextension(env, s, w):
    return w.knee_hyperextension * np.sum(np.maximum(-s.q[env.knee_idx], 0.0))


def hip_roll(env, s, w):
    return w.hip_roll * np.sum(s.q[env.hip_roll_idx] ** 2)


def hip_roll_inward(env, s, w):
    return w.hip_roll_inward * np.sum(np.maximum(-env.roll_out_sign * s.q[env.hip_roll_idx], 0.0))


def action_rate(env, s, w):
    return w.action_rate * np.mean((s.action - env.episode.last_action) ** 2)


def action_acc(env, s, w):
    ep = env.episode
    return w.action_acc * np.mean((s.action - 2 * ep.last_action + ep.last_action2) ** 2)


def joint_acc(env, s, w):
    return w.joint_acc * np.mean(s.qacc ** 2)


def joint_speed(env, s, w):
    return w.joint_speed * float(np.mean(s.speed_sq))


def servo_load(env, s, w):
    return w.servo_load * s.load / env.frame_skip


def servo_saturation(env, s, w):
    return w.servo_saturation * s.saturated / (env.frame_skip * env.nu)


def servo_overload(env, s, w):
    return w.servo_overload * s.overload.sum() / env.frame_skip


def backdrive(env, s, w):
    return w.backdrive * s.overspeed.sum() / env.frame_skip


def impact(env, s, w):
    return w.impact * np.sum(np.clip(s.peak_force / env.weight - w.impact_threshold, 0, 3))


def foot_slip(env, s, w):
    ep = env.episode
    on_floor = np.maximum(ep.contact, ep.clearance < 0.003)
    return w.foot_slip * np.sum(on_floor * np.sum(s.sole_vel[:, :2] ** 2, axis=1))


def joint_limits(env, s, w):
    margin = 0.05 * (env.joint_hi - env.joint_lo)
    return w.joint_limits * np.sum(np.clip(env.joint_lo + margin - s.q, 0, None) + np.clip(s.q - (env.joint_hi - margin), 0, None))


def feet_distance(env, s, w):
    return w.feet_distance * max(w.min_feet_distance - s.feet_y, 0.0)


def leg_collision(env, s, w):
    return w.leg_collision * s.leg_contacts


def energy(env, s, w):
    return w.energy * s.energy / env.dt


def _stride(env):
    return env.episode.stride_est or int(round(env.gait_period() / env.dt))


def symmetry(env, s, w):
    hist = env.episode.q_hist
    half = int(round(0.5 * _stride(env)))
    if len(hist) > half:
        past = hist[-1 - half]
        asym = (np.mean((s.q[env.mirror_l] - env.mirror_sign * past[env.mirror_r]) ** 2)
                + np.mean((s.q[env.mirror_r] - env.mirror_sign * past[env.mirror_l]) ** 2))
    else:
        asym = 0.0
    return w.symmetry * asym


def gait_mismatch(env, s, w):
    return w.gait_mismatch * float(np.mean(env.episode.contact != ~s.swing))


def footstep(env, s, w):
    steps = int(round(env.gait_period() / env.dt))
    recent = sum(list(env.episode.td_hist)[-steps:])
    allowed = 0.0 if env.command.standing else 2.0
    return w.footstep * min(s.touchdowns, max(recent - allowed, 0.0))


def reversals(env, s, w):
    return w.reversals * s.reversals


def stand_pose(env, s, w):
    if not env.command.standing:
        return 0.0
    return w.stand_pose * float(np.mean((s.q - env.home_joint) ** 2))


def stand_still(env, s, w):
    """Not moving while commanded to walk: 0 at >= half the commanded speed, 1 when stopped."""
    fwd = env.command.forward
    if fwd > 0.02:
        return w.stand_still * float(np.clip(1.0 - s.vx / (0.5 * fwd), 0.0, 1.0))
    return 0.0


PENALTY_TERMS = (path_offset, lateral_velocity, orientation, ang_vel_xy, lin_vel_z, base_height,
                 knee_hyperextension, hip_roll, hip_roll_inward, action_rate, action_acc, joint_acc,
                 joint_speed, servo_load, servo_saturation, servo_overload, backdrive, impact, foot_slip,
                 joint_limits, feet_distance, leg_collision, energy, symmetry, gait_mismatch, footstep,
                 reversals, stand_still, stand_pose)
PAUSED_WHILE_RECOVERING = ('symmetry', 'gait_mismatch', 'footstep', 'reversals', 'stand_pose')


def tracking_factor(env, s, w):
    v = max(abs(s.cmd[0]), w.tracking_speed_floor)
    e2 = ((s.vx - s.cmd[0]) ** 2 + (s.vy - s.cmd[1]) ** 2) / v ** 2
    share = w.tracking_broad_share
    return (1 - share) * np.exp(-e2 / w.tracking_rel_sigma2) + share * np.exp(-e2 / w.tracking_broad_rel_sigma2)


def compute(env, s):
    """(reward without the termination penalty, task terms, penalties, penalty sum)."""
    w = env.cfg.rewards
    s.tracking = float(tracking_factor(env, s, w))
    s.speed_error = abs(s.vx - s.cmd[0])
    env.episode.speed_err_sum += float(np.hypot(s.vx - s.cmd[0], s.vy - s.cmd[1]))
    scale = s.tracking * s.step_gate
    task = {f.__name__: scale * f(env, s, w) for f in TASK_TERMS}
    pen = {f.__name__: f(env, s, w) for f in PENALTY_TERMS}
    s.recovering = (env.episode.t - env.episode.last_push < 1.0) or np.linalg.norm(s.grav[:2]) > np.sin(np.radians(8))
    if s.recovering:
        for k in PAUSED_WHILE_RECOVERING:
            pen[k] = 0.0
    penalty = sum(pen.values())
    return (w.alive + sum(task.values())) * float(np.exp(-penalty)), task, pen, penalty
