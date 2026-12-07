"""Reward terms for Blue Bot Walking v2.

    reward = (alive + sum(task terms)) * exp(-sum(penalties))   [+ termination on a fall / hardware stop]

The multiplicative structure is Juan's (and v1's). Differences from v1:
  * task terms are dense and tied to the validated stepping reference: imitation (weight decays with the
    reliance curriculum), contact schedule, swing clearance, and a sparse bonus per REAL alternating
    touchdown measured by blue_bot_rl.v2.gait.GaitTracker (lift-off + airtime + clearance);
  * forward tracking uses a cycle-averaged speed (stepping makes the instantaneous speed oscillate), and
    applies at 0 m/s too (stepping in place must not drift);
  * slip is the contact-point speed weighted by the foot's share of body weight (not a box corner speed).
"""
import numpy as np


# --------------------------------------------------------------------- task terms
def imitation(env, s, w):
    err = np.mean((s.q - env.v2.q_ref) ** 2)
    return w.imitation * env.imitation_weight * np.exp(-err / w.imitation_sigma2)


def contact_match(env, s, w):
    sched = env.reference.swing_flags(env.v2.phase_applied)
    loaded = env.tracker.loads > 0.10 * env.weight
    unloaded = env.tracker.loads < 0.02 * env.weight
    ok = np.where(sched, unloaded, loaded)
    return w.contact_match * float(np.mean(ok)) * env.v2.amp_now


def clearance(env, s, w):
    want = env.reference.desired_clearance(env.v2.phase_applied, env.episode.t) * env.ref_amp
    sched = want > 0.25 * env.cfg2.reference.lift_m * env.ref_amp
    if not sched.any():
        return 0.0
    c = env.tracker.clearance
    # reward reaching at least the target (no penalty for a little extra height)
    short = np.maximum(want - c, 0.0)
    return w.clearance * float(np.sum(sched * np.exp(-(short / w.clearance_sigma) ** 2))) / max(sched.sum(), 1)


def step_event(env, s, w):
    return w.step_event * float(env.tracker.new_alt_step)


def tracking(env, s, w):
    return w.tracking * np.exp(-((env.v2.vx_avg - s.cmd[0]) / w.tracking_sigma) ** 2)


def upright(env, s, w):
    return w.upright * np.exp(-np.sum(s.grav[:2] ** 2) / 0.01)


TASK_TERMS = (imitation, contact_match, clearance, step_event, tracking, upright)


# --------------------------------------------------------------------- penalties
def slip(env, s, w):
    share = np.clip(env.tracker.loads / env.weight, 0.0, 1.0)
    return w.slip * float(np.sum((share * env.tracker.slip_speed) ** 2))


def lateral_offset(env, s, w):
    return w.lateral_offset * min(s.offset ** 2, 0.05)


def lateral_velocity(env, s, w):
    return w.lateral_velocity * (env.v2.vy_avg - s.cmd[1]) ** 2


def yaw(env, s, w):
    return w.yaw * s.yaw_err ** 2


def orientation(env, s, w):
    return w.orientation * float(np.sum(s.grav[:2] ** 2))


def ang_vel_xy(env, s, w):
    return w.ang_vel_xy * float(np.sum(env.gyro_robot()[:2] ** 2))


def leg_collision(env, s, w):
    return w.leg_collision * s.leg_contacts


def joint_limits(env, s, w):
    margin = 0.05 * (env.joint_hi - env.joint_lo)
    return w.joint_limits * float(np.sum(np.clip(env.joint_lo + margin - s.q, 0, None)
                                         + np.clip(s.q - (env.joint_hi - margin), 0, None)))


def servo_load(env, s, w):
    return w.servo_load * s.load


def servo_overload(env, s, w):
    return w.servo_overload * float(s.overload.sum()) / env.frame_skip


def backdrive(env, s, w):
    return w.backdrive * float(s.overspeed.sum()) / env.frame_skip


def impact(env, s, w):
    return w.impact * float(np.clip(env.v2.impact_bw - w.impact_threshold, 0, 3))


def action_rate(env, s, w):
    return w.action_rate * float(np.mean((s.action - env.episode.last_action) ** 2))


def residual(env, s, w):
    return w.residual * float(np.mean(s.action ** 2))


PENALTY_TERMS = (slip, lateral_offset, lateral_velocity, yaw, orientation, ang_vel_xy, leg_collision, joint_limits,
                 servo_load, servo_overload, backdrive, impact, action_rate, residual)


def compute(env, s):
    w = env.cfg2.rewards
    task = {f.__name__: float(f(env, s, w)) for f in TASK_TERMS}
    extra = getattr(env, 'extra_task_terms', None)      # optional (robust fine-tuning env); absent in plain v2
    if extra is not None:
        task.update(extra(s, w))
    scale = getattr(env, 'task_term_scale', None)       # optional (goal env v3: stepping terms off while standing)
    if scale is not None:
        for k, f in scale().items():
            if k in task:
                task[k] *= f
    pen = {f.__name__: float(f(env, s, w)) for f in PENALTY_TERMS}
    extra_pen = getattr(env, 'extra_penalty_terms', None)  # optional (goal env v2); absent in plain v2
    if extra_pen is not None:
        pen.update(extra_pen(s, w))
    penalty = sum(pen.values())
    return (w.alive + sum(task.values())) * float(np.exp(-penalty)), task, pen, penalty
