"""Floor heading watchdog (2026-12-05; turn-walker change approved by the operator 2026-12-05).

The rule is unchanged: TORQUE OFF when |shortest signed angle(IMU yaw - reference)| > floor_limits.json max_heading_error_deg (20 deg).
The reference:
  straight walkers, Stop_and_Stand() walkers, V18 high-step (every controller without watchdog_heading): the controller's heading
      target = the yaw at the first walking tick, never moved -> exactly the previous inline expression, bit for bit.
  turn walkers (bluebot_deploy/turn.py, only with an explicit --turn command): ctl.watchdog_heading():
      before the turn command   the starting yaw (as straight walking)
      from the command          the PLANNED trajectory, anchored once at the command (start heading -> command yaw + A, minimum jerk
                                over the profile duration) and advanced by the command clock only; independent of measured yaw, of the
                                controller's lead-limited steering target and of its PI finish, so slow drift, lag, overshoot and
                                wrong-way rotation are all measured
      after the profile         the commanded final heading, also while braking and standing
  The turn SUCCESS score (+-5 deg of the final heading for the whole hold, quiet hold) is separate (launcher turn_outcome).
Every other floor stop (tilt, rotation rate, stall, stale IMU / servo, temperature, voltage, watchdog) is untouched.
"""
import math


def wrap(a):
    return (a + math.pi) % (2 * math.pi) - math.pi


def heading_check(ctl, limit_deg, walk_limit_deg=None):
    """-> (abs error deg, reference description, fault text or None).
    2026-12-13 (operator request): V19 SESSION walkers only - while the session segment is a walk (Walk_Forward, the start
    walk, braking and standing inside it) the limit is walk_limit_deg (floor_limits.json max_heading_error_walk_deg, 80 deg);
    turn segments and every other walker keep limit_deg (max_heading_error_deg, 40 deg)."""
    if walk_limit_deg is not None and getattr(ctl, 'seg_kind', None) == 'walk':
        limit_deg = walk_limit_deg
    if hasattr(ctl, 'watchdog_heading'):
        err = abs(math.degrees(wrap(ctl.yaw - ctl.watchdog_heading())))
        ref = ctl.heading_reference()['kind']
    else:
        err = abs(math.degrees((ctl.yaw - ctl.heading_target + math.pi) % (2 * math.pi) - math.pi))
        ref = 'starting yaw'
    fault = None
    if err > limit_deg:
        fault = f'floor: heading off by {err:.0f} deg > {limit_deg} (slip / spin)' + ('' if ref == 'starting yaw' else
                                                                                        f' [reference: {ref}]')
    return err, ref, fault
